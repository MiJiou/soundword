//! 模型管理：模型清單、存放位置、從 Hugging Face 下載。

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const WHISPER_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";
const VAD_URL: &str =
    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin";
pub const VAD_FILE: &str = "ggml-silero-v5.1.2.bin";

/// 預設模型：large-v3-turbo 準確度接近 large-v3，速度快約 6~8 倍
pub const DEFAULT_MODEL: &str = "large-v3-turbo";

pub struct ModelInfo {
    pub name: &'static str,
    pub size: &'static str,
    pub note: &'static str,
}

pub const MODELS: &[ModelInfo] = &[
    ModelInfo {
        name: "tiny",
        size: "75 MB",
        note: "最快，準確度最低",
    },
    ModelInfo {
        name: "base",
        size: "142 MB",
        note: "快速，適合測試",
    },
    ModelInfo {
        name: "small",
        size: "466 MB",
        note: "速度/準確度平衡",
    },
    ModelInfo {
        name: "medium",
        size: "1.5 GB",
        note: "準確度高",
    },
    ModelInfo {
        name: "large-v3",
        size: "2.9 GB",
        note: "準確度最高，最慢",
    },
    ModelInfo {
        name: "large-v3-turbo",
        size: "1.5 GB",
        note: "★ 推薦：接近 large-v3 準確度，速度快很多",
    },
    ModelInfo {
        name: "large-v3-turbo-q8_0",
        size: "834 MB",
        note: "turbo 8-bit 量化，幾乎無損、更省記憶體",
    },
    ModelInfo {
        name: "large-v3-turbo-q5_0",
        size: "547 MB",
        note: "turbo 5-bit 量化，CPU 上最快的高準確度選擇",
    },
    ModelInfo {
        name: "large-v3-q5_0",
        size: "1.1 GB",
        note: "large-v3 5-bit 量化",
    },
];

/// 模型存放資料夾：$SOUNDWORD_MODELS，否則為使用者快取目錄
pub fn models_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("SOUNDWORD_MODELS") {
        return PathBuf::from(p);
    }
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches"))
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
    };
    base.unwrap_or_else(|| PathBuf::from("."))
        .join("soundword")
        .join("models")
}

fn model_file_name(name: &str) -> String {
    format!("ggml-{name}.bin")
}

/// 解析 `--model` 參數：可以是檔案路徑，也可以是模型名稱（例如 large-v3-turbo）。
/// 名稱對應的模型若尚未下載，會自動下載。
pub fn resolve_model(spec: &str, auto_download: bool) -> Result<PathBuf> {
    let as_path = Path::new(spec);
    if as_path.is_file() {
        return Ok(as_path.to_path_buf());
    }
    if spec.ends_with(".bin") || spec.contains('/') || spec.contains('\\') {
        bail!("找不到模型檔案: {spec}");
    }
    let path = models_dir().join(model_file_name(spec));
    if path.is_file() {
        return Ok(path);
    }
    if !auto_download {
        bail!("模型 {spec} 尚未下載，請執行：soundword download {spec}\n(或加上 --auto-download)");
    }
    download_model(spec)
}

/// VAD (語音活動偵測) 模型路徑，不存在時自動下載（約 0.9 MB）
pub fn resolve_vad(auto_download: bool) -> Result<Option<PathBuf>> {
    let path = models_dir().join(VAD_FILE);
    if path.is_file() {
        return Ok(Some(path));
    }
    if !auto_download {
        return Ok(None);
    }
    download(VAD_URL, &path).map(Some)
}

pub fn download_model(name: &str) -> Result<PathBuf> {
    if !MODELS.iter().any(|m| m.name == name) {
        eprintln!("警告：{name} 不在內建清單中，仍嘗試下載…");
    }
    let file = model_file_name(name);
    let url = format!("{WHISPER_BASE_URL}/{file}");
    download(&url, &models_dir().join(file))
}

pub fn download_vad() -> Result<PathBuf> {
    download(VAD_URL, &models_dir().join(VAD_FILE))
}

fn download(url: &str, dest: &Path) -> Result<PathBuf> {
    if dest.is_file() {
        eprintln!("已存在: {}", dest.display());
        return Ok(dest.to_path_buf());
    }
    fs::create_dir_all(dest.parent().unwrap())
        .with_context(|| format!("無法建立資料夾 {}", dest.parent().unwrap().display()))?;

    eprintln!("下載 {url}");
    let resp = ureq::get(url)
        .call()
        .with_context(|| format!("下載失敗: {url}"))?;
    let total: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok());

    let pb = match total {
        Some(n) => ProgressBar::new(n).with_style(
            ProgressStyle::with_template(
                "{bar:40.cyan/blue} {bytes}/{total_bytes} {bytes_per_sec} 剩餘 {eta}",
            )
            .unwrap(),
        ),
        None => ProgressBar::new_spinner(),
    };

    let tmp = dest.with_extension("bin.part");
    let mut out = BufWriter::new(File::create(&tmp)?);
    let mut reader = resp.into_body().into_with_config().limit(u64::MAX).reader();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        pb.inc(n as u64);
    }
    out.flush()?;
    drop(out);
    pb.finish_and_clear();

    if let Some(t) = total {
        let got = fs::metadata(&tmp)?.len();
        if got != t {
            let _ = fs::remove_file(&tmp);
            bail!("下載不完整 ({got}/{t} bytes)，請重試");
        }
    }
    fs::rename(&tmp, dest)?;
    eprintln!("已儲存: {}", dest.display());
    Ok(dest.to_path_buf())
}
