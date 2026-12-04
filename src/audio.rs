//! 音訊解碼：透過 ffmpeg 把任何錄音檔 / 影片檔轉成 Whisper 需要的 16 kHz 單聲道 f32 PCM。

use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

/// Whisper 模型要求的取樣率
pub const SAMPLE_RATE: u32 = 16_000;

/// 解碼任意影音檔，回傳 16 kHz、單聲道、[-1, 1] 範圍的 f32 樣本。
///
/// 支援 ffmpeg 能讀的所有格式：mp3, wav, m4a, aac, flac, ogg, opus, wma,
/// mp4, mkv, mov, avi, webm, ts ... 影片會自動取第一條音軌。
pub fn decode(path: &Path, normalize: bool) -> Result<Vec<f32>> {
    if !path.exists() {
        bail!("找不到檔案: {}", path.display());
    }
    check_ffmpeg()?;

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "0",
        "-i",
    ])
    .arg(path)
    .args(["-vn", "-sn", "-dn", "-map", "0:a:0"]);
    if normalize {
        // 音量動態正規化：對音量偏小或忽大忽小的錄音能提升辨識率
        cmd.args(["-af", "dynaudnorm=f=150:g=15"]);
    }
    cmd.args(["-ac", "1", "-ar"])
        .arg(SAMPLE_RATE.to_string())
        .args(["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().context("無法啟動 ffmpeg")?;
    let mut stdout = child.stdout.take().expect("stdout piped");
    let mut stderr = child.stderr.take().expect("stderr piped");

    // 另開執行緒讀 stderr，避免管線塞滿造成死結
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });

    let mut bytes = Vec::new();
    stdout
        .read_to_end(&mut bytes)
        .context("讀取 ffmpeg 輸出失敗")?;
    let status = child.wait()?;
    let err = err_thread.join().unwrap_or_default();

    if !status.success() {
        bail!("ffmpeg 解碼失敗 ({}):\n{}", path.display(), err.trim());
    }
    if bytes.is_empty() {
        bail!("檔案中沒有可用的音軌: {}", path.display());
    }

    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn check_ffmpeg() -> Result<()> {
    match Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(s) if s.success() => Ok(()),
        _ => bail!(
            "找不到 ffmpeg，請先安裝：\n  \
             Windows: winget install ffmpeg\n  \
             macOS:   brew install ffmpeg\n  \
             Linux:   sudo apt install ffmpeg"
        ),
    }
}
