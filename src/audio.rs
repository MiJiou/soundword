//! 音訊解碼：透過 ffmpeg 把任何錄音檔 / 影片檔轉成 Whisper 需要的 16 kHz 單聲道 f32 PCM。
//!
//! 採串流讀取：一次只讀一段，記憶體用量與檔案長度無關。

use anyhow::{Context, Result, bail};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

/// Whisper 模型要求的取樣率
pub const SAMPLE_RATE: u32 = 16_000;

/// ffmpeg 解碼串流。支援 ffmpeg 能讀的所有格式：mp3, wav, m4a, aac, flac, ogg,
/// opus, wma, mp4, mkv, mov, avi, webm, ts ... 影片會自動取第一條音軌。
pub struct Stream {
    child: Child,
    reader: BufReader<ChildStdout>,
    stderr: Option<JoinHandle<String>>,
    path: PathBuf,
    total: usize,
    finished: bool,
    bytes: Vec<u8>,
}

impl Stream {
    pub fn open(path: &Path, normalize: bool) -> Result<Self> {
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
        let stdout = child.stdout.take().expect("stdout piped");
        let mut stderr = child.stderr.take().expect("stderr piped");
        // 另開執行緒讀 stderr，避免管線塞滿造成死結
        let stderr = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });

        Ok(Self {
            child,
            reader: BufReader::with_capacity(1 << 20, stdout),
            stderr: Some(stderr),
            path: path.to_path_buf(),
            total: 0,
            finished: false,
            bytes: Vec::new(),
        })
    }

    /// 讀取最多 `n` 個樣本並附加到 `out`，回傳實際讀到的數量；回傳 0 代表已讀完。
    pub fn read(&mut self, n: usize, out: &mut Vec<f32>) -> Result<usize> {
        if self.finished || n == 0 {
            return Ok(0);
        }
        self.bytes.resize(n * 4, 0);
        let mut filled = 0;
        while filled < self.bytes.len() {
            let k = self
                .reader
                .read(&mut self.bytes[filled..])
                .context("讀取 ffmpeg 輸出失敗")?;
            if k == 0 {
                break;
            }
            filled += k;
        }
        let got = filled / 4;
        out.extend(
            self.bytes[..got * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        );
        self.total += got;

        if filled < self.bytes.len() {
            self.finish()?;
        }
        Ok(got)
    }

    fn finish(&mut self) -> Result<()> {
        self.finished = true;
        let status = self.child.wait()?;
        let err = self
            .stderr
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            bail!("ffmpeg 解碼失敗 ({}):\n{}", self.path.display(), err.trim());
        }
        if self.total == 0 {
            bail!("檔案中沒有可用的音軌: {}", self.path.display());
        }
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // 中途取消時結束 ffmpeg
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// 用 ffprobe 取得檔案長度（秒），失敗時回傳 None
pub fn probe_duration(path: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && *d > 0.0)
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
