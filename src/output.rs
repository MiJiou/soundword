//! 輸出格式：純文字、SRT/VTT 字幕、JSON、TSV。

use anyhow::{Result, bail};
use serde::Serialize;
use std::fmt::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct Segment {
    /// 開始時間（毫秒）
    pub start_ms: i64,
    /// 結束時間（毫秒）
    pub end_ms: i64,
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct Transcript {
    pub file: String,
    pub language: String,
    pub duration_sec: f64,
    /// 辨識耗時（秒）
    #[serde(skip)]
    pub elapsed_sec: f64,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Txt,
    Srt,
    Vtt,
    Json,
    Tsv,
}

impl Format {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "txt" | "text" => Self::Txt,
            "srt" => Self::Srt,
            "vtt" | "webvtt" => Self::Vtt,
            "json" => Self::Json,
            "tsv" => Self::Tsv,
            other => bail!("不支援的輸出格式: {other}（可用：txt, srt, vtt, json, tsv）"),
        })
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
            Self::Tsv => "tsv",
        }
    }
}

/// 將結果依各種格式寫入檔案，回傳寫出的檔案路徑。
/// `out_dir` 為 None 時寫在輸入檔旁邊。
pub fn write_all(
    t: &Transcript,
    input: &Path,
    out_dir: Option<&Path>,
    formats: &[Format],
) -> Result<Vec<PathBuf>> {
    let dir = match out_dir {
        Some(d) => {
            std::fs::create_dir_all(d)?;
            d.to_path_buf()
        }
        None => input.parent().map(Path::to_path_buf).unwrap_or_default(),
    };
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let mut written = Vec::new();
    for &fmt in formats {
        let out = dir.join(format!("{stem}.{}", fmt.ext()));
        std::fs::write(&out, render(t, fmt))?;
        written.push(out);
    }
    Ok(written)
}

pub fn render(t: &Transcript, fmt: Format) -> String {
    match fmt {
        Format::Txt => to_txt(t),
        Format::Srt => to_srt(t),
        Format::Vtt => to_vtt(t),
        Format::Json => serde_json::to_string_pretty(t).unwrap() + "\n",
        Format::Tsv => to_tsv(t),
    }
}

fn to_txt(t: &Transcript) -> String {
    let mut s = String::new();
    for seg in &t.segments {
        s.push_str(&seg.text);
        s.push('\n');
    }
    s
}

fn to_srt(t: &Transcript) -> String {
    let mut s = String::new();
    for (i, seg) in t.segments.iter().enumerate() {
        let _ = writeln!(
            s,
            "{}\n{} --> {}\n{}\n",
            i + 1,
            ts(seg.start_ms, ','),
            ts(seg.end_ms, ','),
            seg.text
        );
    }
    s
}

fn to_vtt(t: &Transcript) -> String {
    let mut s = String::from("WEBVTT\n\n");
    for seg in &t.segments {
        let _ = writeln!(
            s,
            "{} --> {}\n{}\n",
            ts(seg.start_ms, '.'),
            ts(seg.end_ms, '.'),
            seg.text
        );
    }
    s
}

fn to_tsv(t: &Transcript) -> String {
    let mut s = String::from("start\tend\ttext\n");
    for seg in &t.segments {
        let _ = writeln!(
            s,
            "{}\t{}\t{}",
            seg.start_ms,
            seg.end_ms,
            seg.text.replace('\t', " ")
        );
    }
    s
}

/// 毫秒 → HH:MM:SS,mmm
pub fn ts(ms: i64, sep: char) -> String {
    let ms = ms.max(0);
    let (h, rem) = (ms / 3_600_000, ms % 3_600_000);
    let (m, rem) = (rem / 60_000, rem % 60_000);
    let (sec, milli) = (rem / 1000, rem % 1000);
    format!("{h:02}:{m:02}:{sec:02}{sep}{milli:03}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Transcript {
        Transcript {
            file: "a.mp3".into(),
            language: "zh".into(),
            duration_sec: 5.0,
            elapsed_sec: 1.0,
            segments: vec![
                Segment {
                    start_ms: 0,
                    end_ms: 1500,
                    text: "你好".into(),
                },
                Segment {
                    start_ms: 3_723_456,
                    end_ms: 3_725_000,
                    text: "世界".into(),
                },
            ],
        }
    }

    #[test]
    fn timestamp_format() {
        assert_eq!(ts(3_723_456, ','), "01:02:03,456");
        assert_eq!(ts(-5, '.'), "00:00:00.000");
    }

    #[test]
    fn srt_output() {
        let s = render(&sample(), Format::Srt);
        assert!(s.starts_with("1\n00:00:00,000 --> 00:00:01,500\n你好\n\n2\n"));
    }

    #[test]
    fn vtt_output() {
        assert!(render(&sample(), Format::Vtt).starts_with("WEBVTT\n\n00:00:00.000 --> "));
    }

    #[test]
    fn parse_formats() {
        assert_eq!(Format::parse("SRT").unwrap(), Format::Srt);
        assert!(Format::parse("doc").is_err());
    }
}
