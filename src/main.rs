//! soundword — 把錄音檔 / 影片檔中說的話轉成文字。
//!
//! 使用 whisper.cpp（OpenAI Whisper 的高效 C/C++ 實作）做語音辨識，
//! ffmpeg 解碼任意影音格式。

use anyhow::{Result, bail};
use clap::{Args, CommandFactory, Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use soundword::models;
use soundword::output::{self, Format, ts};
use soundword::transcribe::{ChineseScript, Hooks, Options, Transcriber};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "soundword",
    version,
    about = "快速、精準地把錄音檔或影片檔中的語音轉成文字（Whisper）",
    args_conflicts_with_subcommands = true,
    after_help = "範例:\n  \
        soundword 會議錄音.m4a\n  \
        soundword 影片.mp4 -f srt,txt -o 字幕/\n  \
        soundword *.mp3 -l en\n  \
        soundword 訪談.wav --prompt \"人名：王小明、陳大文\"\n  \
        soundword download large-v3-turbo"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    args: TranscribeArgs,
}

#[derive(Subcommand)]
enum Cmd {
    /// 辨識影音檔（直接寫檔名也可以，不需要這個子命令）
    #[command(visible_alias = "t")]
    Transcribe(TranscribeArgs),
    /// 下載模型
    Download {
        /// 模型名稱（見 `soundword models`），預設 large-v3-turbo
        #[arg(default_value = models::DEFAULT_MODEL)]
        names: Vec<String>,
    },
    /// 列出可用模型與已下載的模型
    Models,
}

#[derive(Args, Clone)]
struct TranscribeArgs {
    /// 輸入的錄音檔或影片檔（可多個）
    files: Vec<PathBuf>,

    /// 模型名稱或 .bin 檔案路徑
    #[arg(short, long, default_value = models::DEFAULT_MODEL, env = "SOUNDWORD_MODEL")]
    model: String,

    /// 語言代碼：zh, en, ja, ko … 或 auto（自動偵測）。指定語言可提升準確度與速度
    #[arg(short, long, default_value = "auto")]
    language: String,

    /// 輸出格式，可用逗號分隔多個：txt, srt, vtt, json, tsv
    #[arg(short, long, default_value = "txt,srt")]
    format: String,

    /// 輸出資料夾（預設與輸入檔相同位置）
    #[arg(short, long)]
    output_dir: Option<PathBuf>,

    /// 中文字形：tw（台灣正體）、hk、cn（簡體）、none
    #[arg(long, value_enum, default_value_t = ChineseScript::Tw)]
    chinese: ChineseScript,

    /// 提示詞：放入專有名詞、人名、術語，可明顯提升這些詞的辨識準確度
    #[arg(short, long)]
    prompt: Option<String>,

    /// 翻譯成英文
    #[arg(long)]
    translate: bool,

    /// 使用執行緒數（預設為 CPU 核心數）
    #[arg(short, long)]
    threads: Option<i32>,

    /// Beam search 寬度，越大越準但越慢；1 = greedy
    #[arg(short, long, default_value_t = 5)]
    beam_size: i32,

    /// 快速模式：greedy 解碼（速度約快 2 倍，準確度略降）
    #[arg(long)]
    fast: bool,

    /// 關閉 VAD 靜音偵測（預設開啟：跳過靜音、加速並減少幻覺文字）
    #[arg(long)]
    no_vad: bool,

    /// 音量正規化（錄音音量小或忽大忽小時建議開啟）
    #[arg(long)]
    normalize: bool,

    /// 自動分段長度（分鐘）：長檔案會在接近這個長度、聲音最空白的地方切開分段處理；0 = 不切
    #[arg(long, default_value_t = 10.0)]
    chunk_minutes: f64,

    /// 每段字幕最大字元數（0 = 不限制）
    #[arg(long, default_value_t = 0)]
    max_len: i32,

    /// 不使用 GPU
    #[arg(long)]
    no_gpu: bool,

    /// 模型不存在時自動下載
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    auto_download: bool,

    /// 不即時顯示辨識結果
    #[arg(short, long)]
    quiet: bool,

    /// 同時把純文字結果印到標準輸出
    #[arg(long)]
    stdout: bool,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("錯誤: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Some(Cmd::Transcribe(a)) => transcribe_files(a),
        Some(Cmd::Download { names }) => {
            for n in names {
                models::download_model(&n, &mut download_bar())?;
            }
            models::download_vad(&mut download_bar())?;
            Ok(())
        }
        Some(Cmd::Models) => {
            list_models();
            Ok(())
        }
        None => {
            if cli.args.files.is_empty() {
                Cli::command().print_help()?;
                return Ok(());
            }
            transcribe_files(cli.args)
        }
    }
}

/// 進度條隱藏時（例如輸出被導向檔案）直接印到 stderr
fn pb_println(pb: &ProgressBar, line: String) {
    if pb.is_hidden() {
        eprintln!("{line}")
    } else {
        pb.println(line)
    }
}

/// 終端機下載進度條
fn download_bar() -> impl FnMut(u64, Option<u64>) {
    let pb = ProgressBar::new(0).with_style(
        ProgressStyle::with_template(
            "{bar:40.cyan/blue} {bytes}/{total_bytes} {bytes_per_sec} 剩餘 {eta}",
        )
        .unwrap(),
    );
    move |done, total| {
        if let Some(t) = total {
            pb.set_length(t);
        }
        pb.set_position(done);
        if total == Some(done) {
            pb.finish_and_clear();
        }
    }
}

fn list_models() {
    let dir = models::models_dir();
    println!("模型資料夾: {}\n", dir.display());
    println!("  {:<22} {:>8}  {:<6} 說明", "名稱", "大小", "狀態");
    for m in models::MODELS {
        let have = dir.join(format!("ggml-{}.bin", m.name)).is_file();
        println!(
            "  {:<22} {:>8}  {:<6} {}",
            m.name,
            m.size,
            if have { "已下載" } else { "" },
            m.note
        );
    }
}

fn transcribe_files(a: TranscribeArgs) -> Result<()> {
    if a.files.is_empty() {
        bail!("請指定至少一個錄音檔或影片檔");
    }
    let formats = a
        .format
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(Format::parse)
        .collect::<Result<Vec<_>>>()?;

    let model_path = models::resolve_model(&a.model, a.auto_download, &mut download_bar())?;
    let vad_model = if a.no_vad {
        None
    } else {
        models::resolve_vad(a.auto_download, &mut download_bar())?
    };

    let threads = a.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4)
    });
    let language = match a.language.to_ascii_lowercase().as_str() {
        "auto" | "" => None,
        l => {
            if whisper_rs::get_lang_id(l).is_none() {
                bail!("不支援的語言代碼: {l}");
            }
            Some(l.to_string())
        }
    };

    let opts = Options {
        language,
        translate: a.translate,
        threads,
        beam_size: if a.fast { 1 } else { a.beam_size },
        prompt: a.prompt.clone(),
        chinese: a.chinese,
        vad_model,
        max_len: a.max_len,
        chunk_secs: a.chunk_minutes * 60.0,
    };

    eprintln!("載入模型 {} …", model_path.display());
    let t0 = Instant::now();
    let engine = Transcriber::new(&model_path, !a.no_gpu, true)?;
    eprintln!(
        "模型載入完成（{:.1}s），使用 {threads} 執行緒",
        t0.elapsed().as_secs_f64()
    );

    let total = a.files.len();
    let mut failed = 0;
    for (i, file) in a.files.iter().enumerate() {
        eprintln!("\n[{}/{total}] {}", i + 1, file.display());
        if let Err(e) = process_one(&engine, file, &a, &opts, &formats) {
            eprintln!("  ✗ 失敗: {e:#}");
            failed += 1;
        }
    }
    if failed > 0 {
        bail!("{failed}/{total} 個檔案處理失敗");
    }
    Ok(())
}

fn process_one(
    engine: &Transcriber,
    file: &Path,
    a: &TranscribeArgs,
    opts: &Options,
    formats: &[Format],
) -> Result<()> {
    let pb = ProgressBar::new(100).with_style(
        ProgressStyle::with_template("  {spinner} [{bar:30.green/white}] {pos:>3}% 已用 {elapsed}")
            .unwrap()
            .progress_chars("█▉▊▋▌▍▎▏ "),
    );
    pb.enable_steady_tick(Duration::from_millis(120));
    let p1 = pb.clone();
    let p2 = pb.clone();
    let p3 = pb.clone();
    let hooks = Hooks {
        on_progress: Box::new(move |p| p1.set_position(p as u64)),
        on_segment: (!a.quiet).then(|| {
            Box::new(move |seg: output::Segment| {
                pb_println(&p2, format!("  [{}] {}", ts(seg.start_ms, '.'), seg.text));
            }) as Box<dyn FnMut(output::Segment)>
        }),
        should_abort: None,
        on_chunk: Some(Box::new(move |i, start, end| {
            pb_println(
                &p3,
                format!("  ── 第 {} 段 {} ~ {}", i + 1, ts(start, '.'), ts(end, '.')),
            );
        })),
    };
    let transcript = engine.transcribe_file(file, opts, a.normalize, hooks)?;
    pb.finish_and_clear();
    eprintln!(
        "  ✓ 語言: {}，音訊長度 {:.1}s，辨識耗時 {:.1}s（{:.1}x 即時速度）",
        transcript.language,
        transcript.duration_sec,
        transcript.elapsed_sec,
        transcript.duration_sec / transcript.elapsed_sec.max(0.001)
    );

    for out in output::write_all(&transcript, file, a.output_dir.as_deref(), formats)? {
        eprintln!("  → {}", out.display());
    }
    if a.stdout {
        print!("{}", output::render(&transcript, Format::Txt));
    }
    Ok(())
}
