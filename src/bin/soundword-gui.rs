//! soundword 視窗版：把錄音檔 / 影片檔拖進視窗，就會自動轉成文字。
//!
//! 也可以把檔案直接拖到 soundword-gui 程式圖示上開啟。

// Windows 正式版不顯示黑色命令列視窗
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use eframe::egui::{self, Color32, RichText};
use serde::{Deserialize, Serialize};
use soundword::models;
use soundword::output::{self, Format, Segment, ts};
use soundword::transcribe::{ChineseScript, Hooks, Options, Transcriber};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// 可以接受的影音副檔名（拖入資料夾時用來篩選）
const MEDIA_EXTS: &[&str] = &[
    "mp3", "wav", "m4a", "aac", "flac", "ogg", "oga", "opus", "wma", "amr", "aiff", "aif", "mp4",
    "m4v", "mkv", "mov", "avi", "webm", "wmv", "flv", "ts", "mts", "m2ts", "3gp", "mpg", "mpeg",
];

const LANGUAGES: &[(&str, &str)] = &[
    ("auto", "自動偵測"),
    ("zh", "中文"),
    ("en", "英文"),
    ("ja", "日文"),
    ("ko", "韓文"),
    ("yue", "粵語"),
    ("fr", "法文"),
    ("de", "德文"),
    ("es", "西班牙文"),
    ("ru", "俄文"),
    ("vi", "越南文"),
    ("th", "泰文"),
    ("id", "印尼文"),
];

const FORMATS: &[(Format, &str)] = &[
    (Format::Txt, "TXT 純文字"),
    (Format::Srt, "SRT 字幕"),
    (Format::Vtt, "VTT 字幕"),
    (Format::Json, "JSON"),
    (Format::Tsv, "TSV"),
];

// ───────────────────────────── 設定 ─────────────────────────────

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    model: String,
    language: String,
    chinese: ChineseScript,
    formats: Vec<bool>,
    fast: bool,
    normalize: bool,
    vad: bool,
    prompt: String,
    out_dir: Option<PathBuf>,
    /// 自動分段長度（分鐘），0 = 不切
    chunk_minutes: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: models::DEFAULT_MODEL.into(),
            language: "auto".into(),
            chinese: ChineseScript::Tw,
            formats: vec![true, true, false, false, false],
            fast: false,
            normalize: false,
            vad: true,
            prompt: String::new(),
            out_dir: None,
            chunk_minutes: 10.0,
        }
    }
}

impl Settings {
    fn formats(&self) -> Vec<Format> {
        FORMATS
            .iter()
            .zip(&self.formats)
            .filter(|(_, on)| **on)
            .map(|((f, _), _)| *f)
            .collect()
    }
}

// ───────────────────────────── 工作佇列 ─────────────────────────────

#[derive(Clone, PartialEq)]
enum Status {
    Waiting,
    Downloading(f32),
    LoadingModel,
    Transcribing(f32),
    Done { lang: String, secs: f64, dur: f64 },
    Failed(String),
    Cancelled,
}

struct Job {
    path: PathBuf,
    status: Status,
    /// 即時辨識結果（含時間）
    live: String,
    /// 最終純文字
    plain: String,
    outputs: Vec<PathBuf>,
}

#[derive(Default)]
struct Shared {
    jobs: Vec<Job>,
    worker_running: bool,
}

type SharedRef = Arc<Mutex<Shared>>;

// ───────────────────────────── App ─────────────────────────────

struct App {
    settings: Settings,
    shared: SharedRef,
    cancel: Arc<AtomicBool>,
    selected: Option<usize>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, initial_files: Vec<PathBuf>) -> Self {
        setup_style(&cc.egui_ctx);
        let settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, eframe::APP_KEY))
            .unwrap_or_default();
        let mut app = Self {
            settings,
            shared: Arc::default(),
            cancel: Arc::default(),
            selected: None,
        };
        if !initial_files.is_empty() {
            app.add_files(&cc.egui_ctx, initial_files);
        }
        app
    }

    /// 加入檔案（資料夾會展開成裡面的影音檔），並自動開始處理
    fn add_files(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        let mut files = Vec::new();
        for p in paths {
            collect_media(&p, &mut files);
        }
        if files.is_empty() {
            return;
        }
        {
            let mut sh = self.shared.lock().unwrap();
            for path in files {
                let dup = sh
                    .jobs
                    .iter()
                    .any(|j| j.path == path && matches!(j.status, Status::Waiting));
                if !dup {
                    sh.jobs.push(Job {
                        path,
                        status: Status::Waiting,
                        live: String::new(),
                        plain: String::new(),
                        outputs: Vec::new(),
                    });
                }
            }
            if self.selected.is_none() {
                self.selected = Some(
                    sh.jobs.len().saturating_sub(1).min(
                        sh.jobs
                            .iter()
                            .position(|j| j.status == Status::Waiting)
                            .unwrap_or(0),
                    ),
                );
            }
        }
        self.start_worker(ctx);
    }

    fn start_worker(&self, ctx: &egui::Context) {
        let mut sh = self.shared.lock().unwrap();
        if sh.worker_running {
            return;
        }
        sh.worker_running = true;
        drop(sh);
        self.cancel.store(false, Ordering::SeqCst);
        let shared = self.shared.clone();
        let cancel = self.cancel.clone();
        let settings = self.settings.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || worker(shared, cancel, settings, ctx));
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.settings);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // 拖放檔案
        let (hovering, dropped) = ctx.input(|i| {
            (
                !i.raw.hovered_files.is_empty(),
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_path_buf())
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect::<Vec<_>>(),
            )
        });
        if !dropped.is_empty() {
            self.add_files(&ctx, dropped);
        }

        egui::Panel::left("settings")
            .default_size(280.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.settings_ui(ui));
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.drop_zone(ui, hovering);
            ui.add_space(8.0);
            self.queue_ui(ui);
            ui.add_space(6.0);
            self.transcript_ui(ui);
        });
    }
}

impl App {
    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.settings;
        ui.add_space(6.0);
        ui.heading("⚙ 設定");
        ui.add_space(6.0);

        ui.label("模型");
        let dir = models::models_dir();
        egui::ComboBox::from_id_salt("model")
            .width(250.0)
            .selected_text(&s.model)
            .show_ui(ui, |ui| {
                for m in models::MODELS {
                    let have = dir.join(format!("ggml-{}.bin", m.name)).is_file();
                    let label =
                        format!("{}  ({}){}", m.name, m.size, if have { "  ✔" } else { "" });
                    ui.selectable_value(&mut s.model, m.name.to_string(), label)
                        .on_hover_text(m.note);
                }
            });
        if let Some(m) = models::MODELS.iter().find(|m| m.name == s.model) {
            ui.small(m.note);
        }
        ui.add_space(8.0);

        ui.label("語言");
        let cur = LANGUAGES
            .iter()
            .find(|(c, _)| *c == s.language)
            .map(|(_, n)| *n)
            .unwrap_or("?");
        egui::ComboBox::from_id_salt("lang")
            .width(250.0)
            .selected_text(cur)
            .show_ui(ui, |ui| {
                for (code, name) in LANGUAGES {
                    ui.selectable_value(&mut s.language, code.to_string(), *name);
                }
            });
        ui.add_space(8.0);

        ui.label("中文字形");
        ui.horizontal(|ui| {
            ui.radio_value(&mut s.chinese, ChineseScript::Tw, "台灣正體");
            ui.radio_value(&mut s.chinese, ChineseScript::Hk, "香港");
            ui.radio_value(&mut s.chinese, ChineseScript::Cn, "簡體");
        });
        ui.add_space(8.0);

        ui.label("輸出格式");
        for (i, (_, name)) in FORMATS.iter().enumerate() {
            ui.checkbox(&mut s.formats[i], *name);
        }
        ui.add_space(8.0);

        ui.label("輸出位置");
        let mut same = s.out_dir.is_none();
        if ui
            .radio_value(&mut same, true, "與原檔相同資料夾")
            .clicked()
        {
            s.out_dir = None;
        }
        ui.horizontal(|ui| {
            if (ui.radio_value(&mut same, false, "指定資料夾").clicked()
                || ui.button("選擇…").clicked())
                && let Some(d) = rfd::FileDialog::new().pick_folder()
            {
                s.out_dir = Some(d);
            }
        });
        if let Some(d) = &s.out_dir {
            ui.small(d.display().to_string());
        }
        ui.add_space(8.0);

        ui.label("提示詞（人名、專有名詞，可提升準確度）");
        ui.add(
            egui::TextEdit::multiline(&mut s.prompt)
                .desired_rows(3)
                .desired_width(250.0)
                .hint_text("例如：王小明、陳大文、台積電、半導體"),
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            ui.label("自動分段");
            ui.add(
                egui::DragValue::new(&mut s.chunk_minutes)
                    .range(0.0..=60.0)
                    .speed(0.5)
                    .suffix(" 分鐘"),
            );
        })
        .response
        .on_hover_text(
            "長檔案會在接近這個長度、聲音最空白的地方自動切開處理，記憶體用量固定。0 = 不切",
        );
        ui.add_space(4.0);
        ui.checkbox(&mut s.vad, "靜音偵測（跳過無聲段，較快較準）");
        ui.checkbox(&mut s.normalize, "音量正規化（錄音太小聲時）");
        ui.checkbox(&mut s.fast, "快速模式（稍降準確度）");
        ui.add_space(8.0);
        ui.small("設定會在開始處理下一批檔案時套用。");
    }

    fn drop_zone(&mut self, ui: &mut egui::Ui, hovering: bool) {
        let (stroke, fill) = if hovering {
            (
                Color32::from_rgb(60, 140, 255),
                Color32::from_rgba_unmultiplied(60, 140, 255, 30),
            )
        } else {
            (
                ui.visuals().widgets.noninteractive.bg_stroke.color,
                Color32::TRANSPARENT,
            )
        };
        let resp = egui::Frame::new()
            .stroke(egui::Stroke::new(2.0, stroke))
            .fill(fill)
            .corner_radius(12.0)
            .inner_margin(24.0)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("🎙").size(40.0));
                    ui.label(
                        RichText::new(if hovering {
                            "放開即可開始轉換"
                        } else {
                            "把錄音檔或影片檔拖曳到這裡"
                        })
                        .size(20.0)
                        .strong(),
                    );
                    ui.label("支援 mp3、wav、m4a、mp4、mkv、mov… 也可以拖入整個資料夾");
                    ui.add_space(6.0);
                    ui.button(RichText::new("📂 選擇檔案…").size(16.0))
                        .clicked()
                })
                .inner
            });
        if resp.inner
            && let Some(files) = rfd::FileDialog::new()
                .add_filter("影音檔", MEDIA_EXTS)
                .add_filter("所有檔案", &["*"])
                .pick_files()
        {
            self.add_files(ui.ctx(), files);
        }
    }

    fn queue_ui(&mut self, ui: &mut egui::Ui) {
        let mut sh = self.shared.lock().unwrap();
        if sh.jobs.is_empty() {
            return;
        }
        let running = sh.worker_running;
        let mut start = false;
        ui.horizontal(|ui| {
            ui.strong(format!("檔案清單（{}）", sh.jobs.len()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if running && ui.button("⏹ 停止").clicked() {
                    self.cancel.store(true, Ordering::SeqCst);
                }
                if ui.button("清除已完成").clicked() {
                    sh.jobs.retain(|j| {
                        !matches!(
                            j.status,
                            Status::Done { .. } | Status::Failed(_) | Status::Cancelled
                        )
                    });
                    self.selected = None;
                }
                if !running
                    && sh.jobs.iter().any(|j| j.status == Status::Waiting)
                    && ui.button("▶ 開始").clicked()
                {
                    start = true;
                }
            });
        });

        let mut remove = None;
        egui::ScrollArea::vertical()
            .id_salt("queue")
            .max_height(200.0)
            .show(ui, |ui| {
                for (i, job) in sh.jobs.iter().enumerate() {
                    let name = job
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    ui.horizontal(|ui| {
                        let sel = self.selected == Some(i);
                        if ui
                            .selectable_label(sel, RichText::new(name).strong())
                            .on_hover_text(job.path.display().to_string())
                            .clicked()
                        {
                            self.selected = Some(i);
                        }
                        status_widget(ui, &job.status);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let busy = matches!(
                                job.status,
                                Status::Downloading(_)
                                    | Status::LoadingModel
                                    | Status::Transcribing(_)
                            );
                            if !busy && ui.small_button("✖").on_hover_text("移除").clicked() {
                                remove = Some(i);
                            }
                            if let Some(first) = job.outputs.first()
                                && ui.small_button("📁 開啟資料夾").clicked()
                            {
                                reveal(first);
                            }
                        });
                    });
                }
            });
        if let Some(i) = remove {
            sh.jobs.remove(i);
            self.selected = None;
        }
        drop(sh);
        if start {
            self.start_worker(ui.ctx());
        }
    }

    fn transcript_ui(&mut self, ui: &mut egui::Ui) {
        let sh = self.shared.lock().unwrap();
        let Some(job) = self.selected.and_then(|i| sh.jobs.get(i)) else {
            return;
        };
        ui.separator();
        ui.horizontal(|ui| {
            ui.strong("辨識結果");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !job.plain.is_empty() && ui.button("📋 複製文字").clicked() {
                    ui.ctx().copy_text(job.plain.clone());
                }
            });
        });
        let mut text = if job.live.is_empty() {
            match &job.status {
                Status::Waiting => "等待處理中…".to_string(),
                Status::Failed(e) => format!("失敗：{e}"),
                _ => String::new(),
            }
        } else {
            job.live.clone()
        };
        egui::ScrollArea::vertical()
            .id_salt("transcript")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut text)
                        .desired_width(f32::INFINITY)
                        .font(egui::TextStyle::Body)
                        .interactive(true),
                );
            });
    }
}

fn status_widget(ui: &mut egui::Ui, st: &Status) {
    match st {
        Status::Waiting => {
            ui.weak("等待中");
        }
        Status::Downloading(p) => {
            ui.add(
                egui::ProgressBar::new(*p)
                    .desired_width(160.0)
                    .text(format!("下載模型 {:.0}%", p * 100.0)),
            );
        }
        Status::LoadingModel => {
            ui.spinner();
            ui.label("載入模型…");
        }
        Status::Transcribing(p) => {
            ui.add(
                egui::ProgressBar::new(*p)
                    .desired_width(160.0)
                    .text(format!("辨識中 {:.0}%", p * 100.0)),
            );
        }
        Status::Done { lang, secs, dur } => {
            ui.colored_label(
                Color32::from_rgb(40, 170, 80),
                format!("✔ 完成（{lang}，{}，耗時 {:.0} 秒）", fmt_dur(*dur), secs),
            );
        }
        Status::Failed(e) => {
            ui.colored_label(Color32::from_rgb(220, 60, 60), "✖ 失敗")
                .on_hover_text(e);
        }
        Status::Cancelled => {
            ui.weak("已取消");
        }
    }
}

fn fmt_dur(sec: f64) -> String {
    let s = sec.round() as i64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

// ───────────────────────────── 背景工作 ─────────────────────────────

fn worker(shared: SharedRef, cancel: Arc<AtomicBool>, settings: Settings, ctx: egui::Context) {
    let set_status = |idx: usize, st: Status| {
        if let Some(j) = shared.lock().unwrap().jobs.get_mut(idx) {
            j.status = st;
        }
        ctx.request_repaint();
    };

    let mut engine: Option<Transcriber> = None;
    let mut vad: Option<Option<PathBuf>> = None;

    loop {
        if cancel.load(Ordering::SeqCst) {
            let mut sh = shared.lock().unwrap();
            for j in sh.jobs.iter_mut().filter(|j| j.status == Status::Waiting) {
                j.status = Status::Cancelled;
            }
            break;
        }
        // 取下一個等待中的檔案
        let next = {
            let sh = shared.lock().unwrap();
            sh.jobs
                .iter()
                .position(|j| j.status == Status::Waiting)
                .map(|i| (i, sh.jobs[i].path.clone()))
        };
        let Some((idx, path)) = next else { break };

        let result = (|| -> anyhow::Result<()> {
            // 1. 模型（第一次會下載）
            if engine.is_none() {
                let mut prog = |done: u64, total: Option<u64>| {
                    if let Some(t) = total.filter(|t| *t > 0) {
                        set_status(idx, Status::Downloading(done as f32 / t as f32));
                    }
                };
                let model = models::resolve_model(&settings.model, true, &mut prog)?;
                if settings.vad {
                    vad = Some(models::resolve_vad(true, &mut prog).unwrap_or(None));
                }
                set_status(idx, Status::LoadingModel);
                engine = Some(Transcriber::new(&model, true, true)?);
            }
            let engine = engine.as_ref().unwrap();

            // 2. 解碼 + 辨識（長檔案自動在空白處分段）
            set_status(idx, Status::Transcribing(0.0));
            let opts = Options {
                language: (settings.language != "auto").then(|| settings.language.clone()),
                translate: false,
                threads: std::thread::available_parallelism()
                    .map(|n| n.get() as i32)
                    .unwrap_or(4),
                beam_size: if settings.fast { 1 } else { 5 },
                prompt: Some(settings.prompt.trim().to_string()).filter(|p| !p.is_empty()),
                chinese: settings.chinese,
                vad_model: vad.clone().flatten(),
                max_len: 0,
                chunk_secs: settings.chunk_minutes * 60.0,
            };
            let (sh1, sh2, c1, c2, cancel2) = (
                shared.clone(),
                shared.clone(),
                ctx.clone(),
                ctx.clone(),
                cancel.clone(),
            );
            let hooks = Hooks {
                on_progress: Box::new(move |p| {
                    if let Some(j) = sh1.lock().unwrap().jobs.get_mut(idx) {
                        j.status = Status::Transcribing(p as f32 / 100.0);
                    }
                    c1.request_repaint();
                }),
                on_segment: Some(Box::new(move |seg: Segment| {
                    if let Some(j) = sh2.lock().unwrap().jobs.get_mut(idx) {
                        j.live
                            .push_str(&format!("[{}]  {}\n", ts(seg.start_ms, '.'), seg.text));
                    }
                    c2.request_repaint();
                })),
                should_abort: Some(Box::new(move || cancel2.load(Ordering::SeqCst))),
                on_chunk: None,
            };
            let t = engine.transcribe_file(&path, &opts, settings.normalize, hooks)?;

            // 4. 存檔
            let mut formats = settings.formats();
            if formats.is_empty() {
                formats.push(Format::Txt);
            }
            let outputs = output::write_all(&t, &path, settings.out_dir.as_deref(), &formats)?;

            let mut sh = shared.lock().unwrap();
            if let Some(j) = sh.jobs.get_mut(idx) {
                j.live = t
                    .segments
                    .iter()
                    .map(|s| format!("[{}]  {}\n", ts(s.start_ms, '.'), s.text))
                    .collect();
                j.plain = output::render(&t, Format::Txt);
                j.outputs = outputs;
                j.status = Status::Done {
                    lang: t.language.clone(),
                    secs: t.elapsed_sec,
                    dur: t.duration_sec,
                };
            }
            Ok(())
        })();

        if let Err(e) = result {
            let st = if cancel.load(Ordering::SeqCst) {
                Status::Cancelled
            } else {
                Status::Failed(format!("{e:#}"))
            };
            set_status(idx, st);
        }
        ctx.request_repaint();
    }

    shared.lock().unwrap().worker_running = false;
    ctx.request_repaint();
}

// ───────────────────────────── 工具函式 ─────────────────────────────

fn collect_media(p: &Path, out: &mut Vec<PathBuf>) {
    if p.is_dir() {
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            entries.sort();
            for e in entries {
                if e.is_dir() {
                    collect_media(&e, out);
                } else if is_media(&e) {
                    out.push(e);
                }
            }
        }
    } else if p.is_file() {
        out.push(p.to_path_buf());
    }
}

fn is_media(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| MEDIA_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

/// 在檔案總管中顯示檔案
fn reveal(file: &Path) {
    use std::process::Command;
    let _ = if cfg!(windows) {
        Command::new("explorer").arg("/select,").arg(file).spawn()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg("-R").arg(file).spawn()
    } else {
        Command::new("xdg-open")
            .arg(file.parent().unwrap_or(Path::new(".")))
            .spawn()
    };
}

/// 優先使用系統的繁體中文字型；找不到時 eframe 會自動從系統字型補字
fn setup_style(ctx: &egui::Context) {
    const CANDIDATES: &[&str] = &[
        "C:\\Windows\\Fonts\\msjh.ttc",
        "C:\\Windows\\Fonts\\msjh.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ];
    if let Some(bytes) = CANDIDATES.iter().find_map(|p| std::fs::read(p).ok()) {
        let mut fonts = egui::FontDefinitions::default();
        fonts
            .font_data
            .insert("cjk".into(), Arc::new(egui::FontData::from_owned(bytes)));
        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(fam).or_default().push("cjk".into());
        }
        ctx.set_fonts(fonts);
    }
    ctx.all_styles_mut(|s| {
        s.text_styles
            .insert(egui::TextStyle::Body, egui::FontId::proportional(15.0));
        s.text_styles
            .insert(egui::TextStyle::Button, egui::FontId::proportional(15.0));
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
    });
}

fn main() -> eframe::Result<()> {
    // 把檔案拖到程式圖示上時，路徑會以參數傳入
    let files: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("soundword 語音轉文字")
            .with_inner_size([960.0, 680.0])
            .with_min_inner_size([640.0, 420.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "soundword",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, files)))),
    )
}
