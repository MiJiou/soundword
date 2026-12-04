//! 語音辨識核心：包裝 whisper.cpp（透過 whisper-rs）。

use crate::audio::{self, SAMPLE_RATE};
use crate::output::{Segment, Transcript};
use anyhow::{Context, Result, anyhow, bail};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
    WhisperVadParams,
};
use zhconv::{Variant, zhconv};

/// 中文輸出字形
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
pub enum ChineseScript {
    /// 不轉換（保留模型原始輸出）
    None,
    /// 台灣正體（含台灣慣用詞）
    Tw,
    /// 香港繁體
    Hk,
    /// 中國大陸簡體
    Cn,
}

impl ChineseScript {
    fn variant(self) -> Option<Variant> {
        match self {
            Self::None => None,
            Self::Tw => Some(Variant::ZhTW),
            Self::Hk => Some(Variant::ZhHK),
            Self::Cn => Some(Variant::ZhCN),
        }
    }

    /// 引導模型輸出對應字形與標點的提示詞
    fn default_prompt(self) -> Option<&'static str> {
        match self {
            Self::Tw | Self::Hk => Some("以下是一段繁體中文的逐字稿，包含完整的標點符號。"),
            Self::Cn => Some("以下是一段简体中文的逐字稿，包含完整的标点符号。"),
            Self::None => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    /// 語言代碼（zh, en, ja…），None 代表自動偵測
    pub language: Option<String>,
    /// 翻譯成英文
    pub translate: bool,
    pub threads: i32,
    /// beam search 寬度；0 = greedy（最快）
    pub beam_size: i32,
    /// 初始提示詞：可放專有名詞、人名，提升辨識準確度
    pub prompt: Option<String>,
    pub chinese: ChineseScript,
    /// VAD 模型路徑：跳過靜音段，加速並減少幻覺文字
    pub vad_model: Option<PathBuf>,
    /// 每段字幕最大字元數（0 = 不限制）
    pub max_len: i32,
    /// 自動分段長度（秒）：長檔案會在接近這個長度的最安靜處切開；0 = 不切
    pub chunk_secs: f64,
}

/// 每段結尾不採用、交給下一段重做的長度（毫秒）
const TAIL_MS: i64 = 30_000;

/// 分段回呼：(段落編號, 開始毫秒, 結束毫秒)
pub type ChunkHook = Box<dyn FnMut(usize, i64, i64)>;

/// 辨識過程的回呼：進度、即時段落、取消
pub struct Hooks {
    pub on_progress: Box<dyn FnMut(i32)>,
    pub on_segment: Option<Box<dyn FnMut(Segment)>>,
    /// 回傳 true 代表要中止辨識
    pub should_abort: Option<Box<dyn FnMut() -> bool>>,
    /// 開始處理第 n 段時呼叫：(段落編號, 開始毫秒, 結束毫秒)
    pub on_chunk: Option<ChunkHook>,
}

impl Default for Hooks {
    fn default() -> Self {
        Self {
            on_progress: Box::new(|_| {}),
            on_segment: None,
            should_abort: None,
            on_chunk: None,
        }
    }
}

pub struct Transcriber {
    ctx: WhisperContext,
}

impl Transcriber {
    pub fn new(model: &Path, use_gpu: bool, flash_attn: bool) -> Result<Self> {
        // 把 whisper.cpp 的大量 log 導向 Rust log（未啟用即靜音）
        whisper_rs::install_logging_hooks();

        let mut cp = WhisperContextParameters::default();
        cp.use_gpu(
            use_gpu
                && cfg!(any(
                    feature = "cuda",
                    feature = "metal",
                    feature = "vulkan",
                    feature = "hipblas"
                )),
        );
        cp.flash_attn(flash_attn);

        let ctx = WhisperContext::new_with_params(
            model
                .to_str()
                .ok_or_else(|| anyhow!("模型路徑含有非 UTF-8 字元"))?,
            cp,
        )
        .with_context(|| format!("載入模型失敗: {}", model.display()))?;
        Ok(Self { ctx })
    }

    /// 辨識整個檔案。長檔案會自動在最安靜的地方切段處理，
    /// 記憶體用量與檔案長度無關，時間軸會自動接回原始位置。
    pub fn transcribe_file(
        &self,
        file: &Path,
        opt: &Options,
        normalize: bool,
        hooks: Hooks,
    ) -> Result<Transcript> {
        let sr = SAMPLE_RATE as usize;
        let total_samples = audio::probe_duration(file).map(|d| (d * sr as f64) as usize);
        let mut stream = audio::Stream::open(file, normalize)?;
        let mut state = self.ctx.create_state().context("建立 whisper state 失敗")?;
        let hooks = Rc::new(RefCell::new(hooks));

        // 每段長度與搜尋切點的範圍（每段最後 25%，最多 2 分鐘）
        let chunk_len = if opt.chunk_secs > 0.0 {
            ((opt.chunk_secs * sr as f64) as usize).max(90 * sr)
        } else {
            usize::MAX
        };
        let search_len = (chunk_len / 4).min(120 * sr);
        let read_block = 60 * sr;

        let mut language = opt.language.clone();
        let mut buf: Vec<f32> = Vec::new();
        let mut offset = 0usize; // buf[0] 在原始音訊中的位置
        let mut eof = false;
        let mut segments: Vec<Segment> = Vec::new();
        let mut index = 0;
        let t0 = Instant::now();

        loop {
            // 讀到足夠一段的長度
            while !eof && buf.len() < chunk_len {
                let want = read_block.min(chunk_len - buf.len());
                if stream.read(want, &mut buf)? == 0 {
                    eof = true;
                }
            }
            if buf.is_empty() {
                break;
            }
            if let Some(abort) = hooks.borrow_mut().should_abort.as_mut()
                && abort()
            {
                bail!("已取消");
            }

            // 決定切點：檔案結尾就整段處理，否則找最安靜處
            let cut = if eof {
                buf.len()
            } else {
                crate::split::find_quiet_cut(&buf, buf.len().saturating_sub(search_len))
            };
            let offset_ms = (offset as i64 * 1000) / sr as i64;
            let end_ms = ((offset + cut) as i64 * 1000) / sr as i64;
            if let Some(f) = hooks.borrow_mut().on_chunk.as_mut() {
                f(index, offset_ms, end_ms);
            }

            // 用前一段結尾的文字當提示，讓上下文連貫
            let tail = segments
                .iter()
                .rev()
                .take(3)
                .rev()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let base = opt.prompt.clone().or_else(|| {
                let lang = language.as_deref().or(opt.language.as_deref());
                (lang == Some("zh") && !opt.translate)
                    .then(|| opt.chinese.default_prompt().map(str::to_string))
                    .flatten()
            });
            let prompt = match (base, tail.is_empty()) {
                (Some(b), false) => Some(format!("{b} {tail}")),
                (Some(b), true) => Some(b),
                (None, false) => Some(tail),
                (None, true) => None,
            };

            // 進度換算成整個檔案的百分比
            let progress_map = match total_samples {
                Some(t) if t > 0 => (offset as f64 / t as f64, cut as f64 / t as f64),
                _ => (0.0, 1.0),
            };

            // 每段最後 30 秒（Whisper 的最後一個視窗）容易受截斷影響，
            // 這段時間內開始的句子先不採用，留給下一段從句首重新辨識
            let hold_from_ms = if eof { i64::MAX } else { end_ms - TAIL_MS };
            let (mut segs, lang, held) = self.run_chunk(
                &mut state,
                &buf[..cut],
                opt,
                language.as_deref(),
                prompt.as_deref(),
                offset_ms,
                hold_from_ms,
                &hooks,
                progress_map,
            )?;
            // 第一段偵測到的語言沿用到後面各段，結果更一致
            if language.is_none() {
                language = Some(lang);
            }

            let mut consumed = cut;
            let first_held = segs.iter().position(|s| s.start_ms >= hold_from_ms);
            match first_held {
                Some(i) if i > 0 => {
                    let start_ms = (segs[i].start_ms - 200).max(segs[i - 1].end_ms);
                    consumed = (((start_ms - offset_ms).max(0) as usize) * sr / 1000).min(cut);
                    segs.truncate(i);
                }
                _ => {
                    // 找不到合適的句首可以接續，就整段採用
                    if let Some(f) = hooks.borrow_mut().on_segment.as_mut() {
                        held.into_iter().for_each(&mut *f);
                    }
                }
            }
            segments.extend(segs);

            buf.drain(..consumed);
            offset += consumed;
            index += 1;
            if eof && buf.is_empty() {
                break;
            }
        }
        (hooks.borrow_mut().on_progress)(100);

        Ok(Transcript {
            file: file.display().to_string(),
            language: language.unwrap_or_else(|| "unknown".into()),
            duration_sec: offset as f64 / sr as f64,
            elapsed_sec: t0.elapsed().as_secs_f64(),
            segments,
        })
    }

    /// 辨識一段音訊，回傳（已加上時間偏移的段落, 偵測到的語言, 暫不即時顯示的段尾句子）
    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &self,
        state: &mut WhisperState,
        samples: &[f32],
        opt: &Options,
        language: Option<&str>,
        prompt: Option<&str>,
        offset_ms: i64,
        hold_from_ms: i64,
        hooks: &Rc<RefCell<Hooks>>,
        (base, scale): (f64, f64),
    ) -> Result<(Vec<Segment>, String, Vec<Segment>)> {
        let strategy = if opt.beam_size > 1 {
            SamplingStrategy::BeamSearch {
                beam_size: opt.beam_size,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };
        let mut params = FullParams::new(strategy);
        params.set_n_threads(opt.threads);
        params.set_translate(opt.translate);
        params.set_language(Some(language.unwrap_or("auto")));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        // 抑制 [音樂]、(笑聲) 之類的非語音標記
        params.set_suppress_nst(true);
        params.set_suppress_blank(true);
        if opt.max_len > 0 {
            params.set_max_len(opt.max_len);
            params.set_split_on_word(true);
            params.set_token_timestamps(true);
        }
        if let Some(p) = prompt {
            params.set_initial_prompt(p);
        }
        if let Some(vad) = &opt.vad_model {
            params.set_vad_model_path(vad.to_str());
            let mut vp = WhisperVadParams::new();
            vp.set_threshold(0.5);
            vp.set_min_speech_duration(250);
            vp.set_min_silence_duration(100);
            vp.set_speech_pad(200);
            params.set_vad_params(vp);
            params.enable_vad(true);
        }

        let variant = if opt.translate {
            None
        } else {
            opt.chinese.variant()
        };
        // 只有中文才做字形轉換（避免誤改日文漢字）
        let convert = move |s: &str, is_zh: bool| -> String {
            let s = s.trim();
            match variant {
                Some(v) if is_zh => zhconv(s, v),
                _ => s.to_string(),
            }
        };
        let live_is_zh = language == Some("zh");

        let h = hooks.clone();
        params.set_progress_callback_safe(move |p: i32| {
            let overall = (base + scale * p.clamp(0, 100) as f64 / 100.0) * 100.0;
            (h.borrow_mut().on_progress)(overall.clamp(0.0, 99.0) as i32);
        });
        // 段尾的句子可能會被捨棄重做，先不即時顯示
        let held: Rc<RefCell<Vec<Segment>>> = Rc::default();
        if hooks.borrow().on_segment.is_some() {
            let h = hooks.clone();
            let held = held.clone();
            params.set_segment_callback_safe(move |d: whisper_rs::SegmentCallbackData| {
                let text = convert(&d.text, live_is_zh);
                if text.is_empty() || is_noise(&text) {
                    return;
                }
                // whisper 回傳的時間單位是 10 ms
                let seg = Segment {
                    start_ms: offset_ms + d.start_timestamp * 10,
                    end_ms: offset_ms + d.end_timestamp * 10,
                    text,
                };
                if seg.start_ms >= hold_from_ms {
                    held.borrow_mut().push(seg);
                } else if let Some(f) = h.borrow_mut().on_segment.as_mut() {
                    f(seg);
                }
            });
        }
        if hooks.borrow().should_abort.is_some() {
            let h = hooks.clone();
            // 注意：whisper-rs 0.16 的 set_abort_callback_safe 內部把指標轉回 F，
            // 只有 F 本身是 Box<dyn FnMut() -> bool> 時才正確，否則會記憶體錯誤
            let abort: Box<dyn FnMut() -> bool> =
                Box::new(move || h.borrow_mut().should_abort.as_mut().is_some_and(|f| f()));
            params.set_abort_callback_safe(abort);
        }

        state
            .full(params, samples)
            .context("語音辨識失敗或已取消")?;

        let lang = whisper_rs::get_lang_str(state.full_lang_id_from_state())
            .unwrap_or("unknown")
            .to_string();

        let mut segments = Vec::new();
        for seg in state.as_iter() {
            let raw = seg
                .to_str_lossy()
                .map(|c| c.into_owned())
                .unwrap_or_default();
            let text = convert(&raw, lang == "zh");
            if text.is_empty() || is_noise(&text) {
                continue;
            }
            segments.push(Segment {
                start_ms: offset_ms + seg.start_timestamp() * 10,
                end_ms: offset_ms + seg.end_timestamp() * 10,
                text,
            });
        }
        let held = std::mem::take(&mut *held.borrow_mut());
        Ok((segments, lang, held))
    }
}

/// 過濾 whisper 在靜音段常見的幻覺/標記文字
fn is_noise(text: &str) -> bool {
    let t = text.trim();
    // 只有標點符號（例如「。。。。」）
    if t.chars().all(|c| !c.is_alphanumeric()) {
        return true;
    }
    (t.starts_with('[') && t.ends_with(']'))
        || (t.starts_with('(') && t.ends_with(')'))
        || (t.starts_with('（') && t.ends_with('）'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplified_to_taiwan_traditional() {
        let v = ChineseScript::Tw.variant().unwrap();
        assert_eq!(zhconv("这个软件说的话", v), "這個軟體說的話");
    }

    #[test]
    fn noise_filter() {
        assert!(is_noise("[BLANK_AUDIO]"));
        assert!(is_noise("（音樂）"));
        assert!(is_noise("。。。、。"));
        assert!(!is_noise("大家好"));
    }
}
