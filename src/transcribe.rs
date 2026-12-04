//! 語音辨識核心：包裝 whisper.cpp（透過 whisper-rs）。

use crate::audio::SAMPLE_RATE;
use crate::output::{Segment, Transcript};
use anyhow::{Context, Result, anyhow};
use std::path::{Path, PathBuf};
use std::time::Instant;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperVadParams,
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
}

/// 辨識過程的回呼：進度、即時段落、取消
pub struct Hooks {
    pub on_progress: Box<dyn FnMut(i32)>,
    pub on_segment: Option<Box<dyn FnMut(Segment)>>,
    /// 回傳 true 代表要中止辨識
    pub should_abort: Option<Box<dyn FnMut() -> bool>>,
}

impl Default for Hooks {
    fn default() -> Self {
        Self {
            on_progress: Box::new(|_| {}),
            on_segment: None,
            should_abort: None,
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

    pub fn transcribe(
        &self,
        file: &Path,
        samples: &[f32],
        opt: &Options,
        hooks: Hooks,
    ) -> Result<Transcript> {
        let mut state = self.ctx.create_state().context("建立 whisper state 失敗")?;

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
        params.set_language(Some(opt.language.as_deref().unwrap_or("auto")));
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

        let prompt = opt.prompt.clone().or_else(|| {
            if opt.language.as_deref() == Some("zh") && !opt.translate {
                opt.chinese.default_prompt().map(str::to_string)
            } else {
                None
            }
        });
        if let Some(p) = &prompt {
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
        let live_is_zh = opt.language.as_deref() == Some("zh");

        let duration_sec = samples.len() as f64 / SAMPLE_RATE as f64;
        let Hooks {
            mut on_progress,
            on_segment,
            should_abort,
        } = hooks;
        params.set_progress_callback_safe(move |p: i32| on_progress(p.clamp(0, 100)));
        if let Some(mut on_segment) = on_segment {
            params.set_segment_callback_safe(move |d: whisper_rs::SegmentCallbackData| {
                let text = convert(&d.text, live_is_zh);
                if !text.is_empty() && !is_noise(&text) {
                    // whisper 回傳的時間單位是 10 ms
                    on_segment(Segment {
                        start_ms: d.start_timestamp * 10,
                        end_ms: d.end_timestamp * 10,
                        text,
                    });
                }
            });
        }
        if let Some(mut abort) = should_abort {
            params.set_abort_callback_safe(abort);
        }

        let t0 = Instant::now();
        state
            .full(params, samples)
            .context("語音辨識失敗或已取消")?;
        let elapsed_sec = t0.elapsed().as_secs_f64();

        let language = whisper_rs::get_lang_str(state.full_lang_id_from_state())
            .unwrap_or("unknown")
            .to_string();

        let mut segments = Vec::new();
        for seg in state.as_iter() {
            let raw = seg
                .to_str_lossy()
                .map(|c| c.into_owned())
                .unwrap_or_default();
            let text = convert(&raw, language == "zh");
            if text.is_empty() || is_noise(&text) {
                continue;
            }
            segments.push(Segment {
                start_ms: seg.start_timestamp() * 10,
                end_ms: seg.end_timestamp() * 10,
                text,
            });
        }

        Ok(Transcript {
            file: file.display().to_string(),
            language,
            duration_sec,
            elapsed_sec,
            segments,
        })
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
