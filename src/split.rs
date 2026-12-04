//! 自動分段：在音訊中找出最安靜（最空白）的位置當作切點，
//! 避免把一句話從中間切斷。

use crate::audio::SAMPLE_RATE;

/// 分析用的音框長度：20 ms
const FRAME: usize = SAMPLE_RATE as usize / 50;
/// 比較安靜程度的視窗：0.5 秒（避免切在字與字之間極短的停頓）
const WINDOW_FRAMES: usize = 25;

/// 在 `samples[search_start..]` 範圍內找出平均能量最低的 0.5 秒，
/// 回傳該段中點的位置（樣本索引）作為切點。
///
/// 範圍太短時回傳 `samples.len()`（整段不切）。
pub fn find_quiet_cut(samples: &[f32], search_start: usize) -> usize {
    let start = search_start.min(samples.len());
    let region = &samples[start..];
    let n_frames = region.len() / FRAME;
    if n_frames < WINDOW_FRAMES {
        return samples.len();
    }

    // 每個音框的能量（均方值）
    let energy: Vec<f64> = region
        .chunks_exact(FRAME)
        .map(|f| f.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / FRAME as f64)
        .collect();

    // 滑動視窗加總，找最小值；由後往前掃描，同樣安靜時偏好較後面（分段較長）
    let mut sum: f64 = energy[n_frames - WINDOW_FRAMES..].iter().sum();
    let mut best = (sum, n_frames - WINDOW_FRAMES);
    for i in (0..n_frames - WINDOW_FRAMES).rev() {
        sum += energy[i] - energy[i + WINDOW_FRAMES];
        if sum < best.0 {
            best = (sum, i);
        }
    }
    start + (best.1 + WINDOW_FRAMES / 2) * FRAME
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = SAMPLE_RATE as usize;

    /// 產生「說話」訊號：有起伏的正弦波
    fn speech(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / SR as f32;
                0.5 * (t * 220.0 * std::f32::consts::TAU).sin() * (0.6 + 0.4 * (t * 3.0).sin())
            })
            .collect()
    }

    #[test]
    fn cuts_inside_silent_gap() {
        // 0~60s 說話，60~61s 安靜（帶微弱雜音），61~80s 說話
        let mut s = speech(60 * SR);
        s.extend((0..SR).map(|i| 0.002 * ((i * 7919 % 100) as f32 / 50.0 - 1.0)));
        s.extend(speech(19 * SR));
        let cut = find_quiet_cut(&s, 45 * SR);
        assert!(
            (60 * SR..61 * SR).contains(&cut),
            "cut at {:.2}s",
            cut as f32 / SR as f32
        );
    }

    #[test]
    fn picks_the_quietest_of_several_pauses() {
        let mut s = speech(30 * SR);
        s.extend(std::iter::repeat_n(0.05, SR)); // 較小聲的停頓
        s.extend(speech(10 * SR));
        s.extend(std::iter::repeat_n(0.0, SR)); // 完全安靜
        s.extend(speech(10 * SR));
        let cut = find_quiet_cut(&s, 20 * SR);
        assert!((41 * SR..42 * SR).contains(&cut));
    }

    #[test]
    fn short_region_is_not_cut() {
        let s = speech(SR / 10);
        assert_eq!(find_quiet_cut(&s, 0), s.len());
    }
}
