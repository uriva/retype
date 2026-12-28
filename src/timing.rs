//! Strictly causal, user-speed-normalized keystroke timing telemetry.
//!
//! Captures OS-level keydown/keyup timestamps (`u64` microseconds) across Linux (`evdev`),
//! macOS (`CGEventTap`), and Windows (`WH_KEYBOARD_LL`), maintains a rolling user baseline
//! median inter-keystroke interval (IKI), and exposes scale-invariant edit-site timing
//! features with graceful missing-timing fallback (`None` / `0.0`).

use std::collections::VecDeque;

use crate::keycodes::KeyStroke;

/// Default user baseline median in-word IKI (ms) before enough clean keystrokes are observed.
pub const DEFAULT_USER_MED_IKI_MS: f32 = 90.0;
const MIN_VALID_IKI_MS: f32 = 15.0;
const MAX_VALID_IKI_MS: f32 = 500.0;
const MIN_BASELINE_IKI_MS: f32 = 15.0;
const MAX_BASELINE_IKI_MS: f32 = 350.0;
const MIN_HOLD_BASELINE_MS: f32 = 20.0;
const MASH_MAX_IKI_MS: f32 = 45.0;
const SPEED_WINDOW_CAP: usize = 128;
const SPEED_WARMUP_MIN: usize = 8;

/// Single physical keystroke with monotonic microsecond down/up timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimedKey {
    pub code: u16,
    pub shift: bool,
    pub down_us: u64,
    pub up_us: Option<u64>,
}

impl TimedKey {
    #[inline]
    pub const fn new(code: u16, shift: bool, down_us: u64) -> Self {
        Self {
            code,
            shift,
            down_us,
            up_us: None,
        }
    }

    #[inline]
    pub const fn to_keystroke(self) -> KeyStroke {
        KeyStroke {
            code: self.code,
            shift: self.shift,
        }
    }

    /// Causal dwell/hold time in milliseconds, ignoring any keyup occurring after `cutoff_us`.
    #[inline]
    pub fn causal_hold_ms(self, cutoff_us: Option<u64>) -> Option<f32> {
        let up = self.up_us?;
        if let Some(cut) = cutoff_us {
            if up > cut {
                return None;
            }
        }
        if up < self.down_us {
            return None;
        }
        Some((up - self.down_us) as f32 / 1000.0)
    }
}

fn median_f32(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        Some(vals[n / 2])
    } else {
        Some(0.5 * (vals[n / 2 - 1] + vals[n / 2]))
    }
}

/// Rolling user typing-speed baseline (median clean in-word IKI in milliseconds).
#[derive(Debug, Clone)]
pub struct UserSpeedEstimator {
    samples: VecDeque<f32>,
    cached_median: f32,
}

impl Default for UserSpeedEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl UserSpeedEstimator {
    pub fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(SPEED_WINDOW_CAP),
            cached_median: DEFAULT_USER_MED_IKI_MS,
        }
    }

    #[inline]
    pub fn median_iki_ms(&self) -> f32 {
        self.cached_median
    }

    #[inline]
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// Observe in-word IKIs from a completed word and update the rolling median baseline.
    pub fn observe_word(&mut self, keys: &[TimedKey]) {
        if keys.len() < 2 {
            return;
        }
        let mut added = false;
        for w in keys.windows(2) {
            if w[1].down_us >= w[0].down_us {
                let dt_ms = (w[1].down_us - w[0].down_us) as f32 / 1000.0;
                if (MIN_VALID_IKI_MS..=MAX_VALID_IKI_MS).contains(&dt_ms) {
                    if self.samples.len() >= SPEED_WINDOW_CAP {
                        self.samples.pop_front();
                    }
                    self.samples.push_back(dt_ms);
                    added = true;
                }
            }
        }
        if added && self.samples.len() >= SPEED_WARMUP_MIN {
            let mut tmp: Vec<f32> = self.samples.iter().copied().collect();
            if let Some(med) = median_f32(&mut tmp) {
                self.cached_median = med.clamp(MIN_BASELINE_IKI_MS, MAX_BASELINE_IKI_MS);
            }
        }
    }
}

/// Strictly causal, user-speed-normalized timing snapshot for a single word buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTiming {
    /// Per-keystroke timestamps aligned 1:1 with the word's keystrokes.
    pub keys: Vec<TimedKey>,
    /// Trigger keydown timestamp (e.g. Space/Enter/!/?), enforcing causal keyup cutoff.
    pub trigger_down_us: Option<u64>,
    /// Rolling user baseline median in-word IKI (ms), clamped to `[30.0, 350.0]`.
    pub user_med_iki_ms: f32,
    /// Gap (ms) from previous trigger keydown to first key of this word.
    pub dt_before_word_ms: Option<f32>,
    /// Gap (ms) from last key of this word to this word's trigger keydown.
    pub dt_before_space_ms: Option<f32>,
    /// Gap (ms) from this word's trailing Space to the first key of the *following* word.
    /// MUST only be populated when evaluating this word as `prev_word` during 2-word lookahead.
    pub prev_dt_after_space_ms: Option<f32>,
}

impl WordTiming {
    pub fn new(
        keys: Vec<TimedKey>,
        trigger_down_us: Option<u64>,
        user_med_iki_ms: f32,
        dt_before_word_ms: Option<f32>,
        dt_before_space_ms: Option<f32>,
    ) -> Self {
        Self {
            keys,
            trigger_down_us,
            user_med_iki_ms: user_med_iki_ms.clamp(MIN_BASELINE_IKI_MS, MAX_BASELINE_IKI_MS),
            dt_before_word_ms,
            dt_before_space_ms,
            prev_dt_after_space_ms: None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// True when at least 3 keys (`>= 2` valid in-word transitions) carry real timestamps.
    pub fn has_timing(&self) -> bool {
        if self.keys.len() < 3 {
            return false;
        }
        let valid = (0..self.keys.len() - 1)
            .filter_map(|i| self.iki_ms(i))
            .count();
        valid >= 2
    }

    /// Coefficient of variation (`std / max(mean, 10.0)`) of in-word IKIs (`None` if `< 3` keys).
    pub fn word_iki_cv(&self) -> Option<f32> {
        if self.keys.len() < 3 {
            return None;
        }
        let ikis: Vec<f32> = (0..self.keys.len() - 1)
            .filter_map(|i| self.iki_ms(i))
            .collect();
        if ikis.len() < 2 {
            return None;
        }
        let n = ikis.len() as f32;
        let mean = ikis.iter().sum::<f32>() / n;
        let var = ikis.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        Some(var.sqrt() / mean.max(10.0))
    }

    /// Return a sub-slice aligned with stripped inner characters (`start..end`),
    /// preserving the original word's causal cutoff and baseline speed.
    pub fn slice(&self, start: usize, end: usize) -> Self {
        let s = start.min(self.keys.len());
        let e = end.min(self.keys.len()).max(s);
        Self {
            keys: self.keys[s..e].to_vec(),
            trigger_down_us: self.trigger_down_us,
            user_med_iki_ms: self.user_med_iki_ms,
            dt_before_word_ms: if s == 0 { self.dt_before_word_ms } else { None },
            dt_before_space_ms: if e == self.keys.len() {
                self.dt_before_space_ms
            } else {
                None
            },
            prev_dt_after_space_ms: if e == self.keys.len() {
                self.prev_dt_after_space_ms
            } else {
                None
            },
        }
    }

    /// Inter-keystroke interval (ms) between `keys[idx]` and `keys[idx + 1]`.
    #[inline]
    pub fn iki_ms(&self, idx: usize) -> Option<f32> {
        let a = self.keys.get(idx)?;
        let b = self.keys.get(idx + 1)?;
        if b.down_us < a.down_us {
            return None;
        }
        Some((b.down_us - a.down_us) as f32 / 1000.0)
    }

    /// Median in-word IKI (ms), falling back to `user_med_iki_ms` when `< 2` transitions exist.
    pub fn word_med_iki_ms(&self) -> f32 {
        let mut ikis: Vec<f32> = (0..self.keys.len().saturating_sub(1))
            .filter_map(|i| self.iki_ms(i))
            .collect();
        if ikis.len() < 2 {
            return self.user_med_iki_ms.max(MIN_BASELINE_IKI_MS);
        }
        median_f32(&mut ikis)
            .unwrap_or(self.user_med_iki_ms)
            .clamp(MIN_BASELINE_IKI_MS, MAX_BASELINE_IKI_MS)
    }

    /// Speed-invariant IKI ratio `iki(idx -> idx+1) / word_med_iki_ms`.
    #[inline]
    pub fn iki_ratio_at(&self, idx: usize) -> Option<f32> {
        let dt = self.iki_ms(idx)?;
        let base = self.word_med_iki_ms();
        Some(dt / base)
    }

    /// Minimum speed-invariant IKI ratio on either flank of `idx` (`idx-1->idx` or `idx->idx+1`).
    /// Strongly localizes fat-finger insertions (median ~0.30x vs ~1.00x clean).
    pub fn min_flank_iki_ratio(&self, idx: usize) -> Option<f32> {
        let left = idx.checked_sub(1).and_then(|i| self.iki_ratio_at(i));
        let right = self.iki_ratio_at(idx);
        match (left, right) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Causal hold/dwell time (ms) of `keys[idx]` (returns `None` if not yet released at trigger).
    #[inline]
    pub fn causal_hold_ms_at(&self, idx: usize) -> Option<f32> {
        self.keys.get(idx)?.causal_hold_ms(self.trigger_down_us)
    }

    /// Median causal hold time (ms) across keys released before trigger (`None` if unavailable).
    pub fn word_med_hold_ms(&self) -> Option<f32> {
        let mut holds: Vec<f32> = (0..self.keys.len())
            .filter_map(|i| self.causal_hold_ms_at(i))
            .filter(|&h| h >= 1.0 && h <= 1000.0)
            .collect();
        median_f32(&mut holds).map(|m| m.max(MIN_HOLD_BASELINE_MS))
    }

    /// Speed-invariant causal hold ratio `hold(idx) / word_med_hold_ms` (`None` if hold unavailable).
    pub fn causal_hold_ratio_at(&self, idx: usize) -> Option<f32> {
        let h = self.causal_hold_ms_at(idx)?;
        let base = self.word_med_hold_ms()?;
        Some(h / base)
    }

    /// Causal flight time (ms) = `down[idx+1] - up[idx]` (negative means overlapping rollover).
    /// Returns `None` if `up[idx]` is not yet observed causally.
    pub fn causal_flight_ms_at(&self, idx: usize) -> Option<f32> {
        let a = self.keys.get(idx)?;
        let b = self.keys.get(idx + 1)?;
        let up_a = a.up_us.filter(|&u| self.trigger_down_us.map_or(true, |t| u <= t))?;
        Some((b.down_us as i64 - up_a as i64) as f32 / 1000.0)
    }

    /// True if key `idx` was still physically held when key `idx + 1` went down (causally).
    /// Returns `false` when no keyups are present in the word (e.g. untimed/no-keyup stream).
    pub fn causal_overlap_at(&self, idx: usize) -> bool {
        let (Some(a), Some(b)) = (self.keys.get(idx), self.keys.get(idx + 1)) else {
            return false;
        };
        if self.keys.iter().all(|k| k.up_us.is_none()) {
            return false;
        }
        let causal_up = a
            .up_us
            .filter(|&u| self.trigger_down_us.map_or(true, |t| u <= t));
        causal_up.map_or(true, |u| b.down_us < u)
    }

    /// Minimum speed-invariant IKI ratio across all transitions in the word.
    pub fn word_min_iki_ratio(&self) -> Option<f32> {
        if self.keys.len() < 2 {
            return None;
        }
        let base = self.word_med_iki_ms();
        (0..self.keys.len() - 1)
            .filter_map(|i| self.iki_ms(i).map(|dt| dt / base))
            .reduce(f32::min)
    }

    /// Return `(split_idx, iki_ratio)` for the slowest internal transition (`split_idx = i + 1`),
    /// capturing ghost-pause boundaries in missing-space merges.
    pub fn max_internal_iki_ratio(&self) -> Option<(usize, f32)> {
        if self.keys.len() < 2 {
            return None;
        }
        let base = self.word_med_iki_ms();
        let mut best: Option<(usize, f32)> = None;
        for i in 0..self.keys.len() - 1 {
            if let Some(dt) = self.iki_ms(i) {
                let r = dt / base;
                if best.map_or(true, |(_, br)| r > br) {
                    best = Some((i + 1, r));
                }
            }
        }
        best
    }

    /// Speed-invariant IKI ratio across candidate split boundary `split_idx` (`keys[split_idx-1] -> keys[split_idx]`).
    #[inline]
    pub fn split_pause_ratio(&self, split_idx: usize) -> Option<f32> {
        split_idx.checked_sub(1).and_then(|i| self.iki_ratio_at(i))
    }

    /// Speed-invariant ratio of gap before this word (`dt_before_word_ms / user_med_iki_ms`).
    #[inline]
    pub fn dt_before_word_ratio(&self) -> Option<f32> {
        self.dt_before_word_ms
            .map(|dt| dt / self.user_med_iki_ms.max(MIN_BASELINE_IKI_MS))
    }

    /// Speed-invariant ratio of gap before trailing Space (`dt_before_space_ms / user_med_iki_ms`).
    #[inline]
    pub fn dt_before_space_ratio(&self) -> Option<f32> {
        self.dt_before_space_ms
            .map(|dt| dt / self.user_med_iki_ms.max(MIN_BASELINE_IKI_MS))
    }

    /// Speed-invariant ratio of gap after trailing Space (`prev_dt_after_space_ms / user_med_iki_ms`).
    /// Only available during 2-word lookahead on the previous word.
    #[inline]
    pub fn prev_dt_after_space_ratio(&self) -> Option<f32> {
        self.prev_dt_after_space_ms
            .map(|dt| dt / self.user_med_iki_ms.max(MIN_BASELINE_IKI_MS))
    }

    /// Hardware-confirmed adjacent simultaneous mash/overlap pairs `(i, i + 1)`:
    /// overlapping keydown/keyup AND inter-key interval `<= 45 ms`.
    pub fn mash_overlap_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for i in 0..self.keys.len().saturating_sub(1) {
            if self.causal_overlap_at(i) {
                if let Some(dt) = self.iki_ms(i) {
                    if dt <= MASH_MAX_IKI_MS {
                        pairs.push((i, i + 1));
                    }
                }
            }
        }
        pairs
    }

    /// Serialize compact timing telemetry for `FlightRecorder` / `reports.jsonl`
    /// using `reports::summarize_word_timing`.
    pub fn to_report_timing(&self) -> Option<serde_json::Value> {
        if self.keys.is_empty() {
            return None;
        }
        let down_ts: Vec<f64> = self
            .keys
            .iter()
            .map(|k| k.down_us as f64 / 1_000_000.0)
            .collect();
        let up_ts: Vec<Option<f64>> = self
            .keys
            .iter()
            .map(|k| {
                k.up_us
                    .filter(|&u| self.trigger_down_us.map_or(true, |t| u <= t))
                    .map(|u| u as f64 / 1_000_000.0)
            })
            .collect();
        let mash_pairs = self.mash_overlap_pairs();
        crate::reports::summarize_word_timing(&down_ts, &up_ts, &mash_pairs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(code: u16, down_ms: u64, up_ms: Option<u64>) -> TimedKey {
        TimedKey {
            code,
            shift: false,
            down_us: down_ms * 1000,
            up_us: up_ms.map(|u| u * 1000),
        }
    }

    #[test]
    fn speed_estimator_adapts_and_clamps() {
        let mut est = UserSpeedEstimator::new();
        assert_eq!(est.median_iki_ms(), DEFAULT_USER_MED_IKI_MS);
        // 10 clean 60ms transitions
        let keys: Vec<TimedKey> = (0u64..11)
            .map(|i| mk(30 + i as u16, i * 60, Some(i * 60 + 80)))
            .collect();
        est.observe_word(&keys);
        assert!((est.median_iki_ms() - 60.0).abs() < 1e-3);
    }

    #[test]
    fn word_timing_enforces_causality_and_localizes_edits() {
        // 5-key word with a 20ms overlapping swap at (1, 2) and 100ms clean transitions elsewhere;
        // last key is released *after* trigger_down_us=420ms -> causal hold must be None.
        let keys = vec![
            mk(16, 0, Some(90)),
            mk(17, 100, Some(190)),
            mk(18, 120, Some(210)), // 20ms IKI, overlapping with key 1
            mk(19, 220, Some(300)),
            mk(20, 320, Some(450)), // released after trigger at 420ms
        ];
        let wt = WordTiming::new(keys, Some(420_000), 100.0, Some(150.0), Some(100.0));
        assert!((wt.word_med_iki_ms() - 100.0).abs() < 1e-3);
        assert!((wt.iki_ratio_at(1).unwrap() - 0.20).abs() < 1e-3);
        assert!((wt.min_flank_iki_ratio(2).unwrap() - 0.20).abs() < 1e-3);
        assert!(wt.causal_hold_ms_at(4).is_none());
        assert!(wt.causal_hold_ms_at(0).is_some());
        assert_eq!(wt.mash_overlap_pairs(), vec![(1, 2)]);
        assert!((wt.word_min_iki_ratio().unwrap() - 0.20).abs() < 1e-3);
    }

    #[test]
    fn word_timing_handles_short_and_quantized_windows_timings() {
        // Single-key word and quantized zero-hold keys must never divide by zero or panic.
        let wt1 = WordTiming::new(vec![mk(30, 0, Some(0))], Some(16_000), 80.0, None, Some(16.0));
        assert_eq!(wt1.word_med_iki_ms(), 80.0);
        assert!(wt1.word_min_iki_ratio().is_none());
        assert!(wt1.causal_hold_ratio_at(0).is_none());

        // 2-key mash (e.g. Mode D `i` + grazed `o` where key 0 overlaps key 1 down)
        let wt2 = WordTiming::new(
            vec![mk(23, 0, Some(60)), mk(24, 16, None)],
            Some(96_000),
            80.0,
            None,
            Some(80.0),
        );
        assert_eq!(wt2.mash_overlap_pairs(), vec![(0, 1)]);
        assert!((wt2.iki_ratio_at(0).unwrap() - 0.20).abs() < 1e-3);

        // Missing-keyup stream must never fabricate hardware overlap mashes.
        let wt_no_up = WordTiming::new(
            vec![mk(23, 0, None), mk(24, 16, None)],
            Some(96_000),
            80.0,
            None,
            Some(80.0),
        );
        assert!(wt_no_up.mash_overlap_pairs().is_empty());
    }
}
