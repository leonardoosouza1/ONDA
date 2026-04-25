//! Humanization: timing jitter, amp variation, swing.

use rand::{Rng, SeedableRng};
use rand::rngs::SmallRng;

#[derive(Debug, Clone)]
pub struct Humanizer {
    pub timing_jitter_ms: f32,    // ± ms applied to hit start
    pub amp_jitter: f32,          // ± fraction (0.15 = ±15%)
    pub swing: f32,               // 0..0.3 — delays odd 16ths by this fraction of step
    rng: SmallRng,
}

impl Humanizer {
    pub fn new(seed: u64, timing_jitter_ms: f32, amp_jitter: f32, swing: f32) -> Self {
        Self { timing_jitter_ms, amp_jitter, swing, rng: SmallRng::seed_from_u64(seed) }
    }

    /// Returns sample-offset to delay this hit by, given samples_per_step and sr.
    pub fn timing_offset_samples(&mut self, bar_step: usize, samples_per_step: usize, sr: u32) -> usize {
        let mut offset = 0.0f32;
        // Swing: odd 16ths get delayed
        if bar_step % 2 == 1 {
            offset += self.swing * samples_per_step as f32;
        }
        // Jitter
        if self.timing_jitter_ms > 0.0 {
            let j: f32 = self.rng.gen_range(-1.0..1.0);
            offset += j * self.timing_jitter_ms * 0.001 * sr as f32;
        }
        offset.max(0.0) as usize
    }

    pub fn amp_scale(&mut self) -> f32 {
        if self.amp_jitter <= 0.0 { return 1.0; }
        let j: f32 = self.rng.gen_range(-1.0..1.0);
        (1.0f32 + j * self.amp_jitter).clamp(0.1, 1.5)
    }

    /// Access to the internal RNG for layers needing probability rolls.
    pub fn rng_mut(&mut self) -> &mut SmallRng { &mut self.rng }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amp_scale_within_bounds() {
        let mut h = Humanizer::new(42, 0.0, 0.2, 0.0);
        for _ in 0..100 {
            let v = h.amp_scale();
            assert!(v >= 1.0 - 0.2 - 1e-6, "got {}", v);
            assert!(v <= 1.0 + 0.2 + 1e-6, "got {}", v);
        }
    }

    #[test]
    fn swing_delays_odd_steps_on_average() {
        let mut h = Humanizer::new(7, 0.0, 0.0, 0.2);
        let sps = 1000;
        let mut sum_even = 0usize;
        let mut sum_odd = 0usize;
        for _ in 0..50 {
            sum_even += h.timing_offset_samples(0, sps, 44_100);
            sum_odd  += h.timing_offset_samples(1, sps, 44_100);
        }
        assert!(sum_odd > sum_even, "odd={} even={}", sum_odd, sum_even);
    }
}
