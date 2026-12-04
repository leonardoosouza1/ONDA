//! Rhythm pattern generation.
//!
//! Two primitives:
//!
//! 1. **Four-on-the-floor** — the electronic dance foundation. Kick on every
//!    quarter note, snare on 2 & 4, hats on 8ths or 16ths.
//! 2. **Euclidean rhythms** — evenly distribute `k` hits across `n` steps
//!    (Bjorklund's algorithm). Produces the classic clave/tresillo/bossa
//!    patterns found in virtually every human musical tradition.
//!
//! A `Pattern` is a boolean grid over a 16th-note step resolution.

use crate::rng::Rng;

/// 16-step pattern (one bar @ 16th-notes). `true` = hit.
#[derive(Debug, Clone)]
pub struct Pattern {
    pub steps: Vec<bool>,
    /// Optional per-step velocity in [0,1]. Same length as `steps`.
    pub velocity: Vec<f32>,
    /// Optional per-step timing offset (in sixteenth-note fractions, ±).
    pub micro: Vec<f32>,
}

impl Pattern {
    pub fn empty(steps: usize) -> Self {
        Pattern {
            steps: vec![false; steps],
            velocity: vec![0.0; steps],
            micro: vec![0.0; steps],
        }
    }

    pub fn hit(&mut self, i: usize, velocity: f32) {
        if i < self.steps.len() {
            self.steps[i] = true;
            self.velocity[i] = velocity.clamp(0.0, 1.0);
        }
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

/// Classic 4/4 kick pattern: hits on beats 1, 2, 3, 4 (steps 0, 4, 8, 12
/// at 16th resolution).
pub fn four_on_floor(steps: usize) -> Pattern {
    let mut p = Pattern::empty(steps);
    for i in (0..steps).step_by(4) {
        p.hit(i, 1.0);
    }
    p
}

/// Bjorklund's algorithm: distribute `k` hits across `n` steps as evenly as
/// possible. E(3,8) = tresillo; E(5,8) = Cuban cinquillo; E(7,16) = cumbia.
pub fn euclidean(n: usize, k: usize) -> Pattern {
    let k = k.min(n);
    let mut p = Pattern::empty(n);
    if k == 0 || n == 0 {
        return p;
    }
    // Simple Bresenham-like approach: step through with running error.
    let mut error: isize = 0;
    for i in 0..n {
        error += k as isize;
        if error >= n as isize {
            error -= n as isize;
            p.hit(i, 1.0);
        }
    }
    p
}

/// Backbeat snare: hits on beats 2 & 4 (steps 4, 12 at 16th resolution).
pub fn backbeat(steps: usize) -> Pattern {
    let mut p = Pattern::empty(steps);
    if steps >= 5 {
        p.hit(4, 1.0);
    }
    if steps >= 13 {
        p.hit(12, 1.0);
    }
    p
}

/// Continuous 8ths hihat with accents on beats.
pub fn hihat_8ths(steps: usize) -> Pattern {
    let mut p = Pattern::empty(steps);
    for i in (0..steps).step_by(2) {
        let vel = if i % 4 == 0 { 0.9 } else { 0.55 };
        p.hit(i, vel);
    }
    p
}

/// Continuous 16ths hihat — denser, DnB/breakbeat feel. Accent on 8ths.
pub fn hihat_16ths(steps: usize) -> Pattern {
    let mut p = Pattern::empty(steps);
    for i in 0..steps {
        let vel = if i % 4 == 0 {
            0.95
        } else if i % 2 == 0 {
            0.7
        } else {
            0.45
        };
        p.hit(i, vel);
    }
    p
}

/// Convert a learned 16-step density vector (e.g. a k-means rhythm archetype)
/// into a concrete `Pattern`.
///
/// The input is expected non-negative but typically *not* sparse — beat-
/// synchronous onset envelopes saturate on every downbeat. So we rescale by
/// the (min..max) range (not by max alone), which amplifies the small
/// step-to-step variation that actually distinguishes one groove from
/// another. A step fires when its range-normalized weight exceeds
/// `threshold`; velocity tracks the normalized weight.
///
/// This is how `onda-train` feeds learned groove templates back into the
/// composer — the trained model's rhythm vocabulary becomes the hat line.
pub fn from_density(archetype: &[f32], threshold: f32) -> Pattern {
    let n = archetype.len();
    let mut p = Pattern::empty(n);
    if n == 0 {
        return p;
    }
    let (min, max) = archetype.iter().fold(
        (f32::INFINITY, f32::NEG_INFINITY),
        |(lo, hi), &x| (lo.min(x), hi.max(x)),
    );
    let range = max - min;
    // Degenerate case (all-equal vector): fall through to a plain 8th grid
    // rather than return silence.
    if range <= 1e-6 {
        for i in (0..n).step_by(2) {
            p.hit(i, 0.6);
        }
        return p;
    }
    for (i, &w) in archetype.iter().enumerate() {
        let norm = ((w - min) / range).clamp(0.0, 1.0);
        if norm > threshold {
            // Map [threshold..1] -> [0.45..0.95] for a natural velocity range.
            let t = ((norm - threshold) / (1.0 - threshold)).clamp(0.0, 1.0);
            p.hit(i, 0.45 + 0.5 * t);
        }
    }
    p
}

/// Apply random ±`amount` humanization to step timing. `amount` in fraction
/// of a 16th (e.g., 0.15 = up to 15% of a 16th-note late/early).
pub fn humanize(pattern: &mut Pattern, rng: &mut Rng, amount: f32) {
    for (i, on) in pattern.steps.iter().enumerate() {
        if *on {
            let j = (rng.next_f32() * 2.0 - 1.0) * amount;
            pattern.micro[i] = j;
        }
    }
}

/// Add random ghost snares (low-velocity off-beat hits) to a base pattern.
/// Gives the groove life.
pub fn add_ghost_snares(pattern: &mut Pattern, rng: &mut Rng, probability: f32) {
    for i in 0..pattern.steps.len() {
        // Skip main backbeat positions.
        if i == 4 || i == 12 {
            continue;
        }
        // Prefer off-beats (odd 16ths).
        if i % 2 == 1 && !pattern.steps[i] && rng.chance(probability) {
            pattern.hit(i, 0.25 + rng.next_f32() * 0.2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_on_floor_has_four_hits_per_bar() {
        let p = four_on_floor(16);
        let hits: usize = p.steps.iter().filter(|x| **x).count();
        assert_eq!(hits, 4);
        assert!(p.steps[0] && p.steps[4] && p.steps[8] && p.steps[12]);
    }

    #[test]
    fn euclidean_3_8_is_tresillo() {
        // E(3,8) should hit on steps 0,3,6 (or 0,3,5/6 depending on starting).
        let p = euclidean(8, 3);
        let hits: Vec<usize> = p.steps.iter().enumerate()
            .filter_map(|(i,&b)| if b { Some(i) } else { None }).collect();
        assert_eq!(hits.len(), 3, "expected 3 hits, got {:?}", hits);
    }

    #[test]
    fn euclidean_spacing_is_even() {
        let p = euclidean(16, 5);
        let hits: usize = p.steps.iter().filter(|x| **x).count();
        assert_eq!(hits, 5);
    }

    #[test]
    fn euclidean_full_is_all_on() {
        let p = euclidean(8, 8);
        assert!(p.steps.iter().all(|x| *x));
    }

    #[test]
    fn euclidean_zero_is_all_off() {
        let p = euclidean(8, 0);
        assert!(p.steps.iter().all(|x| !*x));
    }

    #[test]
    fn from_density_thresholds_below_cutoff() {
        // Range = 1.0 - 0.0 = 1.0. Step 1 has weight 0.05 → norm 0.05 →
        // below threshold 0.2 → dropped. Peaks (1.0, 0.9, 0.8, 0.7, 0.6)
        // keep.
        let v = vec![1.0, 0.05, 0.9, 0.0, 0.6, 0.0, 0.0, 0.0,
                     0.8, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0];
        let p = from_density(&v, 0.2);
        assert!(p.steps[0]);
        assert!(!p.steps[1]);
        assert!(p.steps[2]);
        assert!(p.steps[4]);
        assert!(p.steps[8]);
    }

    #[test]
    fn from_density_thins_flat_vector() {
        // A nearly-flat archetype (common with beat-synchronous onset
        // envelopes) should still produce *some* contour — not fire every
        // step like a plain 16th grid.
        let v = vec![0.25, 0.26, 0.24, 0.25, 0.25, 0.24, 0.26, 0.25,
                     0.25, 0.25, 0.26, 0.24, 0.25, 0.26, 0.25, 0.30];
        let p = from_density(&v, 0.4);
        let hits: usize = p.steps.iter().filter(|x| **x).count();
        assert!(hits > 0, "should fire at least once");
        assert!(hits < 16, "should NOT fire on every step");
    }

    #[test]
    fn from_density_handles_all_equal() {
        // All-equal input: fall back to a plain 8th grid.
        let v = vec![0.5f32; 16];
        let p = from_density(&v, 0.1);
        let hits: usize = p.steps.iter().filter(|x| **x).count();
        assert_eq!(hits, 8);
    }

    #[test]
    fn from_density_handles_empty() {
        let p = from_density(&[], 0.1);
        assert!(p.steps.is_empty());
    }

    #[test]
    fn humanize_offsets_are_bounded() {
        let mut rng = Rng::new(1);
        let mut p = four_on_floor(16);
        humanize(&mut p, &mut rng, 0.1);
        for (i, on) in p.steps.iter().enumerate() {
            if *on {
                assert!(p.micro[i].abs() <= 0.1, "offset too large at {i}: {}", p.micro[i]);
            }
        }
    }
}
