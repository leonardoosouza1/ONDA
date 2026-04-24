//! FX: risers, downlifters, impacts.

use crate::sets::drumkit::WhiteNoise;
use std::f32::consts::TAU;

/// Render a noise-based riser that crescendos over `dur_secs`.
/// Frequency rises exponentially from `f_start` to `f_end`.
pub fn render_riser(dur_secs: f32, f_start: f32, f_end: f32, sr: u32) -> Vec<f32> {
    let n = (dur_secs * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut rng = WhiteNoise::new(31337);
    let mut out = vec![0.0f32; n];
    let mut phase = 0.0f32;

    for i in 0..n {
        let t = i as f32 * dt;
        let frac = t / dur_secs;
        let env = frac;                                    // linear crescendo
        let freq = f_start * (f_end / f_start).powf(frac); // exponential sweep
        phase += TAU * freq * dt;
        // Mix tonal sweep + filtered noise
        let noise = rng.next() * 0.4;
        out[i] = env * (0.6 * phase.sin() + noise);
    }
    out
}

/// Render a single low-frequency impact (~80Hz boom).
pub fn render_impact(sr: u32) -> Vec<f32> {
    let dur = (0.50 * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut out = vec![0.0f32; dur];
    let mut phase = 0.0f32;
    for i in 0..dur {
        let t = i as f32 * dt;
        let env = (-t / 0.18).exp();
        phase += TAU * 80.0 * dt;
        out[i] = 0.95 * env * phase.sin();
    }
    out
}

/// Pre-rendered FX bank.
#[derive(Debug, Clone)]
pub struct FxSet {
    pub riser_2bar: Vec<f32>,
    pub impact:     Vec<f32>,
    pub sr: u32,
}

impl FxSet {
    pub fn build(sr: u32, bpm: f32) -> Self {
        let bar_secs = 60.0 / bpm * 4.0;
        Self {
            riser_2bar: render_riser(bar_secs * 2.0, 200.0, 4000.0, sr),
            impact: render_impact(sr),
            sr,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn riser_grows_in_amplitude() {
        let r = render_riser(1.0, 200.0, 2000.0, 22_050);
        let early: f32 = r[..1000].iter().map(|s| s.abs()).sum();
        let late:  f32 = r[r.len()-1000..].iter().map(|s| s.abs()).sum();
        assert!(late > early * 1.5, "riser late energy ({}) should exceed early ({})", late, early);
    }

    #[test]
    fn impact_has_low_freq_punch() {
        let imp = render_impact(44_100);
        assert!(imp.iter().any(|s| s.abs() > 0.5));
    }
}
