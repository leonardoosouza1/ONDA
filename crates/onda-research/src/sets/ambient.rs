//! Ambient: drones and textures (filtered noise + slow detuned sines).

use crate::sets::drumkit::{lowpass, WhiteNoise};
use std::f32::consts::TAU;

/// Render a slowly evolving drone of duration `dur_secs` at root `root_hz`.
/// Mixes 3 detuned sines + lowpassed noise wash.
pub fn render_drone(dur_secs: f32, root_hz: f32, sr: u32) -> Vec<f32> {
    let n = (dur_secs * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut out = vec![0.0f32; n];
    let detunes = [1.000, 1.005, 0.995];
    let mut phases = [0.0f32; 3];
    for i in 0..n {
        for (k, det) in detunes.iter().enumerate() {
            phases[k] += TAU * root_hz * det * dt;
            out[i] += 0.18 * phases[k].sin();
        }
    }
    // Wash: lowpassed white noise faded in
    let mut rng = WhiteNoise::new(424242);
    let noise: Vec<f32> = (0..n).map(|_| rng.next()).collect();
    let washed = lowpass(&noise, 600.0, sr);
    for (i, &w) in washed.iter().enumerate() {
        let env = (i as f32 / n as f32).min(1.0); // slow fade-in
        out[i] += 0.10 * env * w;
    }
    out
}

#[derive(Debug, Clone)]
pub struct AmbientSet {
    pub drone: Vec<f32>,
}

impl AmbientSet {
    pub fn build(dur_secs: f32, root_hz: f32, sr: u32) -> Self {
        Self { drone: render_drone(dur_secs, root_hz, sr) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drone_is_continuous_audio() {
        let d = render_drone(1.0, 110.0, 22_050);
        assert!(!d.is_empty());
        let nonzero = d.iter().filter(|s| s.abs() > 0.01).count();
        assert!(nonzero > d.len() / 2, "drone should be mostly continuous");
    }
}
