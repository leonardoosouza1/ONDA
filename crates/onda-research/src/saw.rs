//! SawVoice: detunable sawtooth via additive synthesis (1..N harmonics, 1/n amplitude).
//!
//! True sawtooth Fourier series — every partial gets `1/n` amplitude (not `1/n^brightness`).
//! Sounds much fatter than `AdditiveVoice` because high partials remain audible.
//!
//! Includes attack/decay envelope, vibrato (pitch LFO), and a 1-pole-style
//! lowpass cutoff envelope for synth-like motion.

use std::f32::consts::TAU;

#[derive(Debug, Clone)]
pub struct SawVoice {
    pub f0: f32,
    pub n_harmonics: usize,        // 16-32 typical
    pub detune_cents: f32,         // detune from f0 in cents (1200 = octave)
    pub attack_sec: f32,           // attack envelope time
    pub decay_sec: f32,            // release after attack
    pub hit_dur_sec: f32,
    /// Vibrato: pitch LFO depth in cents (0 = off).
    pub vibrato_cents: f32,
    pub vibrato_hz: f32,
    /// Lowpass filter envelope: cutoff sweeps from start_hz → end_hz over decay_sec.
    pub lp_start_hz: f32,
    pub lp_end_hz: f32,
}

impl SawVoice {
    pub fn render_hit(&self, amp: f32, sr: u32) -> Vec<f32> {
        let n_samples = (self.hit_dur_sec * sr as f32).ceil() as usize;
        let dt = 1.0 / sr as f32;
        let mut out = vec![0.0f32; n_samples];

        // Detune multiplier
        let detune_mul = 2f32.powf(self.detune_cents / 1200.0);
        let f0 = self.f0 * detune_mul;

        // Attack-decay envelope: linear ramp up over attack, exp decay after
        let attack_samples = (self.attack_sec * sr as f32) as usize;

        // Pre-compute partial amps (1/n)
        let n_h = self.n_harmonics.max(1);

        // Per-sample synthesis
        for i in 0..n_samples {
            let t = i as f32 * dt;
            let env = if i < attack_samples {
                i as f32 / attack_samples.max(1) as f32
            } else {
                let t_decay = t - self.attack_sec;
                (-t_decay / self.decay_sec).exp()
            };

            // Vibrato LFO
            let vib = if self.vibrato_cents > 0.0 {
                let lfo = (TAU * self.vibrato_hz * t).sin();
                2f32.powf(self.vibrato_cents * lfo / 1200.0)
            } else { 1.0 };
            let f_now = f0 * vib;

            // Lowpass filter cutoff sweep
            let frac = if self.decay_sec > 0.0 { (t / self.decay_sec).clamp(0.0, 1.0) } else { 0.0 };
            let cutoff = self.lp_start_hz + (self.lp_end_hz - self.lp_start_hz) * frac;

            // Sum partials with simple "filter" via amp rolloff above cutoff
            let mut s = 0.0f32;
            for n in 1..=n_h {
                let f_n = f_now * n as f32;
                if f_n > sr as f32 / 2.0 { break; }
                let partial_amp = 1.0 / n as f32;
                // Simple 1-pole approximation: amplitude scaled by 1/(1 + (f/cutoff)^2)
                let filt = 1.0 / (1.0 + (f_n / cutoff).powi(2));
                s += partial_amp * filt * (TAU * f_n * t).sin();
            }
            out[i] = amp * env * s;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saw_voice_renders_audible_output() {
        let v = SawVoice {
            f0: 110.0, n_harmonics: 16, detune_cents: 0.0,
            attack_sec: 0.005, decay_sec: 0.4, hit_dur_sec: 0.5,
            vibrato_cents: 0.0, vibrato_hz: 5.0,
            lp_start_hz: 8000.0, lp_end_hz: 800.0,
        };
        let buf = v.render_hit(1.0, 22_050);
        assert!(buf.iter().any(|s| s.abs() > 0.1));
    }
}
