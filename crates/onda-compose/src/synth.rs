//! Procedural synthesis — every voice built from first principles.
//!
//! All renders return mono f32 buffers sampled at `SAMPLE_RATE` (44.1kHz).
//! The composer module mixes them into stereo.
//!
//! Voices:
//! - **kick**: sine pitched 120Hz → 40Hz over ~80ms, exponential amp decay,
//!   click transient from a high-pass noise burst.
//! - **sub**: pure sine at the fundamental, envelope matching the kick rhythm.
//! - **hihat**: white noise through a biquad high-pass at 6kHz, short decay.
//! - **lead**: band-limited sawtooth-ish (sum of sines) + filter + ADSR.
//! - **pad**: detuned triangle layers with slow attack, long release.

use onda_core::SAMPLE_RATE;
use onda_dsp::filters::Biquad;

const SR: f32 = SAMPLE_RATE as f32;
const TAU: f32 = std::f32::consts::TAU;

/// Render a kick drum into `out` starting at sample index `start`.
/// `velocity` in [0,1] scales amplitude.
pub fn render_kick(out: &mut [f32], start: usize, velocity: f32) {
    // Kick: 120Hz → 40Hz pitch sweep over 80ms + transient click + body decay.
    let pitch_start = 120.0f32;
    let pitch_end = 40.0f32;
    let pitch_tau = 0.025; // pitch-sweep time constant (seconds)
    let amp_tau = 0.25; // amplitude decay time constant
    let duration = (0.6 * SR) as usize; // 600ms render window
    let click_len = (0.003 * SR) as usize; // 3ms click

    let mut phase = 0.0f32;
    for i in 0..duration {
        let idx = start + i;
        if idx >= out.len() {
            break;
        }
        let t = i as f32 / SR;
        let pitch = pitch_end + (pitch_start - pitch_end) * (-t / pitch_tau).exp();
        phase += TAU * pitch / SR;
        if phase > TAU {
            phase -= TAU;
        }
        let body = phase.sin() * (-t / amp_tau).exp();
        // Click: sharp transient at start.
        let click = if i < click_len {
            let a = 1.0 - (i as f32 / click_len as f32);
            (i as f32 * 1.5).sin() * a * 0.5
        } else {
            0.0
        };
        let sample = (body + click) * velocity;
        out[idx] += sample;
    }
}

/// Render a sub-bass note (pure sine with AR envelope).
/// `freq` in Hz, `duration_sec` the note length.
pub fn render_sub(
    out: &mut [f32],
    start: usize,
    freq: f32,
    duration_sec: f32,
    velocity: f32,
) {
    let total = (duration_sec * SR) as usize;
    let attack = (0.005 * SR) as usize;
    let release_tau = 0.15;
    let mut phase = 0.0f32;
    for i in 0..total {
        let idx = start + i;
        if idx >= out.len() {
            break;
        }
        phase += TAU * freq / SR;
        if phase > TAU {
            phase -= TAU;
        }
        let env = if i < attack {
            i as f32 / attack as f32
        } else {
            1.0
        };
        // Gentle release at the tail.
        let time_from_start = i as f32 / SR;
        let tail = if time_from_start > duration_sec - 0.05 {
            let d = (duration_sec - time_from_start).max(0.0) / 0.05;
            d
        } else {
            1.0
        };
        let sample = phase.sin() * env * tail * velocity * 0.8;
        // Add octave harmonic for body.
        let harm = (phase * 2.0).sin() * env * tail * velocity * 0.15;
        out[idx] += sample + harm;
        // Release tail after duration — short fade to zero.
        if i > total {
            let tail = (-((i - total) as f32) / (release_tau * SR)).exp();
            out[idx] *= tail;
        }
    }
}

/// Render a hihat hit: high-passed noise burst with short exponential decay.
pub fn render_hihat(out: &mut [f32], start: usize, velocity: f32, open: bool) {
    let duration_sec = if open { 0.18 } else { 0.05 };
    let duration = (duration_sec * SR) as usize;
    let decay_tau = duration_sec * 0.35;
    let mut hp1 = Biquad::highpass(SR, 6000.0);
    let mut hp2 = Biquad::highpass(SR, 6000.0);
    let mut rng_state: u32 = 0xcafef00d ^ (start as u32).wrapping_mul(2654435761);
    for i in 0..duration {
        let idx = start + i;
        if idx >= out.len() {
            break;
        }
        // xorshift32 noise → ±1.
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        let noise = ((rng_state as i32) as f32) / (i32::MAX as f32);
        // Two passes of HP to steepen.
        let filtered = hp2.process(hp1.process(noise));
        let t = i as f32 / SR;
        let env = (-t / decay_tau).exp();
        out[idx] += filtered * env * velocity * 0.45;
    }
}

/// Render a lead tone: sawtooth-like (sum of first 6 sine harmonics), through
/// a lowpass with envelope modulation, ADSR amplitude.
pub fn render_lead(
    out: &mut [f32],
    start: usize,
    freq: f32,
    duration_sec: f32,
    velocity: f32,
) {
    let total = (duration_sec * SR) as usize;
    let attack = (0.01 * SR) as usize;
    let decay = (0.1 * SR) as usize;
    let release = (0.05 * SR) as usize;
    let sustain = 0.7f32;
    let release_start = total.saturating_sub(release);

    let mut lp = Biquad::lowpass(SR, 3500.0);
    let harmonics: [f32; 6] = [1.0, 0.5, 0.33, 0.25, 0.2, 0.166];

    let mut phase = 0.0f32;
    for i in 0..total {
        let idx = start + i;
        if idx >= out.len() {
            break;
        }
        phase += TAU * freq / SR;
        if phase > TAU {
            phase -= TAU;
        }
        // Band-limited saw via additive harmonics (first 6).
        let mut s = 0.0f32;
        for (h, &amp) in harmonics.iter().enumerate() {
            let k = (h + 1) as f32;
            s += (phase * k).sin() * amp;
        }
        s /= harmonics.iter().sum::<f32>();
        // ADSR envelope.
        let env = if i < attack {
            i as f32 / attack as f32
        } else if i < attack + decay {
            let d = (i - attack) as f32 / decay as f32;
            1.0 - (1.0 - sustain) * d
        } else if i < release_start {
            sustain
        } else {
            let d = (i - release_start) as f32 / release as f32;
            sustain * (1.0 - d)
        };
        let filtered = lp.process(s);
        out[idx] += filtered * env * velocity * 0.35;
    }
}

/// Render a pad: 3 detuned sine layers, slow attack, long release. Stereo-
/// widens via slightly different detuning per layer.
pub fn render_pad(out: &mut [f32], start: usize, freq: f32, duration_sec: f32, velocity: f32) {
    let total = (duration_sec * SR) as usize;
    let attack = (0.25 * SR) as usize;
    let release = (0.3 * SR) as usize;
    let release_start = total.saturating_sub(release);
    let detunes = [1.0f32, 1.003, 0.997]; // ±3 cents
    let mut phases = [0.0f32; 3];
    for i in 0..total {
        let idx = start + i;
        if idx >= out.len() {
            break;
        }
        let mut s = 0.0f32;
        for (k, &d) in detunes.iter().enumerate() {
            phases[k] += TAU * freq * d / SR;
            if phases[k] > TAU {
                phases[k] -= TAU;
            }
            // Triangle-ish = sine + 3rd harmonic.
            s += phases[k].sin() * 0.7 + (phases[k] * 3.0).sin() * 0.12;
        }
        s /= detunes.len() as f32;
        let env = if i < attack {
            let a = i as f32 / attack as f32;
            a * a // quadratic attack
        } else if i < release_start {
            1.0
        } else {
            let d = (i - release_start) as f32 / release as f32;
            (1.0 - d).powi(2)
        };
        out[idx] += s * env * velocity * 0.18;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kick_produces_low_frequency_energy() {
        let mut buf = vec![0.0f32; SR as usize];
        render_kick(&mut buf, 0, 1.0);
        // Most energy should be in the first 200ms.
        let early: f32 = buf[..(0.2 * SR) as usize].iter().map(|x| x * x).sum();
        let late: f32 = buf[(0.2 * SR) as usize..].iter().map(|x| x * x).sum();
        assert!(early > late, "kick should decay: early={early}, late={late}");
    }

    #[test]
    fn hihat_is_short_and_bright() {
        let mut buf = vec![0.0f32; SR as usize];
        render_hihat(&mut buf, 0, 1.0, false);
        // Should have energy but be brief.
        let total: f32 = buf.iter().map(|x| x * x).sum();
        assert!(total > 0.01, "hihat should produce energy");
        let tail: f32 = buf[(0.2 * SR) as usize..].iter().map(|x| x * x).sum();
        assert!(tail < 0.001, "hihat should decay quickly, tail={tail}");
    }

    #[test]
    fn sub_oscillates_at_target_freq() {
        let mut buf = vec![0.0f32; SR as usize];
        render_sub(&mut buf, 0, 55.0, 0.5, 1.0);
        // Count zero-crossings in the steady-state region.
        let region = &buf[(0.05 * SR) as usize..(0.45 * SR) as usize];
        let zc = region.windows(2).filter(|w| w[0] * w[1] < 0.0).count();
        // ~55Hz × 0.4s × 2 zero-crossings per cycle ≈ 44 crossings.
        assert!(
            (zc as i32 - 44).abs() < 10,
            "expected ~44 zero crossings, got {zc}"
        );
    }
}
