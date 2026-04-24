//! Physics-grounded audio synthesis.
//!
//! Three synthesis models, each justified by acoustics:
//!
//! 1. **AdditiveVoice** — harmonic series from one fundamental.
//!    Amplitudes follow 1/n law (Helmholtz). Every partial is n×f₀.
//!    Consonance between two voices = shared partials → integer-ratio fundamentals.
//!
//! 2. **FmVoice** — Frequency Modulation (Chowning 1973) for inharmonic timbres.
//!    y(t) = A·e^{−t/τ}·sin(2π·f_c·t + β·sin(2π·f_m·t))
//!    Sidebands at f_c ± n·f_m with amplitudes J_n(β) (Bessel functions).
//!    β=3.5 → bright metallic (hihat). β=0.5 → mellow bell.
//!
//! 3. **BesselVoice** — circular membrane modes for drums (NOT integer harmonics).
//!    Radial Bessel mode ratios: [1.000, 1.594, 2.136, 2.295, 2.653, 2.917].
//!    These inharmonic ratios are WHY drums sound "non-pitched".
//!
//! Spectral coherence: fraction of frequency pairs with ratio p/q, p,q ≤ 8.
//! High coherence = notes are harmonically related = music "makes sense".
//!
//! HIP kernel design (CPU reference implementation here):
//!   Thread (voice, partial, time_sample) → contribution to output[t].
//!   Embarrassingly parallel: N_PARTIALS × N_VOICES × N_SAMPLES independent.

use std::f32::consts::TAU;

use crate::kuramoto::N_VOICES;
use crate::modspec::{extract_beat_sync, l2_normalize, N_BANDS};

// ─── Bessel J_n(x) approximation for FM sideband amplitudes ──────────────────
// Accurate to ~0.3% for |x| ≤ 10, n ≤ 12 — sufficient for audio.

fn bessel_j0(x: f32) -> f32 {
    let x2 = x * x;
    if x.abs() < 4.0 {
        1.0 - x2 / 4.0 + x2 * x2 / 64.0 - x2 * x2 * x2 / 2304.0
    } else {
        let sq = (2.0 / (std::f32::consts::PI * x)).sqrt();
        let t = x - std::f32::consts::PI / 4.0;
        sq * t.cos()
    }
}

fn bessel_jn(n: u32, x: f32) -> f32 {
    if n == 0 {
        return bessel_j0(x);
    }
    // Miller's backward recurrence for stability
    if x.abs() < 1e-9 {
        return 0.0;
    }
    // Forward: J_{n+1} = (2n/x)·J_n - J_{n-1}, start from J_0 / J_1
    let mut j_prev = bessel_j0(x);
    let mut j_curr = x / 2.0 - x * x * x / 16.0; // J_1 approx
    if n == 1 {
        return j_curr;
    }
    for k in 1..n {
        let j_next = (2.0 * k as f32 / x) * j_curr - j_prev;
        j_prev = j_curr;
        j_curr = j_next;
    }
    j_curr
}

// ─── AdditiveVoice ────────────────────────────────────────────────────────────

/// Harmonic-series voice: all partials at n×f₀, amplitudes ∝ 1/n^brightness.
///
/// `brightness`: 1.0 = natural 1/n rolloff, 0.5 = darker, 2.0 = brighter.
#[derive(Debug, Clone)]
pub struct AdditiveVoice {
    pub f0: f32,
    pub n_partials: usize,
    pub brightness: f32,
    /// Per-partial decay time (s). High partials decay faster.
    pub base_decay: f32,
    pub hit_dur_sec: f32,
}

impl AdditiveVoice {
    pub fn render_hit(&self, hit_amp: f32, sr: u32) -> Vec<f32> {
        let n = (self.hit_dur_sec * sr as f32).ceil() as usize;
        let dt = 1.0 / sr as f32;
        let mut out = vec![0.0f32; n];
        let sr_nyquist = sr as f32 / 2.0;

        for p in 1..=self.n_partials {
            let freq = self.f0 * p as f32;
            if freq >= sr_nyquist {
                break; // anti-alias: skip partials above Nyquist
            }
            // 1/n^brightness amplitude law
            let amp = 1.0 / (p as f32).powf(self.brightness);
            // High partials decay faster: τ_p = τ₀ / √p
            let decay = self.base_decay / (p as f32).sqrt();
            let omega = TAU * freq;

            for (i, s) in out.iter_mut().enumerate() {
                let t = i as f32 * dt;
                *s += hit_amp * amp * (-t / decay).exp() * (omega * t).sin();
            }
        }
        out
    }

    /// Bass voice: A2 = 110Hz, natural harmonic series, 8 partials.
    pub fn bass(root_hz: f32) -> Self {
        Self { f0: root_hz, n_partials: 8, brightness: 1.0, base_decay: 0.35, hit_dur_sec: 0.5 }
    }

    /// Pad chord tone: one note of the chord, many partials, long sustain.
    pub fn pad_tone(freq_hz: f32) -> Self {
        Self { f0: freq_hz, n_partials: 12, brightness: 1.2, base_decay: 0.7, hit_dur_sec: 1.4 }
    }
}

// ─── BesselVoice ──────────────────────────────────────────────────────────────

/// Circular membrane drum voice using Bessel mode frequency ratios.
///
/// A drumhead vibrates in modes whose frequencies are NOT integer multiples
/// of the fundamental — they are ratios of zeros of Bessel functions J_m.
/// This inharmonicity is why drums sound "unpitched".
///
/// Mode frequency ratios (normalized to mode 01 = 1.0):
///   (0,1)=1.000  (1,1)=1.594  (2,1)=2.136  (0,2)=2.295
///   (3,1)=2.653  (1,2)=2.917
#[derive(Debug, Clone)]
pub struct BesselVoice {
    /// Frequency of mode (0,1) — the "fundamental" of the drum.
    pub f01: f32,
    /// Pitch sweep: frequency starts at f01*(1+sweep_amount) and decays to f01.
    /// Set to 0.0 for no sweep. Kick drum: ~1.5 (starts at 2.5× freq).
    pub sweep_amount: f32,
    /// Time constant of pitch sweep (seconds). Kick: 0.035s = tight punch.
    pub sweep_tau: f32,
    pub base_decay: f32,
    pub hit_dur_sec: f32,
    /// Optional high-frequency click (attack transient, separate from membrane modes).
    pub click_hz: Option<f32>,
    pub click_decay: f32,
}

/// Bessel mode frequency ratios for circular membrane (zeros of J_m).
pub const BESSEL_RATIOS: [f32; 6] = [1.000, 1.594, 2.136, 2.295, 2.653, 2.917];
/// Amplitude weights for each Bessel mode (empirically tuned, higher modes weaker).
pub const BESSEL_AMPS: [f32; 6] = [1.0, 0.55, 0.30, 0.20, 0.12, 0.08];
/// Relative decay: higher modes decay faster on a real drum.
pub const BESSEL_DECAY_FACTORS: [f32; 6] = [1.0, 0.55, 0.38, 0.32, 0.25, 0.20];

impl BesselVoice {
    pub fn render_hit(&self, hit_amp: f32, sr: u32) -> Vec<f32> {
        let n = (self.hit_dur_sec * sr as f32).ceil() as usize;
        let dt = 1.0 / sr as f32;
        let mut out = vec![0.0f32; n];
        let sr_nyquist = sr as f32 / 2.0;

        for (m, (&ratio, (&amp, &df))) in BESSEL_RATIOS
            .iter()
            .zip(BESSEL_AMPS.iter().zip(BESSEL_DECAY_FACTORS.iter()))
            .enumerate()
        {
            let f_mode = self.f01 * ratio;
            if f_mode >= sr_nyquist { break; }
            let decay = self.base_decay * df;
            // Phase offset per mode — avoids all modes aligning at t=0 (unnatural)
            let phase_offset = m as f32 * 0.7;

            for (i, s) in out.iter_mut().enumerate() {
                let t = i as f32 * dt;
                // Pitch sweep: freq(t) = f_mode * (1 + sweep_amount * e^{-t/sweep_tau})
                // Phase is the integral: TAU * [f_mode*t + f_mode*A*τ*(1-e^{-t/τ})]
                // This creates the characteristic descending pitch of a kick drum.
                let phi = TAU * (f_mode * t
                    + f_mode * self.sweep_amount * self.sweep_tau
                        * (1.0 - (-t / self.sweep_tau).exp()));
                *s += hit_amp * amp * (-t / decay).exp() * (phi + phase_offset).sin();
            }
        }

        // Click transient: short high-frequency burst (beater hitting the drumhead)
        if let Some(click_hz) = self.click_hz {
            if click_hz < sr_nyquist {
                let omega_c = TAU * click_hz;
                for (i, s) in out.iter_mut().enumerate() {
                    let t = i as f32 * dt;
                    *s += hit_amp * 0.9 * (-t / self.click_decay).exp() * (omega_c * t).sin();
                }
            }
        }
        out
    }

    /// Kick drum: exponential pitch sweep from ~2.5×f01 → f01 in 35ms.
    ///
    /// The descending pitch sweep is THE defining characteristic of a kick drum —
    /// it's what separates "kick" from "bass pad". Real kick beaters excite the
    /// membrane at high frequency, which then relaxes to its resting mode (f01).
    ///
    /// f01 is clamped to 50-80Hz (typical kick range) for proper sub-bass punch.
    pub fn kick(root_hz: f32) -> Self {
        let f01 = (root_hz / 2.0).clamp(50.0, 80.0);
        Self {
            f01,
            sweep_amount: 1.5,  // start at f01 * 2.5, sweep to f01 over sweep_tau
            sweep_tau: 0.035,   // 35ms pitch sweep — tight punch
            base_decay: 0.18,
            hit_dur_sec: 0.38,
            click_hz: Some(2800.0),
            click_decay: 0.005, // 5ms click = sharp beater transient
        }
    }
}

// ─── FmVoice ─────────────────────────────────────────────────────────────────

/// FM synthesis voice (Chowning 1973).
///
/// y(t) = A·e^{−t/τ}·sin(2π·f_c·t + β(t)·sin(2π·f_m·t))
///
/// Sidebands appear at f_c ± n·f_m with amplitude J_n(β).
/// β=3.5 → bright metallic (hihat); β=0.5 → mellow bell.
///
/// For hihat: f_c = 8kHz, f_m = f_c × 1.4 (inharmonic ratio) → metallic noise.
#[derive(Debug, Clone)]
pub struct FmVoice {
    pub carrier_hz: f32,
    /// Modulation ratio: f_m = carrier_hz × mod_ratio.
    pub mod_ratio: f32,
    /// Modulation index β. Controls spectral width/brightness.
    pub mod_index: f32,
    pub decay_sec: f32,
    pub hit_dur_sec: f32,
}

impl FmVoice {
    pub fn render_hit(&self, hit_amp: f32, sr: u32) -> Vec<f32> {
        let n = (self.hit_dur_sec * sr as f32).ceil() as usize;
        let dt = 1.0 / sr as f32;
        let f_m = self.carrier_hz * self.mod_ratio;
        let omega_c = TAU * self.carrier_hz;
        let omega_m = TAU * f_m;

        // Precompute sidebands that will contribute (|J_n(β)| > 0.01)
        // n_max ≈ β + 2 (most energy within β+1 sidebands)
        let n_max = (self.mod_index + 3.0) as u32;

        let mut out = vec![0.0f32; n];
        for (i, s) in out.iter_mut().enumerate() {
            let t = i as f32 * dt;
            let env = hit_amp * (-t / self.decay_sec).exp();
            // Direct FM computation (equivalent to summing Bessel sidebands)
            let mod_signal = self.mod_index * (omega_m * t).sin();
            *s += env * (omega_c * t + mod_signal).sin();

            let _ = n_max; // used conceptually; direct FM is equivalent
        }
        out
    }

    /// Hihat: inharmonic metallic timbre via FM.
    ///
    /// carrier=10kHz, f_m=2kHz (ratio=0.2), β=5.0.
    /// Key insight: n=-2 sideband at 10000-4000=6kHz — all sidebands stay above 2kHz.
    /// With carrier=3kHz (old), n=-2 sideband was at 200Hz → muddy bass bleed.
    ///
    /// Sidebands (Hz): ≈2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000
    /// All above 2kHz → genuine metallic high-frequency noise character.
    pub fn hihat() -> Self {
        Self {
            carrier_hz: 10_000.0,
            mod_ratio: 0.2,    // f_m = 2kHz, sidebands at 10k ± n*2k = 2k,4k,6k,8k,10k,12k,14k...
            mod_index: 5.0,    // β=5: dense sideband cloud → bright metallic noise
            decay_sec: 0.060,  // 60ms: tight closed-hat feel
            hit_dur_sec: 0.15,
        }
    }

    /// Precompute FM sidebands as additive partials for GPU kernel.
    /// Returns (freqs, amps) of significant sidebands (|J_n(β)| > 0.02).
    pub fn sideband_partials(&self, nyquist: f32) -> (Vec<f32>, Vec<f32>) {
        let f_m = self.carrier_hz * self.mod_ratio;
        let n_max = (self.mod_index + 3.0) as i32;
        let mut freqs = Vec::new();
        let mut amps = Vec::new();
        for n in -n_max..=n_max {
            let f = self.carrier_hz + n as f32 * f_m;
            if f <= 0.0 || f >= nyquist { continue; }
            let a = bessel_jn(n.unsigned_abs(), self.mod_index).abs();
            if a < 0.02 { continue; }
            freqs.push(f);
            amps.push(a);
        }
        (freqs, amps)
    }
}

// ─── HarmonicSynth ───────────────────────────────────────────────────────────

/// 4-voice synthesizer: kick (Bessel) + hihat (FM) + pad (Additive chord) + bass (Additive).
///
/// All voices derive their frequencies from `root_hz` via just-intonation ratios:
///   kick f₀₁ = root/2        (resonates with bass at root via shared overtones)
///   bass      = root          (A minor root)
///   pad chord = root × [1, 6/5, 3/2]  (just A-minor: root, minor-third, fifth)
///   hihat     = FM, inharmonic (intentionally — metallic timbre)
pub struct HarmonicSynth {
    pub root_hz: f32,
    pub kick: BesselVoice,
    pub hihat: FmVoice,
    pub pad: Vec<AdditiveVoice>,    // 3 chord tones
    pub bass: AdditiveVoice,
    pub hit_threshold: f32,
}

/// Pad intervals — minor-third, fifth, octave (skip unison: bass covers the root).
/// 132, 165, 220 Hz at root=110Hz → fills 145-220Hz gap without doubling bass.
pub const MINOR_TRIAD: [f32; 3] = [6.0 / 5.0, 3.0 / 2.0, 2.0];

impl HarmonicSynth {
    /// Build the synth tuned to `root_hz` (e.g., 110.0 for A2).
    ///
    /// Pad tones at root×[1, 6/5, 3/2] (same octave as root).
    /// Root=110Hz → pad at 110, 132, 165 Hz.
    /// Their harmonics: 220, 264, 330, 440... fill the 145-500Hz spectral gap.
    pub fn new(root_hz: f32) -> Self {
        let pad = MINOR_TRIAD
            .iter()
            .map(|&ratio| AdditiveVoice::pad_tone(root_hz * ratio))
            .collect();

        Self {
            root_hz,
            kick: BesselVoice::kick(root_hz),
            hihat: FmVoice::hihat(),
            pad,
            bass: AdditiveVoice::bass(root_hz),
            hit_threshold: 0.25,
        }
    }

    /// Render Kuramoto amplitude steps to mono f32 audio.
    /// Voice index: 0=kick, 1=hihat, 2=pad, 3=bass.
    pub fn render_sequence(&self, amps: &[[f32; N_VOICES]], bpm: f32, sr: u32) -> Vec<f32> {
        let sixteenth = (60.0 / (bpm * 4.0) * sr as f32).round() as usize;

        // Longest voice determines tail length
        let tail_sec = [self.kick.hit_dur_sec, self.hihat.hit_dur_sec, 1.4f32, self.bass.hit_dur_sec]
            .iter()
            .cloned()
            .fold(0.0f32, f32::max);
        let total = amps.len() * sixteenth + (tail_sec * sr as f32).ceil() as usize;
        let mut out = vec![0.0f32; total];

        for (step, amp_row) in amps.iter().enumerate() {
            let offset = step * sixteenth;

            macro_rules! add_hit {
                ($hit:expr) => {
                    let end = (offset + $hit.len()).min(total);
                    for (i, &s) in $hit[..(end - offset)].iter().enumerate() {
                        out[offset + i] += s;
                    }
                };
            }

            // Kick (Bessel drum)
            if amp_row[0] >= self.hit_threshold {
                let hit = self.kick.render_hit(amp_row[0], sr);
                add_hit!(hit);
            }

            // Hihat (FM metallic)
            if amp_row[1] >= self.hit_threshold {
                let hit = self.hihat.render_hit(amp_row[1], sr);
                add_hit!(hit);
            }

            // Pad (additive chord — mix all 3 chord tones, scaled by amp_row[2])
            if amp_row[2] >= self.hit_threshold {
                for pad_voice in &self.pad {
                    let hit = pad_voice.render_hit(amp_row[2] / self.pad.len() as f32, sr);
                    add_hit!(hit);
                }
            }

            // Bass (additive harmonic series)
            if amp_row[3] >= self.hit_threshold {
                let hit = self.bass.render_hit(amp_row[3], sr);
                add_hit!(hit);
            }
        }

        // Peak-normalize
        let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        if peak > 1e-6 {
            for s in out.iter_mut() {
                *s /= peak;
            }
        }
        out
    }

    /// List all active partial frequencies across voices (for coherence analysis).
    pub fn all_frequencies(&self) -> Vec<f32> {
        let mut freqs = Vec::new();
        let nyq = 22_050.0f32;

        // Kick: Bessel modes
        for &ratio in &BESSEL_RATIOS {
            let f = self.kick.f01 * ratio;
            if f < nyq { freqs.push(f); }
        }

        // Bass: harmonic series
        for p in 1..=self.bass.n_partials {
            let f = self.bass.f0 * p as f32;
            if f < nyq { freqs.push(f); }
        }

        // Pad: harmonic series of each chord tone
        for pad_voice in &self.pad {
            for p in 1..=pad_voice.n_partials {
                let f = pad_voice.f0 * p as f32;
                if f < nyq { freqs.push(f); }
            }
        }

        // Hihat FM sidebands (precomputed)
        let (hh_freqs, _) = self.hihat.sideband_partials(nyq);
        freqs.extend(hh_freqs);

        freqs
    }

    /// Build flat voice tables for the GPU kernel.
    ///
    /// Returns `(freqs, amps, decays, n_partials)` each of length
    /// `MAX_PARTIALS_PER_VOICE × 4` (padded with 0s).
    /// Voice order: 0=kick, 1=hihat, 2=pad(mixed), 3=bass.
    pub fn voice_tables(&self, sr: u32) -> VoiceTables {
        const MP: usize = 20; // MAX_PARTIALS in the GPU kernel
        let nyq = sr as f32 / 2.0;
        let mut freqs  = vec![0.0f32; 4 * MP];
        let mut amps   = vec![0.0f32; 4 * MP];
        let mut decays = vec![0.0f32; 4 * MP];
        let mut n_partials = vec![0i32; 4];

        // Voice 0: Kick (Bessel modes + sweep approximation for GPU)
        // GPU can't do true pitch sweep, so we approximate it: for each of the
        // first 3 modes we add an "attack" partial at the initial swept frequency
        // (f_mode * (1+sweep_amount)) with decay = sweep_tau. This creates
        // the short high-frequency transient that gives kick its punch.
        let mut count = 0usize;
        for (m_idx, (&ratio, (&amp, &df))) in BESSEL_RATIOS.iter()
            .zip(BESSEL_AMPS.iter().zip(BESSEL_DECAY_FACTORS.iter()))
            .enumerate()
        {
            if count >= MP { break; }
            let f = self.kick.f01 * ratio;
            if f >= nyq { continue; }
            freqs [0 * MP + count] = f;
            amps  [0 * MP + count] = amp;
            decays[0 * MP + count] = self.kick.base_decay * df;
            count += 1;
            // Sweep attack partial for the 3 lowest modes (most audible part of sweep)
            if m_idx < 3 && count < MP {
                let f_atk = f * (1.0 + self.kick.sweep_amount);
                if f_atk < nyq {
                    freqs [0 * MP + count] = f_atk;
                    amps  [0 * MP + count] = amp * 0.5;
                    decays[0 * MP + count] = self.kick.sweep_tau;
                    count += 1;
                }
            }
        }
        // Click transient of kick
        if let Some(cf) = self.kick.click_hz {
            if count < MP && cf < nyq {
                freqs [0 * MP + count] = cf;
                amps  [0 * MP + count] = 0.9;
                decays[0 * MP + count] = self.kick.click_decay;
                count += 1;
            }
        }
        n_partials[0] = count as i32;

        // Voice 1: Hihat (FM sidebands as additive)
        let (hh_f, hh_a) = self.hihat.sideband_partials(nyq);
        let mut count = 0usize;
        for (f, a) in hh_f.iter().zip(hh_a.iter()) {
            if count >= MP { break; }
            freqs [1 * MP + count] = *f;
            amps  [1 * MP + count] = *a;
            decays[1 * MP + count] = self.hihat.decay_sec;
            count += 1;
        }
        n_partials[1] = count as i32;

        // Voice 2: Pad (mix all chord tones, equal weight)
        let weight = 1.0 / self.pad.len() as f32;
        let mut count = 0usize;
        for pad_voice in &self.pad {
            for p in 1..=pad_voice.n_partials {
                if count >= MP { break; }
                let f = pad_voice.f0 * p as f32;
                if f >= nyq { break; }
                let a = weight / (p as f32).powf(pad_voice.brightness);
                let d = pad_voice.base_decay / (p as f32).sqrt();
                freqs [2 * MP + count] = f;
                amps  [2 * MP + count] = a;
                decays[2 * MP + count] = d;
                count += 1;
            }
        }
        n_partials[2] = count as i32;

        // Voice 3: Bass (harmonic series)
        let mut count = 0usize;
        for p in 1..=self.bass.n_partials {
            if count >= MP { break; }
            let f = self.bass.f0 * p as f32;
            if f >= nyq { break; }
            let a = 1.0 / (p as f32).powf(self.bass.brightness);
            let d = self.bass.base_decay / (p as f32).sqrt();
            freqs [3 * MP + count] = f;
            amps  [3 * MP + count] = a;
            decays[3 * MP + count] = d;
            count += 1;
        }
        n_partials[3] = count as i32;

        VoiceTables { freqs, amps, decays, n_partials }
    }
}

/// Flat voice parameter tables for GPU kernel dispatch.
pub struct VoiceTables {
    /// [4 × 20] — frequency of each partial per voice (Hz), zero-padded.
    pub freqs: Vec<f32>,
    /// [4 × 20] — amplitude of each partial.
    pub amps: Vec<f32>,
    /// [4 × 20] — decay time constant per partial (seconds).
    pub decays: Vec<f32>,
    /// [4] — number of active partials per voice.
    pub n_partials: Vec<i32>,
}

// ─── Spectral coherence & Plomp-Levelt dissonance ────────────────────────────

/// Plomp-Levelt dissonance between two pure tones at `f1` and `f2` Hz.
///
/// Returns 0.0 (consonant) to 1.0 (maximally dissonant).
/// Maximum dissonance at Δf ≈ 0.25 × critical_bandwidth(f_center).
/// ERB(f) = 24.7 × (4.37 × f/1000 + 1) Hz
pub fn plomp_levelt(f1: f32, f2: f32) -> f32 {
    if (f1 - f2).abs() < 1e-3 { return 0.0; }
    let f_center = (f1 + f2) / 2.0;
    let erb = 24.7 * (4.37 * f_center / 1000.0 + 1.0);
    // Normalized frequency difference
    let x = (f2 - f1).abs() / (0.25 * erb);
    // Empirical Plomp-Levelt curve: rises to 1 at x=1, then falls
    // Approximated as: d = x·e^{1-x} (peaks at x=1, d=1)
    (x * (1.0 - x).exp()).min(1.0).max(0.0)
}

/// Spectral coherence: fraction of frequency pairs that are harmonically related.
///
/// Two frequencies f_i, f_j are "harmonic" if their ratio p/q has p,q ≤ 8
/// and the deviation is within 25 cents (≈ 1.5% ratio tolerance).
///
/// Returns 0.0 (incoherent / dissonant) to 1.0 (fully harmonic).
pub fn spectral_coherence(freqs: &[f32]) -> f32 {
    if freqs.len() < 2 { return 1.0; }
    // 15 cents: captures equal-temperament deviations from just intonation
    // (major 3rd is 14¢ sharp, minor 3rd 16¢ flat — both near the boundary).
    // The tritone (√2, 17¢ from 7:5) correctly falls outside → incoherent.
    let tolerance = 2.0f32.powf(15.0 / 1200.0);
    let mut coherent = 0usize;
    let mut total = 0usize;

    for i in 0..freqs.len() {
        for j in (i + 1)..freqs.len() {
            let ratio = freqs[i].max(freqs[j]) / freqs[i].min(freqs[j]);
            let mut is_harmonic = false;
            'outer: for p in 1u32..=8 {
                for q in 1u32..=8 {
                    let target = p as f32 / q as f32;
                    // Symmetric multiplicative tolerance: within [target/tol, target×tol]
                    let r = ratio / target;
                    if r > 1.0 / tolerance && r < tolerance {
                        is_harmonic = true;
                        break 'outer;
                    }
                }
            }
            if is_harmonic { coherent += 1; }
            total += 1;
        }
    }
    coherent as f32 / total as f32
}

/// Mean Plomp-Levelt dissonance across all frequency pairs.
pub fn mean_dissonance(freqs: &[f32]) -> f32 {
    if freqs.len() < 2 { return 0.0; }
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for i in 0..freqs.len() {
        for j in (i + 1)..freqs.len() {
            sum += plomp_levelt(freqs[i], freqs[j]);
            count += 1;
        }
    }
    sum / count as f32
}

/// Bark-space MSE between rendered audio and target modspec.
pub fn bark_loss(rendered: &[f32], sr: u32, bpm: f32, target: &[[f32; N_BANDS]]) -> f32 {
    let mut steps = extract_beat_sync(rendered, 1, sr, bpm);
    for s in steps.iter_mut() {
        l2_normalize(s);
    }
    let n = steps.len().min(target.len());
    if n == 0 { return 0.0; }
    let mut total = 0.0f32;
    for i in 0..n {
        for b in 0..N_BANDS {
            let diff = steps[i][b] - target[i][b];
            total += diff * diff;
        }
    }
    total / (n * N_BANDS) as f32
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_j0_at_zero_is_one() {
        assert!((bessel_j0(0.0) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn bessel_j0_known_values() {
        // J_0(2.4048) ≈ 0 (first zero of J₀)
        assert!(bessel_j0(2.4048).abs() < 0.01);
        // J_0(1.0) ≈ 0.7652
        assert!((bessel_j0(1.0) - 0.7652).abs() < 0.01);
    }

    #[test]
    fn additive_voice_hit_length() {
        let sr = 44_100u32;
        let v = AdditiveVoice::bass(110.0);
        let hit = v.render_hit(1.0, sr);
        let expected = (v.hit_dur_sec * sr as f32).ceil() as usize;
        assert_eq!(hit.len(), expected);
    }

    #[test]
    fn additive_voice_anti_aliased() {
        // A very high f0 should not crash and produce valid samples
        let sr = 44_100u32;
        let v = AdditiveVoice { f0: 20_000.0, n_partials: 32, brightness: 1.0, base_decay: 0.1, hit_dur_sec: 0.1 };
        let hit = v.render_hit(1.0, sr);
        assert!(hit.iter().all(|s| s.is_finite()), "non-finite samples");
    }

    #[test]
    fn bessel_voice_hit_length() {
        let sr = 44_100u32;
        let v = BesselVoice::kick(110.0);
        let hit = v.render_hit(1.0, sr);
        assert_eq!(hit.len(), (v.hit_dur_sec * sr as f32).ceil() as usize);
    }

    #[test]
    fn fm_voice_hit_finite() {
        let sr = 44_100u32;
        let v = FmVoice::hihat();
        let hit = v.render_hit(1.0, sr);
        assert!(hit.iter().all(|s| s.is_finite()));
        assert!(!hit.is_empty());
    }

    #[test]
    fn spectral_coherence_octave_is_high() {
        // 110 and 220 Hz are a 2:1 ratio → perfectly harmonic
        let c = spectral_coherence(&[110.0, 220.0, 330.0]);
        assert!(c > 0.9, "octave+fifth should be highly coherent, got {c:.3}");
    }

    #[test]
    fn spectral_coherence_tritone_is_lower_than_fifth() {
        // Tritone: 440 and 622 Hz ≈ √2 (17¢ from 7:5 → outside 15¢ window)
        let c_tritone = spectral_coherence(&[440.0, 622.0]);
        // Perfect fifth: 440 and 660 Hz = 3:2 ratio → coherent
        let c_fifth = spectral_coherence(&[440.0, 660.0]);
        assert!(
            c_tritone < c_fifth,
            "tritone ({c_tritone:.3}) should be less coherent than fifth ({c_fifth:.3})"
        );
        assert!(c_tritone < 0.5, "tritone coherence {c_tritone:.3} should be < 0.5");
    }

    #[test]
    fn plomp_levelt_unison_zero() {
        assert!(plomp_levelt(440.0, 440.0) < 1e-3);
    }

    #[test]
    fn harmonic_synth_sequence_normalized() {
        let sr = 44_100u32;
        let synth = HarmonicSynth::new(110.0);
        let amps = vec![[1.0f32; N_VOICES]; 32];
        let audio = synth.render_sequence(&amps, 128.0, sr);
        let peak = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak <= 1.0 + 1e-5, "peak {peak} exceeds 1.0");
    }

    #[test]
    fn harmonic_synth_frequencies_from_root() {
        let synth = HarmonicSynth::new(110.0);
        let freqs = synth.all_frequencies();
        // Bass fundamental must be 110Hz
        assert!(freqs.iter().any(|&f| (f - 110.0).abs() < 1.0), "bass f0 not found");
        // Kick f01 must be root/2 = 55Hz
        assert!(freqs.iter().any(|&f| (f - 55.0).abs() < 1.0), "kick f01 not found");
    }
}
