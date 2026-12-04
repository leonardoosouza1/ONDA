//! Chroma (12-pitch-class) features and Krumhansl-Schmuckler key estimation.
//!
//! A chromagram collapses a magnitude spectrum onto the 12 semitones of a
//! chromatic octave. Summed over time, it gives the pitch-class histogram
//! of a song. Correlating that histogram against Krumhansl's empirically-
//! derived major/minor key profiles picks the best-fitting key.
//!
//! References: Krumhansl & Schmuckler, 1990. Values here are the commonly
//! cited normalized profiles.

use crate::spectrum::{Spectrogram, StftParams};

pub const PITCH_CLASSES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Krumhansl-Schmuckler major key profile.
pub const MAJOR_PROFILE: [f32; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
/// Krumhansl-Schmuckler minor key profile.
pub const MINOR_PROFILE: [f32; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

/// Sum spectral magnitudes into 12 pitch classes across the whole track.
/// Input is an STFT magnitude spectrogram at `sample_rate`.
pub fn chromagram_sum(spec: &Spectrogram, sample_rate: u32, params: StftParams) -> [f32; 12] {
    let mut chroma = [0.0f32; 12];
    if spec.magnitudes.is_empty() {
        return chroma;
    }
    let bin_hz = sample_rate as f32 / params.win_size as f32;
    let n_bins = spec.magnitudes[0].len();
    // Precompute pitch-class per FFT bin (-1 = out of range / DC).
    let mut bin_pc: Vec<i32> = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        let f = k as f32 * bin_hz;
        if f < 55.0 || f > 4000.0 {
            bin_pc.push(-1);
            continue;
        }
        // MIDI note = 69 + 12*log2(f/440). Pitch class = MIDI mod 12.
        let midi = 69.0 + 12.0 * (f / 440.0).log2();
        let pc = ((midi.round() as i32) % 12 + 12) % 12;
        bin_pc.push(pc);
    }
    for frame in &spec.magnitudes {
        for (k, &m) in frame.iter().enumerate() {
            let pc = bin_pc[k];
            if pc >= 0 {
                chroma[pc as usize] += m;
            }
        }
    }
    // L1-normalize so tracks of different length compare fairly.
    let sum: f32 = chroma.iter().sum();
    if sum > 0.0 {
        for c in chroma.iter_mut() {
            *c /= sum;
        }
    }
    chroma
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeKind {
    Major,
    Minor,
}

#[derive(Debug, Clone, Copy)]
pub struct KeyEstimate {
    /// Pitch class 0..11 (C=0, C#=1, ... B=11).
    pub root: u8,
    pub mode: ModeKind,
    /// Correlation score of winning candidate (higher = more confident).
    pub score: f32,
    /// Margin over second-best candidate (confidence).
    pub margin: f32,
}

/// Estimate key by correlating the L1-normalized chromagram against all
/// 24 rotations of major/minor profiles. Pick argmax.
pub fn estimate_key(chroma: &[f32; 12]) -> KeyEstimate {
    let mean: f32 = chroma.iter().sum::<f32>() / 12.0;
    let centered: Vec<f32> = chroma.iter().map(|x| x - mean).collect();
    let correlate = |profile: &[f32; 12], shift: usize| -> f32 {
        let pm: f32 = profile.iter().sum::<f32>() / 12.0;
        let mut num = 0.0f32;
        let mut den_a = 0.0f32;
        let mut den_b = 0.0f32;
        for i in 0..12 {
            let pc = centered[i];
            let pp = profile[(i + 12 - shift) % 12] - pm;
            num += pc * pp;
            den_a += pc * pc;
            den_b += pp * pp;
        }
        let den = (den_a * den_b).sqrt();
        if den > 1e-9 { num / den } else { 0.0 }
    };
    let mut best = (-2.0f32, 0u8, ModeKind::Major);
    let mut second = -2.0f32;
    for r in 0..12u8 {
        let cm = correlate(&MAJOR_PROFILE, r as usize);
        if cm > best.0 {
            second = best.0;
            best = (cm, r, ModeKind::Major);
        } else if cm > second {
            second = cm;
        }
        let cmi = correlate(&MINOR_PROFILE, r as usize);
        if cmi > best.0 {
            second = best.0;
            best = (cmi, r, ModeKind::Minor);
        } else if cmi > second {
            second = cmi;
        }
    }
    KeyEstimate {
        root: best.1,
        mode: best.2,
        score: best.0,
        margin: best.0 - second,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_major_profile_identifies_as_c_major() {
        // Feed the C-major profile itself (normalized) as chroma → should
        // correlate best with shift 0 major.
        let sum: f32 = MAJOR_PROFILE.iter().sum();
        let mut chroma = [0.0f32; 12];
        for i in 0..12 {
            chroma[i] = MAJOR_PROFILE[i] / sum;
        }
        let est = estimate_key(&chroma);
        assert_eq!(est.root, 0);
        assert_eq!(est.mode, ModeKind::Major);
        assert!(est.score > 0.9);
    }

    #[test]
    fn a_minor_profile_identifies_as_a_minor() {
        let sum: f32 = MINOR_PROFILE.iter().sum();
        let mut chroma = [0.0f32; 12];
        // A minor = shift minor profile by 9 semitones from C.
        for i in 0..12 {
            chroma[(i + 9) % 12] = MINOR_PROFILE[i] / sum;
        }
        let est = estimate_key(&chroma);
        assert_eq!(est.root, 9);
        assert_eq!(est.mode, ModeKind::Minor);
    }
}
