//! Per-track feature extraction.

use std::path::Path;

use anyhow::{Context, Result};
use onda_audio::decode_file;
use onda_features::{
    chroma::{chromagram_sum, estimate_key, KeyEstimate},
    onsets::{onset_envelope, OnsetParams},
    spectrum::{stft_mono, StftParams},
    tempo::estimate_tempo,
};
use serde::{Deserialize, Serialize};

/// Per-track features learned from audio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackFeatures {
    pub path: String,
    pub duration_sec: f32,
    pub bpm: f32,
    pub tempo_confidence: f32,
    pub key_root: u8, // 0..11
    /// "major" | "minor"
    pub key_mode: String,
    pub key_score: f32,
    /// 16-step normalized onset pattern (beat-synced, averaged across bars).
    pub rhythm_vec: Vec<f32>,
    /// Mean spectral centroid (Hz).
    pub brightness: f32,
    /// Track-wide RMS.
    pub energy: f32,
    /// Ratio low-band RMS / high-band RMS — darkness proxy.
    pub darkness: f32,
    /// Onset density = onsets per second.
    pub onset_density: f32,
}

pub fn extract_track_features(path: &Path) -> Result<TrackFeatures> {
    let buf = decode_file(path)
        .with_context(|| format!("decoding {}", path.display()))?;
    let spec = stft_mono(&buf, StftParams::MIR_STANDARD)
        .map_err(|e| anyhow::anyhow!("stft: {e}"))?;
    let tempo = estimate_tempo(&spec);
    let env = onset_envelope(&spec, OnsetParams::default());

    // Chroma → key.
    let chroma = chromagram_sum(&spec, buf.sample_rate, StftParams::MIR_STANDARD);
    let key: KeyEstimate = estimate_key(&chroma);
    let key_mode = match key.mode {
        onda_features::chroma::ModeKind::Major => "major",
        onda_features::chroma::ModeKind::Minor => "minor",
    }
    .to_string();

    // Rhythm vector: 16 steps per bar, averaged. Fold the onset envelope
    // into 16th-note bins on the beat grid.
    let frame_dur = spec.frame_duration();
    let sixteenth_sec = 60.0 / (tempo.bpm * 4.0).max(1.0);
    let mut rhythm = vec![0.0f32; 16];
    let mut counts = vec![0u32; 16];
    for (i, &v) in env.iter().enumerate() {
        let t = i as f32 * frame_dur;
        // Bar position (0..1) modulo bar length. One bar = 16 sixteenths.
        let pos16 = (t / sixteenth_sec).rem_euclid(16.0);
        let bin = (pos16.floor() as usize).min(15);
        rhythm[bin] += v;
        counts[bin] += 1;
    }
    for i in 0..16 {
        if counts[i] > 0 {
            rhythm[i] /= counts[i] as f32;
        }
    }
    // L2-normalize so tracks of different energy compare fairly.
    let norm: f32 = rhythm.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for r in rhythm.iter_mut() {
            *r /= norm;
        }
    }

    // Brightness: mean spectral centroid.
    let bin_hz = buf.sample_rate as f32 / StftParams::MIR_STANDARD.win_size as f32;
    let mut cent_acc = 0.0f32;
    let mut cent_n = 0u32;
    let mut low_acc = 0.0f32;
    let mut high_acc = 0.0f32;
    let low_cutoff_bin = (200.0 / bin_hz) as usize;
    let high_cutoff_bin = (2000.0 / bin_hz) as usize;
    for frame in &spec.magnitudes {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (k, &m) in frame.iter().enumerate() {
            num += m * (k as f32 * bin_hz);
            den += m;
            if k < low_cutoff_bin {
                low_acc += m * m;
            } else if k >= high_cutoff_bin {
                high_acc += m * m;
            }
        }
        if den > 1e-6 {
            cent_acc += num / den;
            cent_n += 1;
        }
    }
    let brightness = if cent_n > 0 { cent_acc / cent_n as f32 } else { 0.0 };
    let darkness = if high_acc > 0.0 {
        (low_acc / high_acc).ln().max(-3.0).min(3.0)
    } else {
        0.0
    };

    // RMS energy.
    let energy = onda_dsp::envelope::rms(&buf.samples);

    // Onset density: count envelope peaks per second.
    let mut onsets = 0u32;
    for w in env.windows(3) {
        if w[1] > w[0] && w[1] > w[2] && w[1] > 0.1 {
            onsets += 1;
        }
    }
    let onset_density = onsets as f32 / buf.duration_secs().max(0.1) as f32;

    Ok(TrackFeatures {
        path: path.display().to_string(),
        duration_sec: buf.duration_secs() as f32,
        bpm: tempo.bpm,
        tempo_confidence: tempo.confidence,
        key_root: key.root,
        key_mode,
        key_score: key.score,
        rhythm_vec: rhythm,
        brightness,
        energy,
        darkness,
        onset_density,
    })
}
