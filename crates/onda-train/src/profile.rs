//! Aggregate per-track features → `Profile` (the "model"). Sample from it
//! to produce composition parameters.

use onda_compose::{CompositionParams, Key, Mode, Vibe};
use serde::{Deserialize, Serialize};

use crate::extract::TrackFeatures;
use crate::kmeans::cluster_rhythms;

/// Trained profile: distributions over BPM, key, vibe, and a small set of
/// learned rhythm archetypes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    /// Number of tracks this profile was fit on.
    pub n_tracks: usize,

    /// Tempo histogram: `tempo_bins[i]` = weight for BPM [60 + 2*i, 60 + 2*(i+1)).
    /// 70 bins covering 60..200 BPM.
    pub tempo_bins: Vec<f32>,

    /// 24-bin key histogram (pitch-class × major/minor).
    /// Index = root + 12 * (mode=minor ? 1 : 0).
    pub key_bins: Vec<f32>,

    /// Learned 16-step rhythm archetypes (L2-normalized) + mixing weights.
    pub rhythm_archetypes: Vec<Vec<f32>>,
    pub rhythm_weights: Vec<f32>,

    /// Aggregate stats — mean and std across dataset.
    pub brightness_mean: f32,
    pub brightness_std: f32,
    pub energy_mean: f32,
    pub energy_std: f32,
    pub darkness_mean: f32,
    pub darkness_std: f32,
    pub onset_density_mean: f32,
    pub onset_density_std: f32,
}

fn mean_std(xs: &[f32]) -> (f32, f32) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let m: f32 = xs.iter().sum::<f32>() / xs.len() as f32;
    let v: f32 =
        xs.iter().map(|x| (x - m).powi(2)).sum::<f32>() / xs.len() as f32;
    (m, v.sqrt())
}

pub fn fit_profile(tracks: &[TrackFeatures], n_archetypes: usize, seed: u64) -> Profile {
    let n_tracks = tracks.len();

    // Tempo histogram: 60..200 in 2-BPM bins → 70 bins.
    let n_bpm_bins = 70;
    let mut tempo_bins = vec![0.0f32; n_bpm_bins];
    for t in tracks {
        // Fold octave errors: collapse anything <80 by doubling,
        // anything >180 by halving. Typical MIR trick.
        let mut bpm = t.bpm;
        while bpm < 80.0 {
            bpm *= 2.0;
        }
        while bpm > 180.0 {
            bpm /= 2.0;
        }
        let idx = ((bpm - 60.0) / 2.0).floor() as isize;
        if (0..n_bpm_bins as isize).contains(&idx) {
            tempo_bins[idx as usize] += 1.0;
        }
    }
    let total: f32 = tempo_bins.iter().sum();
    if total > 0.0 {
        for b in tempo_bins.iter_mut() {
            *b /= total;
        }
    }

    // Key histogram: 24 bins.
    let mut key_bins = vec![0.0f32; 24];
    for t in tracks {
        let off = if t.key_mode == "minor" { 12 } else { 0 };
        let idx = (t.key_root as usize + off).min(23);
        key_bins[idx] += 1.0;
    }
    let total: f32 = key_bins.iter().sum();
    if total > 0.0 {
        for b in key_bins.iter_mut() {
            *b /= total;
        }
    }

    // Rhythm archetypes via k-means.
    let k = n_archetypes.max(2).min(tracks.len().max(1));
    let clus = cluster_rhythms(tracks, k, seed);

    // Stats.
    let brightness: Vec<f32> = tracks.iter().map(|t| t.brightness).collect();
    let energy: Vec<f32> = tracks.iter().map(|t| t.energy).collect();
    let darkness: Vec<f32> = tracks.iter().map(|t| t.darkness).collect();
    let density: Vec<f32> = tracks.iter().map(|t| t.onset_density).collect();
    let (brightness_mean, brightness_std) = mean_std(&brightness);
    let (energy_mean, energy_std) = mean_std(&energy);
    let (darkness_mean, darkness_std) = mean_std(&darkness);
    let (onset_density_mean, onset_density_std) = mean_std(&density);

    Profile {
        n_tracks,
        tempo_bins,
        key_bins,
        rhythm_archetypes: clus.centroids,
        rhythm_weights: clus.weights,
        brightness_mean,
        brightness_std,
        energy_mean,
        energy_std,
        darkness_mean,
        darkness_std,
        onset_density_mean,
        onset_density_std,
    }
}

/// Output of sampling a profile — ready to feed `onda_compose::compose`.
#[derive(Debug, Clone)]
pub struct SampledParams {
    pub params: CompositionParams,
    /// Which rhythm archetype index was chosen. Downstream composer can
    /// eventually use this to pick drum pattern variants.
    pub rhythm_archetype_idx: usize,
}

fn sample_hist(hist: &[f32], rng_state: &mut u64) -> usize {
    let total: f32 = hist.iter().sum();
    if total <= 0.0 {
        return 0;
    }
    let r = ((xorshift(rng_state) >> 40) as f32 / (1u64 << 24) as f32) * total;
    let mut acc = 0.0f32;
    for (i, &w) in hist.iter().enumerate() {
        acc += w;
        // Strict `>` so zero-weight bins never match when r lands on 0.
        if acc > r {
            return i;
        }
    }
    hist.len() - 1
}

/// splitmix64 — advances state by golden-ratio constant and diffuses
/// thoroughly in a single call. Handles small seeds (1, 42, ...) gracefully
/// where naive xorshift64 takes several iterations to mix.
fn xorshift(s: &mut u64) -> u64 {
    let mut x = s.wrapping_add(0x9E3779B97F4A7C15);
    *s = x;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^= x >> 31;
    x
}

fn rand01(s: &mut u64) -> f32 {
    (xorshift(s) >> 40) as f32 / (1u64 << 24) as f32
}

/// Sample a `CompositionParams` from the profile. Bars, vibe.brightness, etc.
/// are drawn from the learned distributions.
pub fn sample_from_profile(profile: &Profile, bars: u32, seed: u64) -> SampledParams {
    let mut s = seed;
    // Tempo: bin index → BPM midpoint + small jitter.
    let bpm_idx = sample_hist(&profile.tempo_bins, &mut s);
    let bpm_center = 60.0 + 2.0 * bpm_idx as f32 + 1.0;
    let bpm = (bpm_center + (rand01(&mut s) - 0.5) * 1.5).clamp(70.0, 180.0);

    // Key: bin → (root, mode).
    let key_idx = sample_hist(&profile.key_bins, &mut s);
    let root = (key_idx % 12) as i32;
    let is_minor = key_idx >= 12;
    let key = match root {
        0 => Key::C,
        1 => Key::Db,
        2 => Key::D,
        3 => Key::Eb,
        4 => Key::E,
        5 => Key::F,
        6 => Key::Gb,
        7 => Key::G,
        8 => Key::Ab,
        9 => Key::A,
        10 => Key::Bb,
        11 => Key::B,
        _ => Key::C,
    };
    let mode = if is_minor { Mode::Minor } else { Mode::Major };

    // Rhythm archetype: sample by cluster weight.
    let rhythm_idx = if profile.rhythm_weights.is_empty() {
        0
    } else {
        sample_hist(&profile.rhythm_weights, &mut s)
    };
    let rhythm_vec = profile
        .rhythm_archetypes
        .get(rhythm_idx)
        .cloned()
        .filter(|v| v.len() == 16);

    // Vibe: map dataset stats into [0..1] knob space.
    // Brightness: centroid ~500Hz is dark, ~3500Hz is bright. Normalize.
    let bright = ((profile.brightness_mean - 500.0) / 3000.0).clamp(0.0, 1.0);
    // Darkness: positive log-ratio = low-heavy = dark (1.0). Negative = bright (0).
    let dark = ((profile.darkness_mean + 1.0) / 3.0).clamp(0.0, 1.0);
    // Density: scale onset density (0..20/s) → 0..1.
    let density = (profile.onset_density_mean / 15.0).clamp(0.0, 1.0);
    // Bass pressure: energy-driven, with small boost from darkness.
    let bass = (0.8 + 0.5 * dark + (profile.energy_mean * 2.0)).clamp(0.6, 1.4);

    let params = CompositionParams {
        bpm,
        bars,
        key,
        mode,
        seed,
        vibe: Vibe {
            density,
            darkness: dark,
            bass_pressure: bass,
            brightness: bright,
        },
        rhythm_archetype: rhythm_vec,
    };
    SampledParams {
        params,
        rhythm_archetype_idx: rhythm_idx,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_track(bpm: f32, key_root: u8, mode: &str) -> TrackFeatures {
        TrackFeatures {
            path: "x".into(),
            duration_sec: 180.0,
            bpm,
            tempo_confidence: 0.9,
            key_root,
            key_mode: mode.into(),
            key_score: 0.8,
            rhythm_vec: vec![1.0; 16],
            brightness: 2000.0,
            energy: 0.1,
            darkness: 0.5,
            onset_density: 5.0,
        }
    }

    #[test]
    fn profile_tempo_bin_concentrates_on_mode() {
        let tracks: Vec<_> = (0..10).map(|_| dummy_track(128.0, 0, "minor")).collect();
        let profile = fit_profile(&tracks, 2, 1);
        // 128 BPM → bin (128-60)/2 = 34.
        assert!(profile.tempo_bins[34] > 0.5);
    }

    #[test]
    fn sampled_key_matches_dominant() {
        let tracks: Vec<_> = (0..20).map(|_| dummy_track(120.0, 9, "minor")).collect();
        let profile = fit_profile(&tracks, 2, 1);
        let sampled = sample_from_profile(&profile, 16, 42);
        assert_eq!(sampled.params.mode, Mode::Minor);
    }
}
