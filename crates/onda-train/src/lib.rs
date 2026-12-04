//! Lightweight "training" for ONDA — learns *distributions* from an audio
//! dataset and produces a `Profile` that drives `onda compose`.
//!
//! This is not neural. With ~50-100 tracks (a few hours of audio), the only
//! honest model we can fit is a set of histograms + a tiny k-means clustering
//! of onset patterns. That's genuinely useful though: it learns the tempo
//! range, key distribution, rhythmic density, and brightness of whatever
//! you fed it, then samples new compositions biased toward that style.
//!
//! Pipeline:
//! 1. For each track: decode → STFT → (tempo, key, rhythm vec, brightness,
//!    energy, low/high band ratio).
//! 2. Aggregate:
//!    - tempo: histogram (60..200 BPM, 2-BPM bins)
//!    - key: 24-bin histogram (12 roots × major/minor)
//!    - rhythm: k-means on 16-step beat-synced onset vectors → clusters
//!    - brightness/energy/darkness: mean & std
//! 3. Save as JSON `Profile`.
//! 4. At compose time: sample from the profile to pick bpm/key/mode/vibe.

pub mod extract;
pub mod kmeans;
pub mod profile;

pub use extract::{extract_track_features, TrackFeatures};
pub use kmeans::{kmeans_cluster, KMeansResult};
pub use profile::{sample_from_profile, Profile, SampledParams};

use std::path::PathBuf;

/// List audio files (mp3/wav/flac/ogg/m4a) in `dir`, sorted.
pub fn list_audio_files(dir: &std::path::Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut v = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading dir {}", dir.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        match p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()) {
            Some(ref e) if matches!(e.as_str(), "mp3" | "wav" | "flac" | "ogg" | "m4a") => {
                v.push(p);
            }
            _ => {}
        }
    }
    v.sort();
    Ok(v)
}

use anyhow::Context;
