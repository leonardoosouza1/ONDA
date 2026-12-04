//! `onda-train` binary: extract features from a dataset directory, fit a
//! Profile, save as JSON. Optionally re-render a demo using the profile.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use tracing::{info, warn};

use onda_train::{extract_track_features, profile::fit_profile, sample_from_profile};

#[derive(Parser, Debug)]
#[command(name = "onda-train", about = "ONDA style-profile trainer")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Extract features from every audio file in `--dataset` and fit a
    /// JSON profile.
    Fit {
        /// Directory of audio files.
        #[arg(long)]
        dataset: PathBuf,
        /// Output JSON file for the fitted profile.
        #[arg(long)]
        out: PathBuf,
        /// Number of rhythm archetypes to cluster.
        #[arg(long, default_value_t = 4)]
        k: usize,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Save per-track feature dump (for inspection).
        #[arg(long)]
        dump_features: Option<PathBuf>,
    },
    /// Inspect a fitted profile: print its learned distributions.
    Inspect {
        #[arg(long)]
        profile: PathBuf,
    },
    /// Sample params from a profile and render audio via onda-compose.
    Gen {
        #[arg(long)]
        profile: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 32)]
        bars: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Fit {
            dataset,
            out,
            k,
            seed,
            dump_features,
        } => run_fit(dataset, out, k, seed, dump_features),
        Cmd::Inspect { profile } => run_inspect(profile),
        Cmd::Gen {
            profile,
            out,
            bars,
            seed,
        } => run_gen(profile, out, bars, seed),
    }
}

fn list_audio(dir: &PathBuf) -> Result<Vec<PathBuf>> {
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

fn run_fit(
    dataset: PathBuf,
    out: PathBuf,
    k: usize,
    seed: u64,
    dump_features: Option<PathBuf>,
) -> Result<()> {
    let files = list_audio(&dataset)?;
    if files.is_empty() {
        anyhow::bail!("no audio in {}", dataset.display());
    }
    info!(n = files.len(), "extracting features");

    let features: Vec<_> = files
        .par_iter()
        .filter_map(|p| match extract_track_features(p) {
            Ok(f) => {
                info!(bpm = f.bpm, key = f.key_root, mode = %f.key_mode, "✓ {}", p.display());
                Some(f)
            }
            Err(e) => {
                warn!("✗ {}: {}", p.display(), e);
                None
            }
        })
        .collect();

    if features.is_empty() {
        anyhow::bail!("no tracks decoded successfully");
    }

    if let Some(path) = dump_features {
        let json = serde_json::to_string_pretty(&features)?;
        std::fs::write(&path, json)?;
        info!("dumped features to {}", path.display());
    }

    let profile = fit_profile(&features, k, seed);
    let json = serde_json::to_string_pretty(&profile)?;
    std::fs::write(&out, json)?;

    println!("=== profile fit on {} tracks ===", profile.n_tracks);
    println!("  top tempos (BPM → weight):");
    let mut tb: Vec<(usize, f32)> = profile
        .tempo_bins
        .iter()
        .enumerate()
        .map(|(i, &w)| (i, w))
        .collect();
    tb.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (i, w) in tb.iter().take(5).filter(|(_, w)| *w > 0.0) {
        println!("    {:>3} BPM  {:>5.1}%", 60 + 2 * i + 1, w * 100.0);
    }
    println!("  top keys:");
    let pc = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    let mut kb: Vec<(usize, f32)> = profile
        .key_bins
        .iter()
        .enumerate()
        .map(|(i, &w)| (i, w))
        .collect();
    kb.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (i, w) in kb.iter().take(5).filter(|(_, w)| *w > 0.0) {
        let mode = if *i >= 12 { "minor" } else { "major" };
        println!("    {:>3} {:<5}  {:>5.1}%", pc[i % 12], mode, w * 100.0);
    }
    println!(
        "  brightness: {:>5.0}Hz ± {:.0}",
        profile.brightness_mean, profile.brightness_std
    );
    println!(
        "  energy:     {:>5.3} ± {:.3}",
        profile.energy_mean, profile.energy_std
    );
    println!(
        "  darkness:   {:>5.2} ± {:.2}  (log low/high ratio)",
        profile.darkness_mean, profile.darkness_std
    );
    println!(
        "  onset rate: {:>5.2}/s ± {:.2}",
        profile.onset_density_mean, profile.onset_density_std
    );
    println!("  rhythm archetypes:   {}", profile.rhythm_archetypes.len());
    for (i, (c, w)) in profile
        .rhythm_archetypes
        .iter()
        .zip(profile.rhythm_weights.iter())
        .enumerate()
    {
        // Summary: peak step, energy concentration.
        let peak = c
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        println!(
            "    #{}  weight {:>4.1}%  peak-step {}",
            i,
            w * 100.0,
            peak
        );
    }
    println!("→ saved profile to {}", out.display());
    Ok(())
}

fn run_inspect(path: PathBuf) -> Result<()> {
    let s = std::fs::read_to_string(&path)?;
    let p: onda_train::Profile = serde_json::from_str(&s)?;
    println!("profile: {} tracks", p.n_tracks);
    println!("  key bins:     {:?}", p.key_bins);
    println!("  rhythm k:     {}", p.rhythm_archetypes.len());
    println!("  brightness:   {:.0} ± {:.0}", p.brightness_mean, p.brightness_std);
    Ok(())
}

fn run_gen(profile: PathBuf, out: PathBuf, bars: u32, seed: u64) -> Result<()> {
    use onda_audio::write_wav;
    use onda_compose::compose;
    let s = std::fs::read_to_string(&profile)?;
    let p: onda_train::Profile = serde_json::from_str(&s)?;
    let sampled = sample_from_profile(&p, bars, seed);
    info!(
        bpm = sampled.params.bpm,
        key = ?sampled.params.key,
        mode = ?sampled.params.mode,
        rhythm_idx = sampled.rhythm_archetype_idx,
        "sampled params"
    );
    println!("=== sampled from profile ===");
    println!("  bpm:        {:.1}", sampled.params.bpm);
    println!(
        "  key/mode:   {:?} {:?}",
        sampled.params.key, sampled.params.mode
    );
    println!(
        "  vibe:       density={:.2} darkness={:.2} bass={:.2} bright={:.2}",
        sampled.params.vibe.density,
        sampled.params.vibe.darkness,
        sampled.params.vibe.bass_pressure,
        sampled.params.vibe.brightness
    );
    let buf = compose(&sampled.params);
    write_wav(&out, &buf)?;
    println!(
        "→ {} ({:.1}s @ {} BPM, archetype #{})",
        out.display(),
        buf.duration_secs(),
        sampled.params.bpm,
        sampled.rhythm_archetype_idx
    );
    Ok(())
}
