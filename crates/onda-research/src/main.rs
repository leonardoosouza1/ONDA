//! `onda-research` CLI — Day-0 validation experiments for the new architecture.
//!
//! Subcommands:
//!   modspec  — Extract gammatone features from dataset, compare with STFT.
//!   esn      — Train ESN on modspec features, report train/test loss vs LSTM.
//!   kuramoto — Simulate 4-voice groove at varying K, print phase-coherence.
//!   synth    — Kuramoto → modal synthesis → WAV; reports Bark-space loss.

use std::path::PathBuf;

use anyhow::Result;
use hound;
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use tracing::{info, warn};

use onda_research::{
    arrange::{render_arrangement, MixLevels},
    drum_kit::DrumKit,
    esn::{Esn, N_RESERVOIR},
    grammar::blend_with_grammar,
    harmonic::{bark_loss, mean_dissonance, spectral_coherence, HarmonicSynth},
    hip_synth::{bench_render, render_sequence_gpu},
    instrument::{build_templates, detect_events, InstrumentClass},
    kuramoto::{KuramotoOscillators, DEFAULT_OMEGA, N_VOICES},
    modspec::{self, extract_beat_sync, l2_normalize, N_BANDS},
    swarm::{learn_cross_influence, CrossInfluence, InstrumentSwarm},
};

#[derive(Parser, Debug)]
#[command(name = "onda-research", about = "Day-0 validation experiments")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Extract gammatone modspec features from a dataset dir.
    Modspec {
        #[arg(long)]
        dataset: PathBuf,
        /// Dump per-track feature JSON.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Train ESN on dataset modspec, evaluate next-step prediction loss.
    Esn {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 0.8)]
        train_split: f32,
        #[arg(long, default_value_t = 1e-4)]
        lambda: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.5)]
        leaking: f32,
    },
    /// Simulate Kuramoto polyrhythm, sweep K, print order-parameter metric.
    Kuramoto {
        #[arg(long, default_value_t = 128.0)]
        bpm: f32,
        #[arg(long, default_value_t = 4)]
        bars: usize,
        /// Coupling values to test (comma-separated), e.g. "0.2,0.5,0.8,1.2"
        #[arg(long, default_value = "0.2,0.5,0.8,1.2")]
        k_values: String,
    },
    /// Dissect a track into per-instrument events (kick/hihat/bass/pad/snare/lead).
    /// Shows: timeline of detected onsets per class + per-instrument bar templates.
    Dissect {
        /// Input audio file (or directory).
        #[arg(long)]
        input: PathBuf,
        /// Onset-detection threshold (0..1). Lower = more sensitive.
        #[arg(long, default_value_t = 0.30)]
        threshold: f32,
        /// Show first N steps as a piano-roll style timeline.
        #[arg(long, default_value_t = 64)]
        timeline_steps: usize,
    },
    /// Train instrument swarm from dataset → compose new track → WAV.
    /// Pipeline: dissect all tracks → aggregate templates + cross-influence
    /// → swarm runs N bars → harmonic synth → WAV.
    Compose {
        /// Dataset directory (or single file) to learn from.
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 128.0)]
        bpm: f32,
        #[arg(long, default_value_t = 8)]
        bars: usize,
        #[arg(long, default_value_t = 110.0)]
        root_hz: f32,
        #[arg(long, default_value_t = 0.30)]
        threshold: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Grammar blend: 1.0=pure canonical patterns, 0.0=pure learned.
        /// 0.7 = 70% canonical (4-on-the-floor, backbeat, etc.) + 30% learned.
        #[arg(long, default_value_t = 0.7)]
        grammar_alpha: f32,
        #[arg(long, default_value = "onda_compose.wav")]
        out: PathBuf,
    },
    /// Kuramoto → harmonic synthesis → WAV. Shows spectral coherence + Bark loss.
    Synth {
        #[arg(long, default_value_t = 128.0)]
        bpm: f32,
        #[arg(long, default_value_t = 4)]
        bars: usize,
        /// Kuramoto coupling strength.
        #[arg(long, default_value_t = 0.8)]
        k: f32,
        /// Root frequency in Hz (sets all voice tunings). Default: A2 = 110 Hz.
        #[arg(long, default_value_t = 110.0)]
        root_hz: f32,
        /// Output WAV file.
        #[arg(long, default_value = "onda_synth.wav")]
        out: PathBuf,
        /// Optional reference audio file — computes Bark-space MSE loss.
        #[arg(long)]
        reference: Option<PathBuf>,
    },
    /// Render a symphony: full Maestro+Bus+Layers pipeline.
    ComposeSymphony {
        #[arg(long, default_value = "edm-default")]
        form: String,
        #[arg(long, default_value = "pop")]
        progression: String,
        #[arg(long, default_value_t = 128.0)]
        bpm: f32,
        #[arg(long)]
        out: std::path::PathBuf,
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
        Cmd::Modspec { dataset, out } => run_modspec(dataset, out),
        Cmd::Esn { dataset, train_split, lambda, seed, leaking } => {
            run_esn(dataset, train_split, lambda as f32, seed, leaking)
        }
        Cmd::Kuramoto { bpm, bars, k_values } => run_kuramoto(bpm, bars, k_values),
        Cmd::Dissect { input, threshold, timeline_steps } => run_dissect(input, threshold, timeline_steps),
        Cmd::Compose { dataset, bpm, bars, root_hz, threshold, seed, grammar_alpha, out } => run_compose(dataset, bpm, bars, root_hz, threshold, seed, grammar_alpha, out),
        Cmd::Synth { bpm, bars, k, root_hz, out, reference } => run_synth(bpm, bars, k, root_hz, out, reference),
        Cmd::ComposeSymphony { form, progression, bpm, out } => {
            let mut score = match form.as_str() {
                "edm-default" => onda_research::score::Score::default_edm(),
                other => anyhow::bail!("unknown form: {}", other),
            };
            score.bpm = bpm;
            let prog = onda_research::sets::harmony::Progression::by_name(&progression);
            let cfg = onda_research::symphony::SymphonyConfig { sr: 44_100, progression: prog };
            let audio = onda_research::symphony::render_symphony(score, cfg);
            // Write WAV
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 44_100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            std::fs::create_dir_all(out.parent().unwrap_or(std::path::Path::new(".")))?;
            let mut writer = hound::WavWriter::create(&out, spec)?;
            for &s in &audio {
                let v = (s * i16::MAX as f32).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                writer.write_sample(v)?;
            }
            writer.finalize()?;
            tracing::info!(out = %out.display(), samples = audio.len(), "wrote symphony");
            Ok(())
        }
    }
}

// ─── modspec subcommand ───────────────────────────────────────────────────────

fn run_modspec(dataset: PathBuf, out: Option<PathBuf>) -> Result<()> {
    let files = onda_train::list_audio_files(&dataset)?;
    if files.is_empty() {
        anyhow::bail!("no audio files in {}", dataset.display());
    }
    info!(n = files.len(), "extracting gammatone modspec features");

    // Extract features in parallel (one per track)
    let results: Vec<_> = files
        .par_iter()
        .filter_map(|p| {
            let feats = onda_train::extract_track_features(p).ok()?;
            let buf = onda_audio::decode_file(p).ok()?;
            let bpm = feats.bpm;
            let mut steps = extract_beat_sync(&buf.samples, buf.channels, buf.sample_rate, bpm);
            for s in steps.iter_mut() {
                l2_normalize(s);
            }
            let centers = modspec::erb_centers();
            let peak_band = steps
                .iter()
                .fold([0.0f32; N_BANDS], |mut acc, s| {
                    for (i, &v) in s.iter().enumerate() {
                        acc[i] += v;
                    }
                    acc
                })
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);

            info!(
                bpm,
                n_steps = steps.len(),
                peak_band,
                peak_hz = centers[peak_band] as u32,
                "✓ {}",
                p.display()
            );
            Some((p.display().to_string(), bpm, steps.len()))
        })
        .collect();

    println!("\n=== ModSpec Summary ===");
    println!("  tracks processed:  {}", results.len());
    let total_steps: usize = results.iter().map(|(_, _, s)| s).sum();
    println!("  total 16th steps:  {} ({:.1}k)", total_steps, total_steps as f32 / 1000.0);
    println!(
        "  avg steps/track:   {:.0}",
        total_steps as f32 / results.len() as f32
    );

    // ERB centers for reference
    let centers = modspec::erb_centers();
    println!("\n  ERB band centers (24):");
    for (i, c) in centers.iter().enumerate() {
        if i % 6 == 0 {
            print!("    ");
        }
        print!("{:>5.0}Hz  ", c);
        if i % 6 == 5 {
            println!();
        }
    }
    println!();

    if let Some(path) = out {
        let json = serde_json::to_string_pretty(&results)?;
        std::fs::write(&path, json)?;
        println!("→ saved to {}", path.display());
    }
    Ok(())
}

// ─── esn subcommand ───────────────────────────────────────────────────────────

fn run_esn(
    dataset: PathBuf,
    train_split: f32,
    lambda: f32,
    seed: u64,
    leaking: f32,
) -> Result<()> {
    let files = onda_train::list_audio_files(&dataset)?;
    if files.is_empty() {
        anyhow::bail!("no audio files in {}", dataset.display());
    }

    info!(n = files.len(), "loading modspec features for ESN training");

    // Extract beat-sync modspec for all tracks
    let mut all_sequences: Vec<Vec<[f32; N_BANDS]>> = files
        .par_iter()
        .filter_map(|p| {
            let feats = onda_train::extract_track_features(p).ok()?;
            let buf = onda_audio::decode_file(p).ok()?;
            let mut steps =
                extract_beat_sync(&buf.samples, buf.channels, buf.sample_rate, feats.bpm);
            for s in steps.iter_mut() {
                l2_normalize(s);
            }
            if steps.len() < 50 {
                warn!("skipping short track (< 50 steps): {}", p.display());
                return None;
            }
            Some(steps)
        })
        .collect();

    if all_sequences.is_empty() {
        anyhow::bail!("no sequences extracted");
    }

    // Split train / test by track
    let n_train = ((all_sequences.len() as f32 * train_split) as usize).max(1);
    let test_seqs = all_sequences.split_off(n_train);
    let train_seqs = all_sequences;

    info!(
        n_train = train_seqs.len(),
        n_test = test_seqs.len(),
        "train/test split"
    );

    // Build & train ESN
    let mut esn = Esn::new(N_BANDS, N_BANDS, seed, leaking, 0.9);

    let t0 = std::time::Instant::now();
    let mut all_states = Vec::new();
    let mut all_targets = Vec::new();
    for seq in &train_seqs {
        let (states, targets) = esn.collect_states(seq, 50);
        all_states.extend(states);
        all_targets.extend(targets);
    }
    let collect_ms = t0.elapsed().as_millis();
    info!(
        n_samples = all_states.len(),
        "reservoir states collected in {collect_ms}ms"
    );

    let t1 = std::time::Instant::now();
    esn.train_ridge(&all_states, &all_targets, lambda);
    let ridge_ms = t1.elapsed().as_millis();
    info!("ridge regression: {ridge_ms}ms");

    let total_train_ms = t0.elapsed().as_millis();

    // Evaluate: mean squared error on next-step prediction
    let train_mse = eval_mse(&mut esn, &train_seqs);
    let test_mse = eval_mse(&mut esn, &test_seqs);
    let overfit_ratio = if train_mse > 0.0 { test_mse / train_mse } else { 1.0 };

    println!("\n=== ESN Experiment Results ===");
    println!("  reservoir neurons: {N_RESERVOIR}");
    println!("  leaking rate:      {leaking:.2}");
    println!("  ridge lambda:      {lambda:.0e}");
    println!("  train samples:     {}", all_states.len());
    println!("  training time:     {}ms (collect {}ms + ridge {}ms)", total_train_ms, collect_ms, ridge_ms);
    println!();
    println!("  train MSE:         {train_mse:.6}");
    println!("  test  MSE:         {test_mse:.6}");
    println!("  overfitting ratio: {overfit_ratio:.3}");
    println!();
    if overfit_ratio < 1.5 {
        println!("  → ✅ GO: ratio {overfit_ratio:.2} < 1.5 threshold (low overfitting)");
    } else {
        println!("  → ⚠️  NO-GO: ratio {overfit_ratio:.2} ≥ 1.5 (try larger lambda or more washout)");
    }
    if total_train_ms < 300_000 {
        println!("  → ✅ GO: training < 5 min ({:.1}s)", total_train_ms as f32 / 1000.0);
    } else {
        println!("  → ⚠️  NO-GO: training > 5 min ({:.1}min)", total_train_ms as f32 / 60_000.0);
    }
    Ok(())
}

fn eval_mse(esn: &mut Esn, seqs: &[Vec<[f32; N_BANDS]>]) -> f32 {
    let mut total_sq = 0.0f32;
    let mut total_n = 0usize;
    for seq in seqs {
        esn.reset();
        for t in 0..seq.len().saturating_sub(1) {
            let pred = esn.forward(&seq[t]);
            let target = &seq[t + 1];
            for (p, &tgt) in pred.iter().zip(target.iter()) {
                total_sq += (p - tgt).powi(2);
            }
            total_n += N_BANDS;
        }
    }
    if total_n > 0 { total_sq / total_n as f32 } else { 0.0 }
}

// ─── kuramoto subcommand ──────────────────────────────────────────────────────

fn run_kuramoto(bpm: f32, bars: usize, k_values: String) -> Result<()> {
    let ks: Vec<f32> = k_values
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .collect();
    if ks.is_empty() {
        anyhow::bail!("no valid K values in '{k_values}'");
    }

    let sixteenth_sec = 60.0 / (bpm * 4.0);
    let n_steps = bars * 16;

    println!("\n=== Kuramoto Experiment (BPM={bpm}, bars={bars}) ===");
    println!("  voices: kick(2Hz) hihat(8Hz) pad(0.5Hz) bass(1Hz)");
    println!("  16th-note dt = {sixteenth_sec:.4}s\n");
    println!("  {:<8} {:<14} {:<14} {}", "K", "Order param r", "Kick amp rms", "Verdict");
    println!("  {}", "─".repeat(55));

    for &k in &ks {
        let mut osc = KuramotoOscillators::new(onda_research::kuramoto::DEFAULT_OMEGA, k);
        let amps = osc.run_bars(bars, bpm);

        let r_final = osc.order_parameter();

        // RMS of kick amplitude across all steps
        let kick_rms: f32 = {
            let sum_sq: f32 = amps.iter().map(|a| a[0] * a[0]).sum();
            (sum_sq / amps.len() as f32).sqrt()
        };

        // Phase coherence: correlation between kick and hihat amplitude
        let kick_mean = amps.iter().map(|a| a[0]).sum::<f32>() / n_steps as f32;
        let hat_mean = amps.iter().map(|a| a[1]).sum::<f32>() / n_steps as f32;
        let cov: f32 = amps
            .iter()
            .map(|a| (a[0] - kick_mean) * (a[1] - hat_mean))
            .sum::<f32>()
            / n_steps as f32;
        let std_k: f32 = (amps.iter().map(|a| (a[0] - kick_mean).powi(2)).sum::<f32>()
            / n_steps as f32)
            .sqrt();
        let std_h: f32 = (amps.iter().map(|a| (a[1] - hat_mean).powi(2)).sum::<f32>()
            / n_steps as f32)
            .sqrt();
        let coherence = if std_k > 1e-6 && std_h > 1e-6 {
            cov / (std_k * std_h)
        } else {
            0.0
        };

        let verdict = if k < 0.5 {
            "loose / drifting"
        } else if k < 1.0 {
            "✅ musical sweet-spot"
        } else {
            "tight / robotic"
        };

        println!(
            "  {:<8.2} r={:.3}  kick_rms={:.3}  coh={:.3}  {}",
            k, r_final, kick_rms, coherence, verdict
        );
    }

    println!();
    // Go/No-go for K=0.8
    let k_target = 0.8f32;
    let mut osc = KuramotoOscillators::new(onda_research::kuramoto::DEFAULT_OMEGA, k_target);
    let amps = osc.run_bars(bars, bpm);
    let n = amps.len() as f32;
    let kick_mean = amps.iter().map(|a| a[0]).sum::<f32>() / n;
    let hat_mean = amps.iter().map(|a| a[1]).sum::<f32>() / n;
    let cov: f32 =
        amps.iter().map(|a| (a[0] - kick_mean) * (a[1] - hat_mean)).sum::<f32>() / n;
    let std_k = (amps.iter().map(|a| (a[0] - kick_mean).powi(2)).sum::<f32>() / n).sqrt();
    let std_h = (amps.iter().map(|a| (a[1] - hat_mean).powi(2)).sum::<f32>() / n).sqrt();
    let coh = if std_k > 1e-6 && std_h > 1e-6 { cov / (std_k * std_h) } else { 0.0 };

    if coh > 0.5 {
        println!("  → ✅ GO: K=0.8 coherence {coh:.3} > 0.5 threshold");
    } else {
        println!("  → ⚠️  NO-GO: K=0.8 coherence {coh:.3} ≤ 0.5 (check ω frequencies)");
    }
    Ok(())
}

// ─── synth subcommand ─────────────────────────────────────────────────────────

fn run_synth(
    bpm: f32,
    bars: usize,
    k: f32,
    root_hz: f32,
    out: PathBuf,
    reference: Option<PathBuf>,
) -> Result<()> {
    let sr = 44_100u32;

    // 1. Kuramoto → hit amplitudes
    let mut osc = KuramotoOscillators::new(DEFAULT_OMEGA, k);
    let kur_amps = osc.run_bars(bars, bpm);

    // 2. Build harmonic synth + voice tables
    let synth = HarmonicSynth::new(root_hz);
    let tables = synth.voice_tables(sr);

    let freqs = synth.all_frequencies();
    let coherence = spectral_coherence(&freqs);
    let dissonance = mean_dissonance(&freqs);

    let total_partials: i32 = tables.n_partials.iter().sum();
    println!("\n=== Harmonic Synthesis (physics-grounded) ===");
    println!("  root:       {root_hz:.1} Hz  ({})", note_name(root_hz));
    println!("  kick:       Bessel drum  f₀₁={:.1} Hz  (root/2)", root_hz / 2.0);
    println!("  bass:       harmonic series  f₀={root_hz:.1} Hz  ({} partials)", tables.n_partials[3]);
    println!("  pad:        just A-minor  {:.0}/{:.0}/{:.0} Hz  ({} partials)",
        root_hz, root_hz * 6.0/5.0, root_hz * 3.0/2.0, tables.n_partials[2]);
    println!("  hihat:      FM  f_c=3kHz  f_m=1.4kHz  β=3.5  ({} sidebands)", tables.n_partials[1]);
    println!("  partials:   {} total active", total_partials);
    println!("  coherence:  {coherence:.3}  (harmonic ratio coverage, 15-cent window)");
    println!("  dissonance: {dissonance:.3}  (mean Plomp-Levelt)");

    // 3. Flatten hit amps + compute step sample offsets
    let sixteenth = (60.0 / (bpm * 4.0) * sr as f32).round() as usize;
    let n_steps = kur_amps.len();
    let tail_samples = ((synth.pad[0].hit_dur_sec) * sr as f32).ceil() as usize;
    let n_samples = n_steps * sixteenth + tail_samples;

    let hit_amps_flat: Vec<f32> = kur_amps.iter()
        .flat_map(|row| row.iter().copied())
        .collect();
    let step_starts: Vec<i32> = (0..n_steps)
        .map(|s| (s * sixteenth) as i32)
        .collect();

    // 4. Render — GPU if compiled in, else Rayon CPU
    let (render_ms, path) = bench_render(&tables, &hit_amps_flat, &step_starts, n_samples, sr as f32);
    let audio = render_sequence_gpu(&tables, &hit_amps_flat, &step_starts, n_samples, sr as f32, 0.25);

    println!("  render:     {render_ms:.1}ms  via {path}");
    println!("  audio:      {} samples  ({:.2}s)", audio.len(), audio.len() as f32 / sr as f32);

    // 5. Write WAV (16-bit PCM)
    let spec = hound::WavSpec { channels: 1, sample_rate: sr, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = hound::WavWriter::create(&out, spec)?;
    for &s in &audio {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    println!("  → {}", out.display());

    // 6. Voice trigger counts
    println!("\n  Voice triggers (Kuramoto amp > 0.25):");
    for (v, name) in ["kick (Bessel)", "hihat (FM)   ", "pad  (additive)", "bass (additive)"].iter().enumerate() {
        let n = kur_amps.iter().filter(|a| a[v] >= 0.25).count();
        println!("    {name}: {n} / {n_steps}");
    }

    // 7. Optional reference: Bark-space loss + per-band comparison + optimizer
    if let Some(ref_path) = reference {
        let buf = onda_audio::decode_file(&ref_path)?;
        let mut target = extract_beat_sync(&buf.samples, buf.channels, buf.sample_rate, bpm);
        for s in target.iter_mut() { l2_normalize(s); }

        let loss = bark_loss(&audio, sr, bpm, &target);

        let mut synth_steps = extract_beat_sync(&audio, 1, sr, bpm);
        for s in synth_steps.iter_mut() { l2_normalize(s); }

        let centers = modspec::erb_centers();
        let avg_s = synth_steps.iter().fold([0.0f32; N_BANDS], |mut a, s| { for (i,&v) in s.iter().enumerate() { a[i]+=v; } a });
        let avg_r = target.iter().fold([0.0f32; N_BANDS], |mut a, s| { for (i,&v) in s.iter().enumerate() { a[i]+=v; } a });
        let ns = synth_steps.len() as f32;
        let nr = target.len() as f32;

        println!("\n  Bark-space MSE: {loss:.6}");
        println!("\n  Band    Hz    synth  ref   (█=synth ░=ref)");
        println!("  {}", "─".repeat(50));
        for b in 0..N_BANDS {
            let sv = avg_s[b] / ns;
            let rv = avg_r[b] / nr;
            let bs = "█".repeat((sv * 24.0).round() as usize);
            let br = "░".repeat((rv * 24.0).round() as usize);
            println!("  {:>2}  {:>5.0}  {:.3}  {:.3}  {}{}", b, centers[b], sv, rv, bs, br);
        }

        // 8. Coordinate-descent optimizer over root_hz
        println!("\n  Optimizing root_hz (coordinate descent, 16 candidates)...");
        let candidates = [55.0, 65.0, 73.0, 82.0, 92.0, 98.0, 110.0, 123.0,
                          130.0, 146.0, 164.0, 174.0, 196.0, 220.0, 233.0, 246.0];
        let mut best_loss = loss;
        let mut best_root = root_hz;

        for &candidate in &candidates {
            let s2 = HarmonicSynth::new(candidate);
            let t2 = s2.voice_tables(sr);
            let audio2 = render_sequence_gpu(&t2, &hit_amps_flat, &step_starts, n_samples, sr as f32, 0.25);
            let l2 = bark_loss(&audio2, sr, bpm, &target);
            if l2 < best_loss {
                best_loss = l2;
                best_root = candidate;
            }
        }

        if (best_root - root_hz).abs() > 1.0 {
            println!("  Best root: {best_root:.0} Hz ({})  MSE: {best_loss:.6}  (Δ {:.4})",
                note_name(best_root), best_loss - loss);
        } else {
            println!("  Current root {root_hz:.0} Hz already optimal  MSE: {best_loss:.6}");
        }
    }

    Ok(())
}

fn note_name(hz: f32) -> &'static str {
    // Map to nearest semitone from A0=27.5Hz
    let midi = 69.0 + 12.0 * (hz / 440.0).log2();
    let names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    names[midi.round() as usize % 12]
}

// ─── dissect subcommand ───────────────────────────────────────────────────────

fn run_dissect(input: PathBuf, threshold: f32, timeline_steps: usize) -> Result<()> {
    let files: Vec<PathBuf> = if input.is_dir() {
        onda_train::list_audio_files(&input)?
    } else {
        vec![input.clone()]
    };
    if files.is_empty() {
        anyhow::bail!("no audio files at {}", input.display());
    }

    println!("\n=== Per-Instrument Dissection ===");
    println!("  threshold: {threshold:.2}  |  files: {}\n", files.len());

    // Aggregate templates across all files
    let mut all_events = Vec::new();

    for path in &files {
        let buf = match onda_audio::decode_file(path) {
            Ok(b) => b,
            Err(e) => { eprintln!("skip {}: {e}", path.display()); continue; }
        };
        let feats = match onda_train::extract_track_features(path) {
            Ok(f) => f,
            Err(e) => { eprintln!("skip {} (features): {e}", path.display()); continue; }
        };

        // Don't L2-normalize per step — detection needs relative loudness across steps.
        // Instead normalize once by global max so all tracks are comparable.
        let mut steps = extract_beat_sync(&buf.samples, buf.channels, buf.sample_rate, feats.bpm);
        let global_max = steps.iter().flatten().cloned().fold(0.0f32, f32::max);
        if global_max > 1e-6 {
            for s in steps.iter_mut() { for v in s.iter_mut() { *v /= global_max; } }
        }

        let events = detect_events(&steps, threshold);
        if events.is_empty() {
            println!("  {}: no events detected", path.display());
            continue;
        }

        // Per-class counts
        let mut counts = std::collections::HashMap::<InstrumentClass, usize>::new();
        for ev in &events {
            *counts.entry(ev.class).or_insert(0) += 1;
        }
        let summary: Vec<String> = [InstrumentClass::Kick, InstrumentClass::Snare, InstrumentClass::Hihat,
                                     InstrumentClass::Bass, InstrumentClass::Pad, InstrumentClass::Lead]
            .iter()
            .map(|c| format!("{}={}", c.name(), counts.get(c).copied().unwrap_or(0)))
            .collect();

        println!("  {} (bpm {:.0}, {} events)", path.file_name().unwrap().to_string_lossy(), feats.bpm, events.len());
        println!("    {}", summary.join("  "));

        // Timeline visualization for the first file (or only file)
        if files.len() == 1 || all_events.is_empty() {
            print_timeline(&events, timeline_steps);
        }

        all_events.extend(events);
    }

    if all_events.is_empty() {
        return Ok(());
    }

    // Aggregate templates across the whole dataset
    let max_step = all_events.iter().map(|e| e.step).max().unwrap_or(0);
    let n_total_bars = (max_step / 16).max(1);
    let templates = build_templates(&all_events, n_total_bars);
    println!("\n=== Aggregated Instrument Templates ({} events / {} bars) ===",
        all_events.len(), n_total_bars);

    let centers = modspec::erb_centers();
    for tmpl in &templates {
        println!("\n  ▸ {} ({} events, mean strength {:.2})",
            tmpl.class.name(), tmpl.n_examples, tmpl.mean_strength);

        // Bar pattern (probability of firing per 16th-note position)
        print!("    bar: ");
        for p in 0..16 {
            let v = tmpl.bar_pattern[p];
            let ch = if v > 0.7 { '█' } else if v > 0.4 { '▓' } else if v > 0.2 { '▒' } else if v > 0.05 { '░' } else { '·' };
            print!("{ch}");
            if p == 3 || p == 7 || p == 11 { print!("│"); }
        }
        println!();

        // Spectrum: highlight the class's characteristic bands; background = average mix
        let cls_bands = onda_research::instrument::class_bands(tmpl.class);
        let max = tmpl.mean_spectrum.iter().cloned().fold(0.0f32, f32::max);
        if max > 1e-6 {
            print!("    spec:");
            for b in 0..N_BANDS {
                let v = tmpl.mean_spectrum[b] / max;
                let in_class = cls_bands.contains(&b);
                let ch = if in_class {
                    if v > 0.7 { '█' } else if v > 0.4 { '▓' } else if v > 0.2 { '▒' } else if v > 0.05 { '░' } else { '◌' }
                } else {
                    if v > 0.7 { '╳' } else if v > 0.4 { '╳' } else if v > 0.2 { '·' } else { ' ' }
                };
                print!("{ch}");
            }
            println!("  (50Hz─8kHz, █▓▒░=class bands, ╳=other)");

            // Mean activation in the class's own bands
            let class_mean: f32 = cls_bands.iter().map(|&b| tmpl.mean_spectrum[b]).sum::<f32>()
                / cls_bands.len() as f32;
            let other_mean: f32 = (0..N_BANDS).filter(|b| !cls_bands.contains(b))
                .map(|b| tmpl.mean_spectrum[b]).sum::<f32>()
                / (N_BANDS - cls_bands.len()) as f32;
            let f_lo = centers[*cls_bands.first().unwrap()];
            let f_hi = centers[*cls_bands.last().unwrap()];
            println!("    in-class: {:.3} ({:.0}-{:.0}Hz)  vs  out-of-class avg: {:.3}",
                class_mean, f_lo, f_hi, other_mean);
        }
    }

    Ok(())
}

// ─── compose subcommand ───────────────────────────────────────────────────────

fn run_compose(
    dataset: PathBuf,
    bpm: f32,
    bars: usize,
    root_hz: f32,
    threshold: f32,
    seed: u64,
    grammar_alpha: f32,
    out: PathBuf,
) -> Result<()> {
    let sr = 44_100u32;

    // 1. Learn from dataset — gather events from all tracks
    let files: Vec<PathBuf> = if dataset.is_dir() {
        onda_train::list_audio_files(&dataset)?
    } else {
        vec![dataset.clone()]
    };
    if files.is_empty() {
        anyhow::bail!("no audio files in {}", dataset.display());
    }

    info!(n = files.len(), "learning instrument templates");
    let mut all_events = Vec::new();
    let mut total_steps_across_tracks = 0usize;
    for path in &files {
        let buf = match onda_audio::decode_file(path) {
            Ok(b) => b, Err(_) => continue,
        };
        let feats = match onda_train::extract_track_features(path) {
            Ok(f) => f, Err(_) => continue,
        };
        let mut steps = extract_beat_sync(&buf.samples, buf.channels, buf.sample_rate, feats.bpm);
        let global_max = steps.iter().flatten().cloned().fold(0.0f32, f32::max);
        if global_max > 1e-6 {
            for s in steps.iter_mut() { for v in s.iter_mut() { *v /= global_max; } }
        }
        total_steps_across_tracks += steps.len();
        all_events.extend(detect_events(&steps, threshold));
    }
    if all_events.is_empty() {
        anyhow::bail!("no events detected — try lowering --threshold");
    }
    let n_total_bars = (total_steps_across_tracks / 16).max(1);

    let mut templates = build_templates(&all_events, n_total_bars);
    let influence = learn_cross_influence(&all_events);

    // Apply rhythm grammar: blend learned patterns with canonical (4-on-the-floor, etc.)
    // This gives the model musical structure even when training data is too diverse.
    let grammar_alpha = grammar_alpha.clamp(0.0, 1.0);
    for t in templates.iter_mut() {
        t.bar_pattern = blend_with_grammar(&t.bar_pattern, t.class, grammar_alpha);
    }

    println!("\n=== ONDA Compose ===");
    println!("  learned from:  {} tracks, {} events", files.len(), all_events.len());
    println!("  grammar alpha: {grammar_alpha:.2} (1.0=pure canonical, 0.0=pure learned)");
    println!("  templates:");
    for t in &templates {
        let avg_density: f32 = t.bar_pattern.iter().sum::<f32>() / 16.0;
        println!("    {:7} — {} events, avg density {:.2}/bar",
            t.class.name(), t.n_examples, avg_density * 16.0);
    }

    // Show the cross-influence matrix
    println!("\n  Cross-influence matrix (log-odds shift; +=encourages, -=discourages):");
    let names = ["kick", "snare", "hihat", "bass", "pad", "lead"];
    print!("           ");
    for n in &names { print!(" {:>6}", n); }
    println!();
    for i in 0..6 {
        print!("    {:>6} →", names[i]);
        for j in 0..6 {
            let v = influence.m[i][j];
            print!(" {:>+6.2}", v);
        }
        println!();
    }

    // 2. Run the swarm (clone templates so we can still read them for display below)
    let templates_display = templates.clone();
    let mut sw = InstrumentSwarm::new(templates, influence, seed);
    let kur_amps = sw.run_bars(bars);

    // Print resulting per-class trigger counts and bar-grid for the first 32 steps
    let mut counts = [0usize; N_VOICES];
    for row in &kur_amps {
        for v in 0..N_VOICES {
            if row[v] > 0.0 { counts[v] += 1; }
        }
    }
    println!("\n  Swarm output: {} bars × 16 = {} steps", bars, kur_amps.len());
    let voice_names = ["kick ", "hihat", "pad  ", "bass "];
    for v in 0..N_VOICES {
        let total: f32 = kur_amps.iter().map(|r| r[v]).sum();
        println!("    voice {} ({}): {} triggers, total energy {:.1}", v, voice_names[v], counts[v], total);
    }

    println!("\n  Composed pattern (first 32 steps):  (█>0.6  ▓>0.3  ░>0)");
    for v in 0..N_VOICES {
        let mut line = String::new();
        for (i, row) in kur_amps.iter().take(32).enumerate() {
            if row[v] > 0.6 { line.push('█'); }
            else if row[v] > 0.3 { line.push('▓'); }
            else if row[v] > 0.0 { line.push('░'); }
            else { line.push('·'); }
            if (i + 1) % 16 == 0 { line.push('│'); }
            else if (i + 1) % 4 == 0 { line.push(' '); }
        }
        println!("    {}: {}", voice_names[v], line);
    }
    // Print the underlying grammar-blended bar patterns for transparency
    println!("\n  Grammar-blended bar patterns (prob per 16th-note position):");
    let class_to_voice = [
        (InstrumentClass::Kick,  "kick "),
        (InstrumentClass::Hihat, "hihat"),
        (InstrumentClass::Pad,   "pad  "),
        (InstrumentClass::Bass,  "bass "),
    ];
    for (cls, vname) in class_to_voice {
        if let Some(t) = templates_display.iter().find(|t| t.class == cls) {
            print!("    {vname}: ");
            for p in 0..16 {
                let v = t.bar_pattern[p];
                let ch = if v > 0.8 { '█' } else if v > 0.5 { '▓' } else if v > 0.2 { '▒' } else if v > 0.05 { '░' } else { '·' };
                print!("{ch}");
                if p == 3 || p == 7 || p == 11 { print!(" "); }
            }
            println!();
        }
    }

    // 3. Render via hybrid arrangement: drums (samples) + bass/pad (synth) + sidechain
    let kit_t0 = std::time::Instant::now();
    let kit = DrumKit::build(sr);
    let kit_ms = kit_t0.elapsed().as_millis();
    let synth = HarmonicSynth::new(root_hz);
    let mix = MixLevels::default();

    println!("\n  drum kit baked in {kit_ms}ms (kick/snare/hihat/clap)");
    println!("  mix:  kick={:.2}  snare={:.2}  hihat={:.2}  bass={:.2}  pad={:.2}  sidechain={:.2}",
        mix.kick, mix.snare, mix.hihat, mix.bass, mix.pad, mix.sidechain);

    let render_t0 = std::time::Instant::now();
    let audio = render_arrangement(&kur_amps, &[], bpm, sr, &kit, &synth, &mix);
    let render_ms = render_t0.elapsed().as_millis();

    println!("  render: {render_ms}ms (CPU arrangement), {} samples ({:.2}s)",
        audio.len(), audio.len() as f32 / sr as f32);

    // 4. WAV
    let spec = hound::WavSpec { channels: 1, sample_rate: sr, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = hound::WavWriter::create(&out, spec)?;
    for &s in &audio {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    println!("  → {}", out.display());

    Ok(())
}

fn print_timeline(events: &[onda_research::instrument::InstrumentEvent], n_steps: usize) {
    println!("\n    Timeline (first {n_steps} 16ths, k=kick s=snare h=hihat b=bass p=pad l=lead):");

    let rows = [
        (InstrumentClass::Kick,  'K'),
        (InstrumentClass::Snare, 'S'),
        (InstrumentClass::Hihat, 'H'),
        (InstrumentClass::Bass,  'B'),
        (InstrumentClass::Pad,   'P'),
        (InstrumentClass::Lead,  'L'),
    ];

    for (cls, mark) in rows {
        let mut line = vec!['·'; n_steps];
        for ev in events {
            if ev.class == cls && ev.step < n_steps {
                line[ev.step] = mark;
            }
        }
        // Insert beat dividers every 4
        let mut s = String::new();
        for (i, c) in line.iter().enumerate() {
            s.push(*c);
            if (i + 1) % 16 == 0 { s.push('│'); }
            else if (i + 1) % 4 == 0 { s.push(' '); }
        }
        println!("    {} {} {}", mark, cls.name(), s);
    }
}
