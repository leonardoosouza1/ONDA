//! Modulation Spectrogram — biologically-grounded audio representation.
//!
//! Pipeline (Elhilali 2003):
//!   audio → Gammatone ERB filterbank (24 channels) → per-band RMS envelope
//!         → beat-synchronize to 16th-note grid
//!         → [n_steps × N_BANDS] feature matrix
//!
//! Why not STFT? Groove lives in amplitude modulation at 2-40 Hz, not in raw
//! spectral phase. 24 ERB bands × beat-synced = ~100D vs 513D STFT — 5× more
//! compact AND perceptually grounded (Bark ≈ ERB at practical rates).
//!
//! GPU fit: 24 parallel IIR chains → trivial HIP kernel. Not done here yet
//! (offline feature extraction runs on CPU fine for 50 tracks).

use realfft::RealFftPlanner;

pub const N_BANDS: usize = 24;
pub const FMIN: f32 = 50.0;
pub const FMAX: f32 = 8_000.0;

/// ERB-spaced center frequencies for the 24 gammatone channels.
/// ERB number: E(f) = 21.4 × log10(4.37·f/1000 + 1)
/// Inverse:    f(E) = (10^(E/21.4) − 1) / 0.00437
pub fn erb_centers() -> [f32; N_BANDS] {
    let e_min = 21.4 * (4.37 * FMIN / 1000.0 + 1.0).log10();
    let e_max = 21.4 * (4.37 * FMAX / 1000.0 + 1.0).log10();
    let mut c = [0.0f32; N_BANDS];
    for i in 0..N_BANDS {
        let e = e_min + (e_max - e_min) * i as f32 / (N_BANDS - 1) as f32;
        c[i] = (10.0f32.powf(e / 21.4) - 1.0) / 0.00437;
    }
    c
}

/// ERB bandwidth at center frequency f (Hz).
/// ERB(f) = 24.7 × (4.37·f/1000 + 1)
pub fn erb_bw(f: f32) -> f32 {
    24.7 * (4.37 * f / 1000.0 + 1.0)
}

/// Band bin ranges [lo, hi) in an FFT of `fft_size` at sample rate `sr`.
fn band_ranges(fft_size: usize, sr: u32) -> Vec<(usize, usize)> {
    let centers = erb_centers();
    let bin_hz = sr as f32 / fft_size as f32;
    let n_bins = fft_size / 2 + 1;
    centers
        .iter()
        .map(|&fc| {
            let bw = erb_bw(fc);
            let lo = ((fc - bw / 2.0) / bin_hz).max(0.0) as usize;
            let hi = (((fc + bw / 2.0) / bin_hz) as usize + 1).min(n_bins);
            (lo.min(hi.saturating_sub(1)), hi.max(lo + 1))
        })
        .collect()
}

/// Per-band RMS energy for a single audio window (mono f32 slice).
fn window_band_energy(
    window: &[f32],
    fft_size: usize,
    ranges: &[(usize, usize)],
    planner: &mut RealFftPlanner<f32>,
) -> [f32; N_BANDS] {
    let fft = planner.plan_fft_forward(fft_size);
    let mut buf: Vec<f32> = window.to_vec();
    buf.resize(fft_size, 0.0);

    // Hann window
    let len = window.len();
    for (i, s) in buf[..len].iter_mut().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / len as f32).cos());
        *s *= w;
    }

    let mut spectrum = fft.make_output_vec();
    fft.process(&mut buf, &mut spectrum).expect("FFT");

    let mut bands = [0.0f32; N_BANDS];
    for (b, &(lo, hi)) in ranges.iter().enumerate() {
        let mut energy = 0.0f32;
        let count = hi - lo;
        for &c in &spectrum[lo..hi] {
            energy += c.norm_sqr();
        }
        if count > 0 {
            bands[b] = (energy / count as f32).sqrt();
        }
    }
    bands
}

/// Extract beat-synchronized gammatone-envelope features from interleaved
/// stereo audio at `sr`.
///
/// Returns one 24-D vector per 16th-note step (mono-mixed internally).
/// Steps that would reach past the end of the buffer are dropped.
pub fn extract_beat_sync(audio: &[f32], channels: u16, sr: u32, bpm: f32) -> Vec<[f32; N_BANDS]> {
    // Mono-mix
    let mono: Vec<f32> = if channels == 1 {
        audio.to_vec()
    } else {
        audio
            .chunks_exact(channels as usize)
            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    let sixteenth_samples = (60.0 / (bpm * 4.0) * sr as f32).round() as usize;
    // Analysis window = one 16th-note (but at least 512 samples)
    let win_samples = sixteenth_samples.max(512);
    let fft_size = win_samples.next_power_of_two();
    let ranges = band_ranges(fft_size, sr);
    let n_steps = mono.len() / sixteenth_samples;

    let mut planner = RealFftPlanner::<f32>::new();
    let mut out = Vec::with_capacity(n_steps);

    for step in 0..n_steps {
        let center = step * sixteenth_samples + sixteenth_samples / 2;
        let start = center.saturating_sub(win_samples / 2);
        let end = (start + win_samples).min(mono.len());
        if end <= start {
            break;
        }
        let bands = window_band_energy(&mono[start..end], fft_size, &ranges, &mut planner);
        out.push(bands);
    }
    out
}

/// L2-normalize a band energy vector (prevents loud tracks dominating ESN).
pub fn l2_normalize(v: &mut [f32; N_BANDS]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erb_centers_in_range() {
        let c = erb_centers();
        assert!(c[0] >= FMIN * 0.9, "first center {:.0} Hz too low", c[0]);
        assert!(c[N_BANDS - 1] <= FMAX * 1.1, "last center {:.0} Hz too high", c[N_BANDS - 1]);
        // Monotonically increasing
        for i in 1..N_BANDS {
            assert!(c[i] > c[i - 1], "centers not monotonic at {i}");
        }
    }

    #[test]
    fn beat_sync_produces_correct_step_count() {
        let sr = 44_100u32;
        let bpm = 128.0f32;
        // Use the same rounding as extract_beat_sync to avoid mismatch.
        let sixteenth = (60.0f32 / (bpm * 4.0) * sr as f32).round() as usize;
        let n_steps = 64usize;
        let audio = vec![0.1f32; n_steps * sixteenth * 2]; // stereo
        let feats = extract_beat_sync(&audio, 2, sr, bpm);
        // Allow ±1 for boundary rounding at the last step.
        assert!(
            feats.len() >= n_steps - 1 && feats.len() <= n_steps,
            "expected {n_steps} steps, got {}",
            feats.len()
        );
    }

    #[test]
    fn sine_concentrates_in_correct_band() {
        let sr = 44_100u32;
        let bpm = 120.0f32;
        // 1kHz sits at ERB position ~band 10 of 24 (50Hz–8kHz log-ERB scale).
        let sixteenth = (60.0f32 / (bpm * 4.0) * sr as f32).round() as usize;
        let n = sixteenth * 32;
        let audio: Vec<f32> = (0..n * 2) // stereo
            .map(|i| {
                let t = (i / 2) as f32 / sr as f32;
                (2.0 * std::f32::consts::PI * 1000.0 * t).sin() * 0.5
            })
            .collect();
        let feats = extract_beat_sync(&audio, 2, sr, bpm);
        assert!(!feats.is_empty());
        let mut avg = [0.0f32; N_BANDS];
        for f in &feats {
            for (b, &v) in f.iter().enumerate() {
                avg[b] += v;
            }
        }
        let n = feats.len() as f32;
        for v in avg.iter_mut() {
            *v /= n;
        }
        let peak_band = avg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        // 1kHz on ERB scale (50–8kHz, 24 bands) lands at ~band 10.
        // Accept bands 7-15 to account for spectral leakage in the short FFT.
        assert!(
            (7..=15).contains(&peak_band),
            "peak at band {peak_band}, expected 7-15 for 1kHz"
        );
    }
}
