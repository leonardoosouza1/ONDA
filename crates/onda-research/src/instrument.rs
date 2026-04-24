//! Per-instrument analysis — extract what each instrument SOUNDS LIKE
//! from real audio so that swarm agents have something to learn from.
//!
//! Pipeline:
//!   modspec[step][band] → per-band spectral flux → onset detection
//!     → for each onset: classify by spectral signature
//!     → aggregate into instrument templates (typical spectrum + bar position)
//!
//! Why per-band onsets, not whole-spectrum onsets?
//!   A kick and a hihat can fire on the same step. Whole-spectrum onset
//!   detection would conflate them. Per-band detection lets the kick
//!   register in band 0 while the hihat registers in band 21 — same step,
//!   two distinct events.
//!
//! Classification is rule-based for now (no learning yet) — the rules
//! come directly from psychoacoustics: kick is sub-bass dominant,
//! hihat is high-frequency dominant, etc. The learned swarm can refine
//! these later.

use std::collections::HashMap;

use crate::modspec::N_BANDS;

/// Six instrument classes that cover most of electronic / pop music.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstrumentClass {
    Kick,    // sub-bass dominant (bands 0-2, 50-145 Hz)
    Snare,   // mid + high transient (bands 5-9 + 17-22)
    Hihat,   // high-frequency dominant (bands 18-23, 3.7-8 kHz)
    Bass,    // sustained low (bands 1-4, 94-274 Hz), soft onset
    Pad,     // sustained mid (bands 5-12, 350-1400 Hz)
    Lead,    // varying mid-high (bands 8-16, 700-2700 Hz)
}

impl InstrumentClass {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Kick => "kick",
            Self::Snare => "snare",
            Self::Hihat => "hihat",
            Self::Bass => "bass",
            Self::Pad => "pad",
            Self::Lead => "lead",
        }
    }

    /// Centre-of-mass band for each instrument (used for the spectral mean).
    pub fn centre_band(&self) -> usize {
        match self {
            Self::Kick => 1,
            Self::Snare => 7,
            Self::Hihat => 21,
            Self::Bass => 2,
            Self::Pad => 8,
            Self::Lead => 12,
        }
    }
}

/// One detected instrument event.
#[derive(Debug, Clone)]
pub struct InstrumentEvent {
    /// Index into the modspec sequence (0..n_steps).
    pub step: usize,
    /// 16th-note position within the bar (0..16).
    pub bar_pos: usize,
    /// Snapshot of the 24-band spectrum at this event.
    pub spectrum: [f32; N_BANDS],
    /// Total band-energy summed across the spectrum.
    pub strength: f32,
    /// Classified instrument.
    pub class: InstrumentClass,
}

// ─── Onset detection ─────────────────────────────────────────────────────────

/// Per-band spectral flux: positive change in band energy from t-1 to t.
///
/// Returns `flux[step][band]` — same shape as `modspec`.
pub fn spectral_flux(modspec: &[[f32; N_BANDS]]) -> Vec<[f32; N_BANDS]> {
    let mut out = vec![[0.0f32; N_BANDS]; modspec.len()];
    for t in 1..modspec.len() {
        for b in 0..N_BANDS {
            let d = modspec[t][b] - modspec[t - 1][b];
            out[t][b] = d.max(0.0);
        }
    }
    out
}

/// Frequency-band ranges that define each instrument class (psychoacoustic).
pub fn class_bands(c: InstrumentClass) -> &'static [usize] {
    match c {
        InstrumentClass::Kick  => &[0, 1, 2],            // 50–145 Hz
        InstrumentClass::Bass  => &[1, 2, 3, 4],         // 94–274 Hz
        InstrumentClass::Snare => &[5, 6, 7, 8, 9],      // 350–820 Hz (body)
        InstrumentClass::Pad   => &[5, 6, 7, 8, 9, 10, 11, 12], // 350–1400 Hz
        InstrumentClass::Lead  => &[10, 11, 12, 13, 14, 15], // 990–2300 Hz
        InstrumentClass::Hihat => &[18, 19, 20, 21, 22, 23], // 3700–8000 Hz
    }
}

/// Whether this class fires on transients (use flux) or sustained energy (use level).
fn is_transient(c: InstrumentClass) -> bool {
    matches!(c, InstrumentClass::Kick | InstrumentClass::Snare | InstrumentClass::Hihat)
}

/// Multi-label detection: emits ONE event per (step, active_class) pair.
///
/// Each instrument class is decided INDEPENDENTLY based on whether its
/// characteristic frequency bands are active at that step. A single step
/// can fire kick + hihat + bass simultaneously, like real drum patterns do.
///
/// `flux_threshold`: per-band activation threshold on normalized flux/level.
pub fn detect_events(
    modspec: &[[f32; N_BANDS]],
    flux_threshold: f32,
) -> Vec<InstrumentEvent> {
    let flux = spectral_flux(modspec);
    let n_steps = modspec.len();
    let mut events = Vec::new();

    // Per-band peak flux for adaptive thresholding
    let mut peak_flux = [0.0f32; N_BANDS];
    for t in 0..n_steps {
        for b in 0..N_BANDS {
            peak_flux[b] = peak_flux[b].max(flux[t][b]);
        }
    }

    let all_classes = [
        InstrumentClass::Kick, InstrumentClass::Bass, InstrumentClass::Snare,
        InstrumentClass::Pad, InstrumentClass::Lead, InstrumentClass::Hihat,
    ];

    for t in 0..n_steps {
        for &cls in &all_classes {
            let bands = class_bands(cls);
            // ALL classes use spectral flux for onset detection — sustained
            // instruments only count when their energy RISES (a new note),
            // not when they're already playing. Otherwise pad/bass would
            // fire every step and overwhelm the templates.
            let signal: Vec<f32> = bands.iter().map(|&b| flux[t][b]).collect();
            let peaks: &[f32; N_BANDS] = &peak_flux;
            let transient = is_transient(cls);
            // Normalized score for this class: average of normalized band activations
            let mut sum = 0.0f32;
            let mut hits = 0usize;
            for (i, &b) in bands.iter().enumerate() {
                if peaks[b] < 1e-6 { continue; }
                let norm = signal[i] / peaks[b];
                sum += norm;
                if norm > flux_threshold { hits += 1; }
            }
            // Class is active iff at least 60% of its bands cross threshold
            let active = hits as f32 >= 0.6 * bands.len() as f32 && sum / bands.len() as f32 > flux_threshold;
            if !active { continue; }

            // For transient classes: require the class's bands to be the
            // CONCENTRATION of energy at this onset, not just present.
            // We use peakiness: max-band-energy(in-class) / max-band-energy(out-of-class).
            if transient {
                let in_class_max: f32 = bands.iter().map(|&b| modspec[t][b])
                    .fold(0.0f32, f32::max);
                let out_class_max: f32 = (0..N_BANDS)
                    .filter(|b| !bands.contains(b))
                    .map(|b| modspec[t][b])
                    .fold(0.0f32, f32::max);
                // The class's strongest band must be at least 60% as loud as
                // the loudest out-of-class band → kick competes with bass etc.
                if out_class_max > 1e-6 && in_class_max < 0.6 * out_class_max { continue; }
            }

            events.push(InstrumentEvent {
                step: t,
                bar_pos: t % 16,
                spectrum: modspec[t],
                strength: sum / bands.len() as f32,
                class: cls,
            });
        }
    }
    // Per-class debounce — drop events that come too soon after the same class.
    // Min spacing per class (16ths): kick=3, snare=3, hihat=1, bass=2, pad=4, lead=2
    fn min_gap(c: InstrumentClass) -> usize {
        match c {
            InstrumentClass::Kick | InstrumentClass::Snare => 3,
            InstrumentClass::Hihat => 1,
            InstrumentClass::Bass | InstrumentClass::Lead => 2,
            InstrumentClass::Pad => 4,
        }
    }
    let mut last_step: HashMap<InstrumentClass, usize> = HashMap::new();
    let mut filtered = Vec::with_capacity(events.len());
    for ev in events {
        let gap = min_gap(ev.class);
        let prev = last_step.get(&ev.class).copied();
        if let Some(p) = prev {
            if ev.step - p < gap { continue; }
        }
        last_step.insert(ev.class, ev.step);
        filtered.push(ev);
    }
    filtered
}


// ─── Instrument templates ────────────────────────────────────────────────────

/// A learned-by-aggregation profile for one instrument class.
#[derive(Debug, Clone)]
pub struct InstrumentTemplate {
    pub class: InstrumentClass,
    /// Mean band energies when this instrument fires.
    pub mean_spectrum: [f32; N_BANDS],
    /// Probability of firing at each 16th-note position within a bar.
    pub bar_pattern: [f32; 16],
    /// Mean strength.
    pub mean_strength: f32,
    /// Number of training events.
    pub n_examples: usize,
}

/// Build one template per detected instrument class.
///
/// `n_total_bars` — total number of bars in the source so we can normalize
/// the bar pattern as "fraction of bars where this class fires at position P".
pub fn build_templates(events: &[InstrumentEvent], n_total_bars: usize) -> Vec<InstrumentTemplate> {
    let mut by_class: HashMap<InstrumentClass, Vec<&InstrumentEvent>> = HashMap::new();
    for ev in events {
        by_class.entry(ev.class).or_default().push(ev);
    }

    let n_bars = n_total_bars.max(1) as f32;
    let mut templates = Vec::new();
    for (class, evs) in by_class {
        let n = evs.len() as f32;
        if n < 1.0 { continue; }

        let mut mean_spec = [0.0f32; N_BANDS];
        let mut pattern = [0.0f32; 16];
        let mut strength = 0.0f32;

        for ev in &evs {
            for b in 0..N_BANDS {
                mean_spec[b] += ev.spectrum[b];
            }
            pattern[ev.bar_pos] += 1.0;
            strength += ev.strength;
        }
        for b in 0..N_BANDS { mean_spec[b] /= n; }
        // Bar pattern: sharpen by subtracting the mean count and renormalizing.
        // Positions above the average → kept (these are the characteristic
        // beat positions for this class). Positions at/below average → zeroed.
        // Then divide by max so the strongest beat is at probability 1.0.
        let mean: f32 = pattern.iter().sum::<f32>() / 16.0;
        for p in pattern.iter_mut() {
            *p = (*p - mean).max(0.0);
        }
        let max = pattern.iter().cloned().fold(0.0f32, f32::max);
        if max > 1e-6 {
            for p in pattern.iter_mut() { *p = (*p / max).clamp(0.0, 1.0); }
        }
        let _ = n_bars; // density implicit via the (zeroed) below-average positions
        strength /= n;

        templates.push(InstrumentTemplate {
            class,
            mean_spectrum: mean_spec,
            bar_pattern: pattern,
            mean_strength: strength,
            n_examples: evs.len(),
        });
    }
    templates.sort_by(|a, b| b.n_examples.cmp(&a.n_examples));
    templates
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_spec(values: &[(usize, f32)]) -> [f32; N_BANDS] {
        let mut s = [0.0f32; N_BANDS];
        for &(b, v) in values { s[b] = v; }
        s
    }

    #[test]
    fn flux_is_positive_change_only() {
        let modspec = vec![
            [0.0; N_BANDS],
            synth_spec(&[(0, 1.0)]),
            [0.0; N_BANDS],
        ];
        let flux = spectral_flux(&modspec);
        assert!(flux[1][0] > 0.5, "rising edge should produce positive flux");
        assert_eq!(flux[2][0], 0.0, "falling edge should produce zero flux");
    }

    #[test]
    fn detect_events_finds_isolated_kick() {
        let mut modspec = vec![[0.0f32; N_BANDS]; 32];
        // 4-on-the-floor kick on steps 0,4,8,12,16,20,24,28
        for &t in &[0usize, 4, 8, 12, 16, 20, 24, 28] {
            for b in 0..3 {
                modspec[t][b] = 0.8 - b as f32 * 0.1;
            }
        }
        let events = detect_events(&modspec, 0.3);
        let kicks: Vec<_> = events.iter().filter(|e| e.class == InstrumentClass::Kick).collect();
        assert!(kicks.len() >= 6, "expected ~8 kicks, found {}", kicks.len());
    }

    #[test]
    fn templates_aggregate_per_class() {
        let mut modspec = vec![[0.0f32; N_BANDS]; 32];
        for &t in &[0usize, 4, 8, 12, 16, 20, 24, 28] {
            for b in 0..3 { modspec[t][b] = 0.8; }
        }
        for &t in &[2usize, 6, 10, 14, 18, 22, 26, 30] {
            for b in 18..N_BANDS { modspec[t][b] = 0.5; }
        }
        let events = detect_events(&modspec, 0.3);
        let n_bars = modspec.len() / 16;
        let templates = build_templates(&events, n_bars);
        assert!(templates.len() >= 2, "expected kick + hihat templates");
        let has_kick = templates.iter().any(|t| t.class == InstrumentClass::Kick);
        let has_hihat = templates.iter().any(|t| t.class == InstrumentClass::Hihat);
        assert!(has_kick && has_hihat, "missing kick or hihat template");
    }
}
