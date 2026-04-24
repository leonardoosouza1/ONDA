//! Instrument swarm — SACI-inspired agents that observe each other to compose.
//!
//! Each agent owns one InstrumentClass and one InstrumentTemplate. At every
//! 16th-note step, agents make a JOINT decision:
//!
//!   1. Compute own base probability = template.bar_pattern[step % 16]
//!   2. Observe partners' recent decisions (last K steps)
//!   3. Apply cross-influence: learned co-occurrence weights between classes
//!   4. Sample (or threshold) → fire/silent
//!   5. Update shared history
//!
//! The cross-influence weights come from REAL music — extracted from the
//! dataset via `learn_cross_influence`. This is the "swarm conversation":
//! kick fires → bass becomes more likely (low-end coupling), kick fires →
//! snare becomes LESS likely (back-beat alternation), etc.
//!
//! The swarm produces `[f32; 4]` amplitudes per step, drop-in compatible
//! with `HarmonicSynth::render_sequence`. Voice order matches the synth:
//!   0=kick, 1=hihat, 2=pad, 3=bass.

use std::collections::HashMap;

use crate::instrument::{InstrumentClass, InstrumentEvent, InstrumentTemplate};
use crate::kuramoto::N_VOICES;

/// One agent in the swarm — owns one instrument class.
#[derive(Debug, Clone)]
pub struct InstrumentAgent {
    pub template: InstrumentTemplate,
    /// Bias added to log-odds (sets baseline density).
    pub base_logit: f32,
}

/// Cross-influence matrix: M[i][j] = log-odds shift on agent j when agent i
/// fired at lag-1 (the previous step).
///
/// Rows/cols index `ALL_CLASSES`. Positive = encourages, negative = discourages.
#[derive(Debug, Clone)]
pub struct CrossInfluence {
    pub m: [[f32; 6]; 6],
}

impl CrossInfluence {
    /// Reasonable musical defaults — used when no training data is available.
    /// Encodes well-known patterns: kick+bass cohesion, kick/snare alternation, etc.
    pub fn defaults() -> Self {
        let mut m = [[0.0f32; 6]; 6];
        let i = idx;
        // Kick fires → Bass MORE (low-end glue)
        m[i(InstrumentClass::Kick)][i(InstrumentClass::Bass)] = 1.5;
        // Kick fires → Snare LESS (alternation)
        m[i(InstrumentClass::Kick)][i(InstrumentClass::Snare)] = -2.0;
        // Snare fires → Kick LESS
        m[i(InstrumentClass::Snare)][i(InstrumentClass::Kick)] = -1.0;
        // Hihat fires → Hihat LESS (avoid roll, debounce)
        m[i(InstrumentClass::Hihat)][i(InstrumentClass::Hihat)] = -1.5;
        // Bass fires → Bass strong continuation
        m[i(InstrumentClass::Bass)][i(InstrumentClass::Bass)] = 0.8;
        // Pad fires → Pad strong continuation (holds chord)
        m[i(InstrumentClass::Pad)][i(InstrumentClass::Pad)] = 2.0;
        // Lead fires → Lead continuation
        m[i(InstrumentClass::Lead)][i(InstrumentClass::Lead)] = 1.0;
        Self { m }
    }
}

const ALL_CLASSES: [InstrumentClass; 6] = [
    InstrumentClass::Kick,
    InstrumentClass::Snare,
    InstrumentClass::Hihat,
    InstrumentClass::Bass,
    InstrumentClass::Pad,
    InstrumentClass::Lead,
];

fn idx(c: InstrumentClass) -> usize {
    ALL_CLASSES.iter().position(|&x| x == c).unwrap()
}

// ─── The swarm ───────────────────────────────────────────────────────────────

pub struct InstrumentSwarm {
    pub agents: Vec<InstrumentAgent>,
    pub influence: CrossInfluence,
    /// Last decision per class (1.0 = fired with that amplitude, 0.0 = silent).
    pub last: [f32; 6],
    /// Random seed for sampling.
    rng_state: u64,
}

impl InstrumentSwarm {
    pub fn new(templates: Vec<InstrumentTemplate>, influence: CrossInfluence, seed: u64) -> Self {
        let agents = templates.into_iter().map(|t| InstrumentAgent {
            template: t,
            base_logit: 0.0,
        }).collect();
        Self { agents, influence, last: [0.0; 6], rng_state: seed.max(1) }
    }

    /// Decide for one step. Returns `[fire_amp; 6]` indexed by `ALL_CLASSES`.
    pub fn step(&mut self, bar_pos: usize) -> [f32; 6] {
        let mut decisions = [0.0f32; 6];
        // Snapshot agent params first so we don't double-borrow self
        struct Snapshot { class_idx: usize, base_p: f32, base_logit: f32, strength: f32 }
        let snaps: Vec<Snapshot> = self.agents.iter().map(|a| Snapshot {
            class_idx: idx(a.template.class),
            base_p: a.template.bar_pattern[bar_pos].clamp(0.001, 0.999),
            base_logit: a.base_logit,
            strength: a.template.mean_strength,
        }).collect();

        for s in &snaps {
            let mut logit = (s.base_p / (1.0 - s.base_p)).ln() + s.base_logit;
            for j in 0..6 {
                if self.last[j] > 0.0 {
                    logit += self.influence.m[j][s.class_idx] * self.last[j];
                }
            }
            let p = 1.0 / (1.0 + (-logit).exp());
            let r = self.next_unit();
            if r < p {
                let amp = (s.strength * (0.7 + 0.6 * r)).clamp(0.3, 1.0);
                decisions[s.class_idx] = amp;
            }
        }
        self.last = decisions;
        decisions
    }

    /// Run the swarm for `n_bars` bars. Returns one `[f32; N_VOICES]` per
    /// 16th step, matching the layout expected by `HarmonicSynth`.
    /// Maps the 6-class swarm output into the 4-voice synth space:
    ///   synth[0] = kick, synth[1] = hihat, synth[2] = max(pad, lead), synth[3] = max(bass, snare)
    pub fn run_bars(&mut self, n_bars: usize) -> Vec<[f32; N_VOICES]> {
        let n_steps = n_bars * 16;
        let mut out = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let d = self.step(s % 16);
            let kick  = d[idx(InstrumentClass::Kick)];
            let snare = d[idx(InstrumentClass::Snare)];
            let hihat = d[idx(InstrumentClass::Hihat)];
            let bass  = d[idx(InstrumentClass::Bass)];
            let pad   = d[idx(InstrumentClass::Pad)];
            let lead  = d[idx(InstrumentClass::Lead)];
            out.push([
                kick,
                hihat,
                pad.max(lead),       // pad voice carries lead too
                bass.max(snare * 0.7),
            ]);
        }
        out
    }

    fn next_unit(&mut self) -> f32 {
        // splitmix64
        let mut z = self.rng_state.wrapping_add(0x9E3779B97F4A7C15);
        self.rng_state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / (1u32 << 24) as f32
    }
}

// ─── Cross-influence learning from real events ───────────────────────────────

/// Learn cross-influence weights from real instrument events.
///
/// For each ordered pair (i, j): count how often class j fires at step t
/// when class i fired at step t-1. Convert to log-odds shift.
///
/// `events` should be sorted by step ascending.
pub fn learn_cross_influence(events: &[InstrumentEvent]) -> CrossInfluence {
    // Group events by step
    let mut by_step: HashMap<usize, Vec<InstrumentClass>> = HashMap::new();
    for ev in events {
        by_step.entry(ev.step).or_default().push(ev.class);
    }
    if by_step.is_empty() { return CrossInfluence::defaults(); }

    let max_step = by_step.keys().copied().max().unwrap_or(0);

    // Marginal probabilities P(class fires at step t)
    let mut total_fires = [0u32; 6];
    for cs in by_step.values() {
        for &c in cs { total_fires[idx(c)] += 1; }
    }
    let n_steps = (max_step + 1) as f32;
    let mut p_marginal = [0.0f32; 6];
    for k in 0..6 { p_marginal[k] = (total_fires[k] as f32 / n_steps).clamp(0.001, 0.999); }

    // Conditional: count(j at t & i at t-1) / count(i at t-1)
    let mut joint = [[0u32; 6]; 6];   // joint[i][j] = #(i at t-1 AND j at t)
    let mut count_i = [0u32; 6];
    for t in 1..=max_step {
        let prev = match by_step.get(&(t - 1)) { Some(v) => v, None => continue };
        for &ci in prev { count_i[idx(ci)] += 1; }
        let cur = match by_step.get(&t) { Some(v) => v, None => continue };
        for &ci in prev {
            for &cj in cur {
                joint[idx(ci)][idx(cj)] += 1;
            }
        }
    }

    // Log-odds shift: log( P(j|i_prev) / P(j) )
    let mut m = [[0.0f32; 6]; 6];
    for i in 0..6 {
        if count_i[i] == 0 { continue; }
        for j in 0..6 {
            let p_cond = (joint[i][j] as f32 / count_i[i] as f32).clamp(0.001, 0.999);
            m[i][j] = (p_cond / p_marginal[j]).ln();
        }
    }
    CrossInfluence { m }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modspec::N_BANDS;

    fn dummy_template(class: InstrumentClass, density: f32) -> InstrumentTemplate {
        let mut bar = [0.0f32; 16];
        for i in 0..16 {
            // Density of firing at each bar position
            bar[i] = if i % 4 == 0 { density } else { density * 0.3 };
        }
        InstrumentTemplate {
            class,
            mean_spectrum: [0.5; N_BANDS],
            bar_pattern: bar,
            mean_strength: 0.5,
            n_examples: 10,
        }
    }

    #[test]
    fn swarm_produces_consistent_pattern() {
        let templates = vec![
            dummy_template(InstrumentClass::Kick, 0.95),
            dummy_template(InstrumentClass::Hihat, 0.5),
        ];
        let mut sw = InstrumentSwarm::new(templates, CrossInfluence::defaults(), 42);
        let amps = sw.run_bars(4);
        assert_eq!(amps.len(), 64);
        let kick_count = amps.iter().filter(|a| a[0] > 0.0).count();
        assert!(kick_count > 8, "kick should fire often, got {kick_count}");
    }

    #[test]
    fn cross_influence_kick_boosts_bass() {
        let mut events = Vec::new();
        // Pattern: kick at even steps, bass at odd steps right after (causal)
        for t in 0..200 {
            if t % 2 == 0 {
                events.push(InstrumentEvent { step: t, bar_pos: t % 16, spectrum: [0.0; N_BANDS], strength: 0.5, class: InstrumentClass::Kick });
            } else {
                events.push(InstrumentEvent { step: t, bar_pos: t % 16, spectrum: [0.0; N_BANDS], strength: 0.5, class: InstrumentClass::Bass });
            }
        }
        let infl = learn_cross_influence(&events);
        let kick_idx = idx(InstrumentClass::Kick);
        let bass_idx = idx(InstrumentClass::Bass);
        // P(bass | kick_prev) should be much higher than baseline → positive log-odds shift
        assert!(infl.m[kick_idx][bass_idx] > 0.5,
            "kick→bass influence should be strongly positive, got {:.3}",
            infl.m[kick_idx][bass_idx]);
    }

    #[test]
    fn swarm_silent_with_zero_template() {
        let mut bar = [0.0f32; 16];
        bar.fill(0.001); // very low density
        let tmpl = InstrumentTemplate {
            class: InstrumentClass::Kick,
            mean_spectrum: [0.0; N_BANDS],
            bar_pattern: bar,
            mean_strength: 0.5,
            n_examples: 1,
        };
        let mut sw = InstrumentSwarm::new(vec![tmpl], CrossInfluence::defaults(), 1);
        let amps = sw.run_bars(2);
        let fired = amps.iter().filter(|a| a[0] > 0.0).count();
        assert!(fired < 5, "low-density agent should rarely fire, got {fired}");
    }
}
