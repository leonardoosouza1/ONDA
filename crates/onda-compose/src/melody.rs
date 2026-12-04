//! Melody generation — Markov walk on scale degrees, biased toward chord tones.
//!
//! Simple model: at each melodic step, pick next degree from a distribution
//! that favours (1) chord tones of the current chord, (2) stepwise motion
//! over leaps, (3) the tonic as a resting point. No ML; just musical priors
//! that every composer internalizes.

use crate::harmony::{Scale};
use crate::rng::Rng;

#[derive(Debug, Clone)]
pub struct MelodyNote {
    /// 16th-step position in the full loop.
    pub step: usize,
    /// Length in 16th steps.
    pub length: usize,
    /// MIDI note.
    pub midi: i32,
    /// Velocity 0..1.
    pub velocity: f32,
}

/// Generate a melody across `total_steps` (16th-notes), using one chord per
/// `steps_per_chord` steps. The chord for bar `b` is `chord_degrees[b]`.
///
/// `density` in [0,1] controls how often notes appear (1.0 = every 16th).
/// `octave` sets the melody range (0 ≈ C4-C5).
pub fn generate_melody(
    scale: Scale,
    chord_degrees: &[i32],
    steps_per_chord: usize,
    total_steps: usize,
    density: f32,
    octave: i32,
    rng: &mut Rng,
) -> Vec<MelodyNote> {
    let mut notes = Vec::new();
    if total_steps == 0 || chord_degrees.is_empty() {
        return notes;
    }

    // Current scale degree (start on tonic).
    let mut cur_degree: i32 = 0;
    let mut step = 0;

    while step < total_steps {
        // Decide whether to place a note here.
        let place = rng.chance(density);
        if !place {
            step += 1;
            continue;
        }

        // Current chord degree determines which notes are "safe" (chord tones).
        let bar = (step / steps_per_chord).min(chord_degrees.len() - 1);
        let chord_root = chord_degrees[bar];
        let chord_tones = [chord_root, chord_root + 2, chord_root + 4]; // triad

        // Weighted next-degree distribution: prefer stepwise motion & chord tones.
        let candidates: Vec<i32> = (-2..=5).collect(); // within ±2 & up to +5 steps
        let weights: Vec<f32> = candidates
            .iter()
            .map(|&d| {
                let target = cur_degree + d;
                let dist = d.abs() as f32;
                // Base: prefer step (distance 1 or 2) — Gaussian-ish.
                let step_bias = (-(dist * dist) / 4.0).exp();
                // Chord-tone bonus.
                let modded = ((target % 7) + 7) % 7;
                let chord_bonus = if chord_tones.iter().any(|&c| ((c % 7) + 7) % 7 == modded) {
                    1.5
                } else {
                    0.6
                };
                // Mild pull toward tonic (degree 0).
                let tonic_bonus = if modded == 0 { 1.2 } else { 1.0 };
                step_bias * chord_bonus * tonic_bonus
            })
            .collect();

        let idx = rng.pick_weighted(&weights);
        cur_degree = cur_degree + candidates[idx];

        // Note length: favor 2 or 4 sixteenths, occasional 1 or 8.
        let length = {
            let r = rng.next_f32();
            if r < 0.5 { 2 } else if r < 0.85 { 4 } else if r < 0.95 { 1 } else { 8 }
        };
        let length = length.min(total_steps - step);

        let velocity = 0.6 + rng.next_f32() * 0.3;
        let midi = scale.degree_to_midi(cur_degree, octave);
        notes.push(MelodyNote {
            step,
            length,
            midi,
            velocity,
        });
        step += length;
    }
    notes
}

/// A reusable motif: a sequence of (pitch-offset-from-chord-root, rhythm).
/// Pitch offsets are *scale-degree offsets* — the motif "1, 3, 5, 3" means
/// "chord root, chord 3rd, chord 5th, chord 3rd" regardless of which chord
/// we're on. This is how a melody keeps its shape across chord changes.
#[derive(Debug, Clone)]
pub struct Motif {
    /// Scale-degree offsets (0 = chord root, 2 = 3rd, 4 = 5th, etc).
    pub pitches: Vec<i32>,
    /// Length of each note in 16th steps.
    pub lengths: Vec<usize>,
    /// Per-note rest *after* the note (in 16ths). 0 = no gap.
    pub rests: Vec<usize>,
}

impl Motif {
    /// Total 16th steps this motif consumes (sum of lengths + rests).
    pub fn steps(&self) -> usize {
        self.lengths.iter().sum::<usize>() + self.rests.iter().sum::<usize>()
    }
}

/// Pick a motif shape that fills `target_steps` sixteenth-notes. We sample
/// from a small library of classic hand-made phrases, then trim/pad to fit.
pub fn generate_motif(rng: &mut Rng, target_steps: usize) -> Motif {
    // Four hand-made templates (2 bars = 32 steps each). Each one is a
    // question-answer pair: first half rises, second half resolves.
    let templates: [(&[i32], &[usize], &[usize]); 4] = [
        // "call-response": root → 5th → 3rd, then 2nd → root.
        (&[0, 4, 2, 1, 0], &[4, 4, 4, 4, 8], &[0, 0, 0, 0, 8]),
        // "arpeggio climb": 1 3 5 7, rest, resolve down.
        (&[0, 2, 4, 6, 4, 2, 0], &[2, 2, 2, 2, 2, 2, 4], &[0, 0, 0, 4, 0, 0, 8]),
        // "dotted hook": long root, short 5 5 3, held 2 resolves to 1.
        (&[0, 4, 4, 2, 1, 0], &[6, 2, 2, 4, 4, 8], &[0, 0, 0, 0, 0, 6]),
        // "syncopated stab": rest-start, root, up to 5, skip, resolve.
        (&[0, 4, 3, 0, -1, 0], &[2, 2, 2, 4, 4, 8], &[2, 2, 2, 0, 0, 6]),
    ];
    let (p, l, r) = templates[rng.range(templates.len())];
    let mut m = Motif {
        pitches: p.to_vec(),
        lengths: l.to_vec(),
        rests: r.to_vec(),
    };
    // Scale the motif's total length to target by proportional trim.
    let current = m.steps();
    if current > target_steps {
        // Trim the last rest, then last note length, then drop last notes.
        while m.steps() > target_steps && !m.rests.is_empty() {
            let i = m.rests.len() - 1;
            if m.rests[i] > 0 {
                m.rests[i] -= 1;
            } else if m.lengths[i] > 1 {
                m.lengths[i] -= 1;
            } else {
                m.pitches.pop();
                m.lengths.pop();
                m.rests.pop();
            }
        }
    } else if current < target_steps {
        // Pad the final rest so the motif breathes before the next chord.
        let i = m.rests.len() - 1;
        m.rests[i] += target_steps - current;
    }
    m
}

/// Vary a motif slightly — invert contour, transpose up a step, or remove
/// one note. Lightly. Probability-gated; may return the motif unchanged.
pub fn vary_motif(motif: &Motif, rng: &mut Rng) -> Motif {
    let mut m = motif.clone();
    let r = rng.next_f32();
    if r < 0.35 {
        // Transpose up one scale step — gives a "answer" feel.
        for p in m.pitches.iter_mut() {
            *p += 1;
        }
    } else if r < 0.55 {
        // Invert contour around the first note (mirror melody).
        let first = m.pitches[0];
        for p in m.pitches.iter_mut() {
            *p = 2 * first - *p;
        }
    } else if r < 0.7 && m.pitches.len() > 3 {
        // Skip one interior note: merge its length into a rest.
        let i = 1 + rng.range(m.pitches.len() - 2);
        let absorbed = m.lengths[i] + m.rests[i];
        m.pitches.remove(i);
        m.lengths.remove(i);
        m.rests.remove(i);
        // Grow previous note's trailing rest to keep total steps constant.
        let prev = i - 1;
        m.rests[prev] += absorbed;
    }
    // Otherwise: unchanged (repeat literally for memorability).
    m
}

/// Generate a melody by choosing a motif and replaying it (with occasional
/// variation) across the chord progression. Each chord gets one motif
/// iteration transposed to its root. This is what the user actually means
/// by "melodia com nexo".
pub fn generate_phrased_melody(
    scale: Scale,
    chord_degrees: &[i32],
    steps_per_chord: usize,
    octave: i32,
    rng: &mut Rng,
) -> Vec<MelodyNote> {
    let mut notes = Vec::new();
    if chord_degrees.is_empty() || steps_per_chord == 0 {
        return notes;
    }
    // One motif per 2-chord span. The motif is generated once and reused
    // (possibly varied) — that repetition is what makes a melody catchy.
    let base_motif = generate_motif(rng, steps_per_chord);
    let alt_motif = vary_motif(&base_motif, rng);

    for (i, &chord_root_deg) in chord_degrees.iter().enumerate() {
        // Alternate base / varied every 2 chords so there's a call-and-response.
        let motif = if i % 4 < 2 { &base_motif } else { &alt_motif };
        let bar_step0 = i * steps_per_chord;
        let mut cursor = 0usize;
        for k in 0..motif.pitches.len() {
            if cursor >= steps_per_chord {
                break;
            }
            let scale_degree = chord_root_deg + motif.pitches[k];
            let midi = scale.degree_to_midi(scale_degree, octave);
            let length = motif.lengths[k].max(1).min(steps_per_chord - cursor);
            // Slight velocity shape: first note strongest, interior medium, tail a touch quieter.
            let v = if k == 0 {
                0.85
            } else if k + 1 == motif.pitches.len() {
                0.65
            } else {
                0.72
            };
            notes.push(MelodyNote {
                step: bar_step0 + cursor,
                length,
                midi,
                velocity: v,
            });
            cursor += length + motif.rests[k];
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmony::{Key, Mode};

    #[test]
    fn melody_notes_stay_in_scale() {
        let scale = Scale::new(Key::A, Mode::Minor);
        let chords = vec![0, 5, 2, 6, 0, 5, 2, 6];
        let mut rng = Rng::new(42);
        let melody = generate_melody(scale, &chords, 16, 128, 0.5, 0, &mut rng);
        let intervals = scale.mode.intervals();
        let root = 60 + scale.key as i32;
        for n in &melody {
            // Every melody note should be some scale degree at some octave.
            let pc = ((n.midi - root) % 12 + 12) % 12;
            assert!(
                intervals.contains(&pc),
                "melody note {:?} (pc={}) not in scale intervals {:?}",
                n,
                pc,
                intervals
            );
        }
    }

    #[test]
    fn melody_notes_are_monotonically_sequenced() {
        let scale = Scale::new(Key::A, Mode::Minor);
        let chords = vec![0, 5, 2, 6];
        let mut rng = Rng::new(1);
        let melody = generate_melody(scale, &chords, 16, 64, 0.5, 0, &mut rng);
        for w in melody.windows(2) {
            assert!(w[0].step + w[0].length <= w[1].step + 1);
        }
    }
}
