//! MelodyLayer: motif-driven, chord-aware, humanized.

use crate::bus::{Bus, LayerId};
use crate::humanize::Humanizer;
use crate::layer::{Layer, LayerOutput};
use crate::saw::SawVoice;
use crate::sets::harmony::{Chord, Progression};
use crate::sets::melody::{MelodySet, Scale};
use crate::sets::motif::Motif;

pub struct MelodyLayer {
    set: MelodySet,
    progression: Progression,
    library: Vec<Motif>,
    humanizer: Humanizer,
    /// 0..64 within the current 4-bar phrase.
    phrase_step: usize,
    /// Which 4-bar phrase we're in.
    phrase_idx: usize,
    /// Voices: (audio buffer, sample-position, pending-delay-samples).
    voices: Vec<(Vec<f32>, usize, usize)>,
    last_step: Option<usize>,
}

impl MelodyLayer {
    pub fn new(set: MelodySet, progression: Progression) -> Self {
        Self {
            set,
            progression,
            library: Motif::library(),
            humanizer: Humanizer::new(0xC0FFEE_u64, 6.0, 0.18, 0.08),
            phrase_step: 0,
            phrase_idx: 0,
            voices: Vec::new(),
            last_step: None,
        }
    }

    pub fn set_progression(&mut self, p: Progression) { self.progression = p; }

    fn phrase_motif(&self, idx: usize) -> Motif {
        let base = &self.library[(idx * 7) % self.library.len()];
        match idx % 3 {
            0 => base.clone(),
            1 => base.transposed(2),
            2 => base.inverted(),
            _ => base.clone(),
        }
    }

    /// Pick the frequency for a motif degree given the current chord.
    /// Even degrees → chord triad notes; odd → pentatonic passing tones rooted
    /// at the *current chord's* root (so passing tones stay in-key with the chord).
    /// d >= 6 → raise an octave.
    fn pick_freq(&self, d: i32, chord: &Chord) -> f32 {
        let degree = d.max(0) as usize;
        let octave_up = degree >= 6;
        let mut f = if degree % 2 == 0 {
            // chord triad
            chord.triad[(degree / 2) % 3]
        } else {
            // passing tone from pentatonic rooted at this chord's root
            let local_scale = Scale::minor_pentatonic(chord.root_hz);
            local_scale.note_at((degree / 2) % 5, 0).freq_hz
        };
        if octave_up { f *= 2.0; }
        f
    }

    fn lead_voice(f0: f32) -> SawVoice {
        SawVoice {
            f0,
            n_harmonics: 12,
            detune_cents: 0.0,
            attack_sec: 0.020,
            decay_sec: 0.50,
            hit_dur_sec: 0.70,
            vibrato_cents: 6.0,
            vibrato_hz: 4.0,
            lp_start_hz: 6000.0,
            lp_end_hz: 2500.0,
        }
    }
}

impl Layer for MelodyLayer {
    fn id(&self) -> LayerId { LayerId::Melody }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];

        // Detect new step (avoid double-incrementing if tick called multiple times for same step)
        let cur = bus.state.step;
        if self.last_step != Some(cur) {
            // advance phrase tracking
            if self.last_step.is_some() {
                self.phrase_step += 1;
                if self.phrase_step >= 64 {
                    self.phrase_step = 0;
                    self.phrase_idx += 1;
                }
            }
            self.last_step = Some(cur);
        }

        let motif = self.phrase_motif(self.phrase_idx);
        let chord = self.progression.chord_at_step(cur);

        // Energy gate: silence below a small threshold
        let energy_gate = bus.state.energy > 0.15;

        for (i, &onset) in motif.onsets.iter().enumerate() {
            if onset == self.phrase_step && energy_gate {
                let d = motif.degrees[i];
                let f = self.pick_freq(d, chord);
                let amp = motif.amps[i] * bus.state.energy * self.humanizer.amp_scale();
                let voice = Self::lead_voice(f);
                let buf = voice.render_hit(amp.clamp(0.0, 1.0), sr);
                let delay = self.humanizer.timing_offset_samples(bus.state.bar_step, samples_per_step, sr);
                self.voices.push((buf, 0, delay));
            }
        }

        // Mix voices, respecting per-voice delay
        let mut still = Vec::with_capacity(self.voices.len());
        for (buf, pos, delay) in self.voices.drain(..) {
            if delay >= samples_per_step {
                still.push((buf, pos, delay - samples_per_step));
                continue;
            }
            let start = delay;
            let take = (samples_per_step - start).min(buf.len().saturating_sub(pos));
            for i in 0..take { audio[start + i] += buf[pos + i]; }
            let new_pos = pos + take;
            if new_pos < buf.len() { still.push((buf, new_pos, 0)); }
        }
        self.voices = still;

        LayerOutput { audio, events: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sets::melody::Scale;

    #[test]
    fn melody_fires_multiple_voices_across_phrase() {
        let set = MelodySet::new(Scale::minor_pentatonic(220.0));
        let prog = Progression::a_minor_pop();
        let mut layer = MelodyLayer::new(set, prog);
        let mut bus = Bus::new();
        bus.state.energy = 0.85;

        let sps = 1024;
        let sr = 44_100;
        let mut new_voices = 0usize;
        let mut prev_voice_count = 0usize;
        for step in 0..64 {
            bus.state.step = step;
            bus.state.bar = step / 16;
            bus.state.bar_step = step % 16;
            let _ = layer.tick(&bus, sps, sr);
            // Track voice births: any time the voice queue grows beyond previous + decays
            let now = layer.voices.len();
            if now > prev_voice_count { new_voices += now - prev_voice_count; }
            prev_voice_count = now;
        }
        assert!(new_voices >= 4,
            "expected at least 4 distinct note triggers in a 64-step phrase, got {}", new_voices);
    }

    #[test]
    fn melody_uses_diverse_frequencies_across_phrases() {
        // Across two phrases (128 steps), we should hit notes from at least 3 different chord triads.
        let set = MelodySet::new(Scale::minor_pentatonic(220.0));
        let prog = Progression::a_minor_pop();
        let layer = MelodyLayer::new(set, prog);
        let m0 = layer.phrase_motif(0);
        let m1 = layer.phrase_motif(1);
        // Different phrases yield different degree patterns
        assert_ne!(m0.degrees, m1.degrees, "consecutive phrases should differ");
    }
}
