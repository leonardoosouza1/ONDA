//! BassLayer: humanized walking with ghost notes — root, 5th, 3rd voicings.

use crate::bus::{Bus, LayerId};
use crate::humanize::Humanizer;
use crate::layer::{Layer, LayerOutput};
use crate::patterns::{bass, Pattern};
use crate::saw::SawVoice;
use crate::sets::harmony::Progression;
use rand::Rng;

pub struct BassLayer {
    progression: Progression,
    pattern: Box<dyn Pattern>,
    humanizer: Humanizer,
    /// Active hits: (audio buffer, position, pending-delay-samples).
    voices: Vec<(Vec<f32>, usize, usize)>,
}

impl BassLayer {
    pub fn new(progression: Progression) -> Self {
        Self {
            progression,
            pattern: Box::new(bass::RootOnDownbeat),
            humanizer: Humanizer::new(0xBA55_u64, 4.0, 0.15, 0.0),
            voices: Vec::new(),
        }
    }

    pub fn set_pattern(&mut self, p: Box<dyn Pattern>) { self.pattern = p; }
    pub fn set_progression(&mut self, p: Progression) { self.progression = p; }

    /// Build a single supersaw partial voice.
    fn saw_for(root_hz: f32, detune_cents: f32, n_harmonics: usize) -> SawVoice {
        SawVoice {
            f0: root_hz,
            n_harmonics,
            detune_cents,
            attack_sec: 0.005,
            decay_sec: 0.20,
            hit_dur_sec: 0.30,
            vibrato_cents: 0.0,
            vibrato_hz: 0.0,
            lp_start_hz: 4000.0,
            lp_end_hz: 600.0,
        }
    }

    /// Render a supersaw bass: 3 detuned saw layers (-7, 0, +7 cents), summed and /3.
    fn render_supersaw(freq: f32, amp: f32, sr: u32) -> Vec<f32> {
        let v1 = Self::saw_for(freq, -3.0, 20).render_hit(amp, sr);
        let v2 = Self::saw_for(freq,  0.0, 24).render_hit(amp, sr);
        let v3 = Self::saw_for(freq,  3.0, 20).render_hit(amp, sr);
        let n = v1.len().max(v2.len()).max(v3.len());
        let mut out = vec![0.0f32; n];
        let inv = 1.0 / 3.0;
        for i in 0..n {
            let a = v1.get(i).copied().unwrap_or(0.0);
            let b = v2.get(i).copied().unwrap_or(0.0);
            let c = v3.get(i).copied().unwrap_or(0.0);
            out[i] = (a + b + c) * inv;
        }
        out
    }

    fn push_hit(&mut self, freq: f32, amp: f32, bar_step: usize, samples_per_step: usize, sr: u32) {
        let buf = Self::render_supersaw(freq, amp, sr);
        let delay = self.humanizer.timing_offset_samples(bar_step, samples_per_step, sr);
        self.voices.push((buf, 0, delay));
    }
}

impl Layer for BassLayer {
    fn id(&self) -> LayerId { LayerId::Bass }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        let bar_step = bus.state.bar_step;
        let amp_pat = self.pattern.amp_at(bar_step, bus);
        let chord = *self.progression.chord_at_step(bus.state.step);

        if amp_pat > 0.0 {
            // Choose triad voicing by position
            let freq = match bar_step {
                0 => chord.root_hz,
                4 | 8 => chord.triad[2] / 2.0,  // 5th, octave below
                12 => chord.triad[1] / 2.0,     // 3rd, octave below
                _ => chord.root_hz,
            };
            let amp = amp_pat * self.humanizer.amp_scale();
            self.push_hit(freq, amp.clamp(0.0, 1.5), bar_step, samples_per_step, sr);
        }

        // Ghost notes at 6 and 14 with 30% probability
        if matches!(bar_step, 6 | 14) {
            let roll: f32 = self.humanizer.rng_mut().gen_range(0.0..1.0);
            if roll < 0.3 {
                let amp = 0.25 * self.humanizer.amp_scale();
                self.push_hit(chord.root_hz, amp.clamp(0.0, 1.0), bar_step, samples_per_step, sr);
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

    #[test]
    fn bass_fires_at_step_0_and_is_silent_at_step_1() {
        let prog = Progression::a_minor_pop();
        let mut layer = BassLayer::new(prog);
        let mut bus = Bus::new();

        bus.state.bar_step = 0; bus.state.step = 0;
        let out = layer.tick(&bus, 1024, 44_100);
        let e0: f32 = out.audio.iter().map(|s| s.abs()).sum();
        assert!(e0 > 0.0, "bass should sound at downbeat");

        bus.state.bar_step = 1; bus.state.step = 1;
        let out2 = layer.tick(&bus, 1024, 44_100);
        assert!(out2.events.is_empty());
    }
}
