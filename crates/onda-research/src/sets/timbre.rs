//! Timbre: synth presets (bass, pad, lead) wrapping the AdditiveVoice etc. from harmonic.rs.

use crate::harmonic::AdditiveVoice;

#[derive(Debug, Clone)]
pub struct TimbreSet {
    pub bass: AdditiveVoice,
    pub pad:  Vec<AdditiveVoice>,
    pub lead: AdditiveVoice,
}

impl TimbreSet {
    /// Build a default timbre set tuned for chord root `root_hz`.
    pub fn default_for_root(root_hz: f32) -> Self {
        Self {
            bass: AdditiveVoice {
                f0: root_hz,
                n_partials: 6,
                brightness: 1.2,
                base_decay: 0.18,
                hit_dur_sec: 0.30,
            },
            // pad voices initialised here will be retuned per chord by PadLayer
            pad: vec![
                AdditiveVoice { f0: root_hz * 2.0, n_partials: 8, brightness: 0.8, base_decay: 1.2, hit_dur_sec: 2.0 },
                AdditiveVoice { f0: root_hz * 2.4, n_partials: 8, brightness: 0.8, base_decay: 1.2, hit_dur_sec: 2.0 },
                AdditiveVoice { f0: root_hz * 3.0, n_partials: 8, brightness: 0.8, base_decay: 1.2, hit_dur_sec: 2.0 },
            ],
            lead: AdditiveVoice {
                f0: root_hz * 4.0,
                n_partials: 6,
                brightness: 1.5,
                base_decay: 0.30,
                hit_dur_sec: 0.40,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timbre_set_renders_a_bass_hit() {
        let t = TimbreSet::default_for_root(110.0);
        let buf = t.bass.render_hit(1.0, 44_100);
        assert!(!buf.is_empty());
        assert!(buf.iter().any(|s| s.abs() > 0.1));
    }
}
