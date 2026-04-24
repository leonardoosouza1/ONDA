//! Bus: shared musical state + event channel.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionKind {
    Intro,
    Verse,
    Build,
    Drop,
    Breakdown,
    Outro,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerId {
    Drum,
    Bass,
    Pad,
    Melody,
    Fx,
    Ambient,
}

impl LayerId {
    pub fn as_str(self) -> &'static str {
        match self {
            LayerId::Drum    => "drum",
            LayerId::Bass    => "bass",
            LayerId::Pad     => "pad",
            LayerId::Melody  => "melody",
            LayerId::Fx      => "fx",
            LayerId::Ambient => "ambient",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MusicalState {
    pub bar: usize,
    pub beat: usize,
    pub step: usize,           // 16th-note global step
    pub bar_step: usize,       // 0..16 within current bar
    pub section: SectionKind,
    pub energy: f32,           // 0..1
    pub tension: f32,          // 0..1
    pub density: f32,          // 0..1
    pub external_energy: f32,  // reserved for mic/MIDI; 0.0 in v1
}

impl Default for MusicalState {
    fn default() -> Self {
        Self {
            bar: 0,
            beat: 0,
            step: 0,
            bar_step: 0,
            section: SectionKind::Intro,
            energy: 0.0,
            tension: 0.0,
            density: 0.0,
            external_energy: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn musical_state_default_is_quiet() {
        let s = MusicalState::default();
        assert_eq!(s.bar, 0);
        assert_eq!(s.step, 0);
        assert_eq!(s.section, SectionKind::Intro);
        assert!((s.energy - 0.0).abs() < 1e-6);
    }

    #[test]
    fn layer_id_roundtrip() {
        let id = LayerId::Drum;
        assert_eq!(id.as_str(), "drum");
    }
}
