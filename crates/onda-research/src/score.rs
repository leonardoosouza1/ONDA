//! Score: the form of the song — sequence of sections walked by the Maestro.

use crate::bus::{LayerId, SectionKind};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct Section {
    pub kind: SectionKind,
    pub bars: usize,
    /// (start, end) energy targets — Maestro interpolates linearly across the section.
    pub energy_curve: (f32, f32),
    pub active_layers: HashSet<LayerId>,
}

#[derive(Debug, Clone)]
pub struct Score {
    pub bpm: f32,
    pub sections: Vec<Section>,
}

impl Score {
    pub fn total_bars(&self) -> usize {
        self.sections.iter().map(|s| s.bars).sum()
    }

    /// Returns (section_index, &section) for the given bar.
    /// Panics if bar >= total_bars().
    pub fn section_at_bar(&self, bar: usize) -> (usize, &Section) {
        let mut acc = 0;
        for (i, s) in self.sections.iter().enumerate() {
            if bar < acc + s.bars {
                return (i, s);
            }
            acc += s.bars;
        }
        panic!("bar {} out of range (total {})", bar, self.total_bars());
    }

    /// First bar of section `idx`.
    pub fn section_start_bar(&self, idx: usize) -> usize {
        self.sections.iter().take(idx).map(|s| s.bars).sum()
    }

    /// Default EDM form: Intro 8, Build 8, Drop 16, Breakdown 8, Build 4, Drop 16, Outro 8 = 64.
    pub fn default_edm() -> Self {
        let all: HashSet<LayerId> = [
            LayerId::Drum, LayerId::Bass, LayerId::Pad,
            LayerId::Melody, LayerId::Fx, LayerId::Ambient,
        ].into_iter().collect();
        let pad_amb: HashSet<LayerId> = [LayerId::Pad, LayerId::Ambient].into_iter().collect();
        let build1: HashSet<LayerId> = [
            LayerId::Drum, LayerId::Bass, LayerId::Pad, LayerId::Fx, LayerId::Ambient,
        ].into_iter().collect();
        let melody_pad: HashSet<LayerId> = [
            LayerId::Pad, LayerId::Melody, LayerId::Ambient,
        ].into_iter().collect();

        Self {
            bpm: 128.0,
            sections: vec![
                Section { kind: SectionKind::Intro,     bars: 8,  energy_curve: (0.2, 0.4), active_layers: pad_amb.clone() },
                Section { kind: SectionKind::Build,     bars: 8,  energy_curve: (0.4, 0.9), active_layers: build1.clone() },
                Section { kind: SectionKind::Drop,      bars: 16, energy_curve: (1.0, 1.0), active_layers: all.clone() },
                Section { kind: SectionKind::Breakdown, bars: 8,  energy_curve: (0.4, 0.3), active_layers: melody_pad },
                Section { kind: SectionKind::Build,     bars: 4,  energy_curve: (0.5, 0.95), active_layers: build1 },
                Section { kind: SectionKind::Drop,      bars: 16, energy_curve: (1.0, 1.0), active_layers: all },
                Section { kind: SectionKind::Outro,     bars: 4,  energy_curve: (0.4, 0.0), active_layers: pad_amb },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::SectionKind;

    #[test]
    fn default_edm_form_totals_64_bars() {
        let s = Score::default_edm();
        assert_eq!(s.total_bars(), 64);
    }

    #[test]
    fn section_at_returns_current_section() {
        let s = Score::default_edm();
        let (idx, _) = s.section_at_bar(0);
        assert_eq!(idx, 0);
        let (idx, sec) = s.section_at_bar(8);
        assert_eq!(idx, 1);
        assert_eq!(sec.kind, SectionKind::Build);
    }
}
