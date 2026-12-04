//! Song arrangement: break a composition into sections with different voice
//! masks and intensity. This is what turns "16 bars of everything at once"
//! into something that feels like a song — intro, build, drop, break, return.
//!
//! Every section says: which voices play, how hard, and whether this bar
//! ends a section (→ potential fill/transition).

#[derive(Debug, Clone, Copy)]
pub struct VoiceMask {
    pub kick: bool,
    pub snare: bool,
    pub hat: bool,
    pub bass: bool,
    pub pad: bool,
    pub lead: bool,
}

impl VoiceMask {
    pub const ALL: Self = Self {
        kick: true,
        snare: true,
        hat: true,
        bass: true,
        pad: true,
        lead: true,
    };
    pub const NONE: Self = Self {
        kick: false,
        snare: false,
        hat: false,
        bass: false,
        pad: false,
        lead: false,
    };
}

#[derive(Debug, Clone)]
pub struct Section {
    pub name: &'static str,
    pub start_bar: usize,
    pub len_bars: usize,
    pub voices: VoiceMask,
    /// 0..1 — scales velocities + melody density within the section.
    pub intensity: f32,
    /// If true, the last bar of this section gets a snare fill/transition.
    pub fill_on_last_bar: bool,
}

impl Section {
    pub fn contains_bar(&self, bar: usize) -> bool {
        bar >= self.start_bar && bar < self.start_bar + self.len_bars
    }
    pub fn is_last_bar(&self, bar: usize) -> bool {
        self.fill_on_last_bar && bar == self.start_bar + self.len_bars - 1
    }
}

/// Plan an arrangement for `total_bars`. Scales proportionally so a 16-bar
/// request and a 32-bar request both get a real song shape.
///
/// Template (fractions of total):
///   0.00-0.12  intro       — pad only
///   0.12-0.25  build       — + bass
///   0.25-0.50  drop A      — full kit + bass + melody
///   0.50-0.63  break       — drums out, pad + lead hold the space
///   0.63-0.88  drop B      — full + higher intensity
///   0.88-1.00  outro       — drums thin out, pad tail
pub fn default_arrangement(total_bars: u32) -> Vec<Section> {
    let b = total_bars as f32;
    let at = |frac: f32| (frac * b).round() as usize;
    // Clamp so sections never overlap and always cover every bar.
    let mut marks = [
        at(0.0),
        at(0.125),
        at(0.25),
        at(0.5),
        at(0.625),
        at(0.875),
        total_bars as usize,
    ];
    // Ensure strictly-increasing marks (merges adjacent if bars is tiny).
    for i in 1..marks.len() {
        if marks[i] <= marks[i - 1] {
            marks[i] = marks[i - 1] + 1;
        }
    }
    marks[marks.len() - 1] = marks[marks.len() - 1].max(total_bars as usize);

    let mk = |name, start: usize, end: usize, voices, intensity, fill| Section {
        name,
        start_bar: start,
        len_bars: end.saturating_sub(start).max(1),
        voices,
        intensity,
        fill_on_last_bar: fill,
    };

    let mut out = vec![
        mk(
            "intro",
            marks[0],
            marks[1],
            VoiceMask {
                pad: true,
                ..VoiceMask::NONE
            },
            0.55,
            false,
        ),
        mk(
            "build",
            marks[1],
            marks[2],
            VoiceMask {
                pad: true,
                bass: true,
                hat: true,
                ..VoiceMask::NONE
            },
            0.7,
            true,
        ),
        mk(
            "drop_a",
            marks[2],
            marks[3],
            VoiceMask::ALL,
            0.9,
            true,
        ),
        mk(
            "break",
            marks[3],
            marks[4],
            VoiceMask {
                pad: true,
                lead: true,
                bass: true,
                ..VoiceMask::NONE
            },
            0.65,
            true,
        ),
        mk(
            "drop_b",
            marks[4],
            marks[5],
            VoiceMask::ALL,
            1.0,
            true,
        ),
        mk(
            "outro",
            marks[5],
            marks[6],
            VoiceMask {
                pad: true,
                lead: true,
                hat: true,
                ..VoiceMask::NONE
            },
            0.5,
            false,
        ),
    ];
    // Drop any zero-length sections that collapsed under very short requests.
    out.retain(|s| s.len_bars > 0);
    out
}

/// For a given bar, find which section contains it (linear scan — sections
/// are at most ~6).
pub fn section_for_bar(sections: &[Section], bar: usize) -> Option<&Section> {
    sections.iter().find(|s| s.contains_bar(bar))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrangement_covers_every_bar() {
        let sections = default_arrangement(16);
        for bar in 0..16 {
            assert!(
                section_for_bar(&sections, bar).is_some(),
                "bar {bar} uncovered"
            );
        }
    }

    #[test]
    fn arrangement_scales_to_short_songs() {
        let sections = default_arrangement(4);
        assert!(!sections.is_empty());
        let total: usize = sections.iter().map(|s| s.len_bars).sum();
        assert!(total >= 4);
    }

    #[test]
    fn drop_a_has_all_voices() {
        let sections = default_arrangement(16);
        let drop = sections.iter().find(|s| s.name == "drop_a").unwrap();
        assert!(drop.voices.kick && drop.voices.snare && drop.voices.lead);
    }

    #[test]
    fn break_has_no_drums() {
        let sections = default_arrangement(32);
        let br = sections.iter().find(|s| s.name == "break").unwrap();
        assert!(!br.voices.kick && !br.voices.snare);
    }
}
