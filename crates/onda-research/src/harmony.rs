//! Chord progressions — the harmonic backbone of the arrangement.
//!
//! A static root frequency = drone, no matter how good the rhythm is.
//! Music needs MOVEMENT through harmony: chords that change establish
//! tension and release, the foundation of "danceable" feel in EDM/pop.
//!
//! Each Chord defines:
//!   - `root_hz`: the bass note (one octave below the triad)
//!   - `triad`: three frequencies for the pad voice (root, third, fifth)
//!
//! Just intonation ratios:
//!   Minor triad: 1, 6/5, 3/2  (e.g. A-C-E)
//!   Major triad: 1, 5/4, 3/2  (e.g. C-E-G)

#[derive(Debug, Clone, Copy)]
pub struct Chord {
    pub root_hz: f32,
    pub triad: [f32; 3],
    pub name: &'static str,
}

#[derive(Debug, Clone)]
pub struct Progression {
    pub chords: Vec<Chord>,
    pub bars_per_chord: usize,
    pub name: &'static str,
}

impl Progression {
    /// i - VI - III - VII in A minor — the most common EDM/pop progression.
    /// Am → F → C → G. Often called "the four chords of pop music".
    /// Two bars per chord = 32 16th-notes per chord at 4/4.
    pub fn a_minor_pop() -> Self {
        Self {
            name: "Am-F-C-G (i-VI-III-VII)",
            bars_per_chord: 2,
            chords: vec![
                Chord { root_hz: 110.0, triad: [220.0, 264.0, 330.0], name: "Am" },
                Chord { root_hz:  87.3, triad: [175.0, 220.0, 264.0], name: "F"  },
                Chord { root_hz: 130.8, triad: [264.0, 330.0, 392.0], name: "C"  },
                Chord { root_hz:  98.0, triad: [196.0, 247.0, 294.0], name: "G"  },
            ],
        }
    }

    /// Deep house staple: i - VII - VI - VII (Am - G - F - G).
    /// Stays in minor mood, rocks back and forth — hypnotic.
    pub fn deep_house_minor() -> Self {
        Self {
            name: "Am-G-F-G (deep house)",
            bars_per_chord: 2,
            chords: vec![
                Chord { root_hz: 110.0, triad: [220.0, 264.0, 330.0], name: "Am" },
                Chord { root_hz:  98.0, triad: [196.0, 247.0, 294.0], name: "G"  },
                Chord { root_hz:  87.3, triad: [175.0, 220.0, 264.0], name: "F"  },
                Chord { root_hz:  98.0, triad: [196.0, 247.0, 294.0], name: "G"  },
            ],
        }
    }

    /// Dorian techno vibe: i - bVII (Am - G), 4 bars each.
    /// Very dark / hypnotic, common in techno.
    pub fn techno_dorian() -> Self {
        Self {
            name: "Am-G (dorian techno)",
            bars_per_chord: 4,
            chords: vec![
                Chord { root_hz: 110.0, triad: [220.0, 264.0, 330.0], name: "Am" },
                Chord { root_hz:  98.0, triad: [196.0, 247.0, 294.0], name: "G"  },
            ],
        }
    }

    pub fn by_name(name: &str) -> Self {
        match name {
            "deep_house" => Self::deep_house_minor(),
            "techno"     => Self::techno_dorian(),
            _            => Self::a_minor_pop(),
        }
    }

    /// Which chord plays at a given 16th-note step.
    pub fn chord_at_step(&self, step: usize) -> &Chord {
        let bar = step / 16;
        let idx = (bar / self.bars_per_chord) % self.chords.len();
        &self.chords[idx]
    }

    /// Steps per chord (= bars_per_chord × 16).
    pub fn steps_per_chord(&self) -> usize {
        self.bars_per_chord * 16
    }

    /// Pretty-print which chord plays at each bar across `n_bars`.
    pub fn timeline_string(&self, n_bars: usize) -> String {
        let mut out = String::new();
        for bar in 0..n_bars {
            let idx = (bar / self.bars_per_chord) % self.chords.len();
            out.push_str(self.chords[idx].name);
            if bar + 1 < n_bars { out.push_str(" → "); }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progression_cycles() {
        let p = Progression::a_minor_pop();
        assert_eq!(p.chord_at_step(0).name, "Am");
        assert_eq!(p.chord_at_step(31).name, "Am");      // bar 1, still Am
        assert_eq!(p.chord_at_step(32).name, "F");       // bar 2, F
        assert_eq!(p.chord_at_step(64).name, "C");       // bar 4, C
        assert_eq!(p.chord_at_step(96).name, "G");       // bar 6, G
        assert_eq!(p.chord_at_step(128).name, "Am");     // wraps
    }

    #[test]
    fn triads_have_correct_ratios() {
        let p = Progression::a_minor_pop();
        // Am: minor (1, 6/5, 3/2)
        let am = &p.chords[0];
        assert!((am.triad[1] / am.triad[0] - 6.0/5.0).abs() < 0.01);
        assert!((am.triad[2] / am.triad[0] - 3.0/2.0).abs() < 0.01);
        // F: major (1, 5/4, 3/2)
        let f = &p.chords[1];
        assert!((f.triad[1] / f.triad[0] - 5.0/4.0).abs() < 0.02);
        assert!((f.triad[2] / f.triad[0] - 3.0/2.0).abs() < 0.02);
    }
}
