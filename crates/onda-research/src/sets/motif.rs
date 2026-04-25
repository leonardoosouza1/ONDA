//! Motifs: short phrases as relative scale-degree sequences.

#[derive(Debug, Clone)]
pub struct Motif {
    /// Relative scale degrees (offsets), e.g. [0, 2, 4, 2] = root, 3rd, 5th, 3rd.
    pub degrees: Vec<i32>,
    /// Relative beat positions within a 4-bar phrase (16 steps per bar = 64 total).
    pub onsets: Vec<usize>,
    /// Per-note amp 0..1.
    pub amps: Vec<f32>,
    pub name: &'static str,
}

impl Motif {
    pub fn library() -> Vec<Motif> {
        vec![
            Motif { name: "asc_arp", degrees: vec![0, 2, 4, 6], onsets: vec![0, 8, 16, 24], amps: vec![0.7, 0.6, 0.7, 0.8] },
            Motif { name: "call",    degrees: vec![6, 4, 2, 0], onsets: vec![0, 4, 8, 16], amps: vec![0.9, 0.7, 0.6, 0.7] },
            Motif { name: "pendulum",degrees: vec![4, 0, 4, 2, 4, 0], onsets: vec![0, 4, 8, 12, 16, 24], amps: vec![0.8, 0.5, 0.7, 0.6, 0.8, 0.5] },
            Motif { name: "long_short", degrees: vec![0, 4, 2], onsets: vec![0, 16, 24], amps: vec![0.8, 0.7, 0.6] },
            Motif { name: "question", degrees: vec![0, 2, 4, 5], onsets: vec![0, 6, 12, 20], amps: vec![0.6, 0.7, 0.8, 0.9] },
            Motif { name: "answer",   degrees: vec![5, 4, 2, 0], onsets: vec![0, 8, 16, 24], amps: vec![0.8, 0.7, 0.6, 0.7] },
            Motif { name: "sparse",   degrees: vec![0, 4], onsets: vec![0, 32], amps: vec![0.7, 0.8] },
            Motif { name: "stabs",    degrees: vec![4, 4, 6, 4], onsets: vec![3, 11, 19, 27], amps: vec![0.7, 0.6, 0.9, 0.7] },
        ]
    }

    /// Transpose all degrees by `n`.
    pub fn transposed(&self, n: i32) -> Motif {
        Motif {
            degrees: self.degrees.iter().map(|d| d + n).collect(),
            onsets: self.onsets.clone(),
            amps: self.amps.clone(),
            name: self.name,
        }
    }

    /// Invert around degree 4 (mid).
    pub fn inverted(&self) -> Motif {
        Motif {
            degrees: self.degrees.iter().map(|d| 8 - d).collect(),
            onsets: self.onsets.clone(),
            amps: self.amps.clone(),
            name: self.name,
        }
    }

    /// Reverse onsets and degrees.
    pub fn retrograded(&self) -> Motif {
        let max_onset = *self.onsets.last().unwrap_or(&0);
        Motif {
            degrees: self.degrees.iter().rev().cloned().collect(),
            onsets: self.onsets.iter().rev().map(|o| max_onset - o).collect(),
            amps: self.amps.iter().rev().cloned().collect(),
            name: self.name,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_has_motifs() {
        let lib = Motif::library();
        assert!(lib.len() >= 6);
    }

    #[test]
    fn transpose_shifts_degrees() {
        let m = &Motif::library()[0];
        let t = m.transposed(2);
        assert_eq!(t.degrees[0], m.degrees[0] + 2);
    }
}
