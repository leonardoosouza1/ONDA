//! Tiny k-means clustering — used to learn a small set of representative
//! 16-step rhythm patterns from the dataset.
//!
//! No external ML deps. Cosine-similarity assignment (rhythm vectors are
//! L2-normalized so dot-product = cosine). k-means++ init for stability.

use crate::extract::TrackFeatures;

#[derive(Debug, Clone)]
pub struct KMeansResult {
    pub centroids: Vec<Vec<f32>>,
    pub assignments: Vec<usize>,
    /// Fraction of points in each cluster.
    pub weights: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn l2_renorm(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

/// xorshift64 — deterministic seeded RNG (duplicate of onda-compose to avoid
/// pulling that crate into onda-train's dependency graph for one struct).
fn rand_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn rand_f32(state: &mut u64) -> f32 {
    (rand_u64(state) >> 40) as f32 / (1u64 << 24) as f32
}

/// k-means on a set of fixed-length, L2-normalized vectors. Maximises
/// dot-product (= cosine since vectors are unit-norm).
pub fn kmeans_cluster(points: &[Vec<f32>], k: usize, seed: u64) -> KMeansResult {
    let n = points.len();
    if n == 0 || k == 0 {
        return KMeansResult {
            centroids: Vec::new(),
            assignments: Vec::new(),
            weights: Vec::new(),
        };
    }
    let k = k.min(n);
    let dim = points[0].len();
    let mut state = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };

    // k-means++ init.
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let first_idx = (rand_u64(&mut state) as usize) % n;
    centroids.push(points[first_idx].clone());
    while centroids.len() < k {
        // For each point: squared distance to nearest centroid. With
        // unit vectors, distance² = 2 - 2*max(dot).
        let mut dists = vec![0.0f32; n];
        for (i, p) in points.iter().enumerate() {
            let best = centroids
                .iter()
                .map(|c| dot(p, c))
                .fold(-1.0f32, f32::max);
            dists[i] = (2.0 - 2.0 * best).max(0.0);
        }
        let total: f32 = dists.iter().sum();
        if total <= 0.0 {
            break;
        }
        let mut t = rand_f32(&mut state) * total;
        let mut chosen = n - 1;
        for (i, &d) in dists.iter().enumerate() {
            t -= d;
            if t <= 0.0 {
                chosen = i;
                break;
            }
        }
        centroids.push(points[chosen].clone());
    }

    // Lloyd iterations.
    let mut assignments = vec![0usize; n];
    for _iter in 0..40 {
        let mut changed = false;
        for (i, p) in points.iter().enumerate() {
            let mut best_j = 0;
            let mut best_d = -f32::INFINITY;
            for (j, c) in centroids.iter().enumerate() {
                let d = dot(p, c);
                if d > best_d {
                    best_d = d;
                    best_j = j;
                }
            }
            if assignments[i] != best_j {
                changed = true;
                assignments[i] = best_j;
            }
        }
        // Recompute centroids.
        let mut new_cen = vec![vec![0.0f32; dim]; centroids.len()];
        let mut counts = vec![0u32; centroids.len()];
        for (i, p) in points.iter().enumerate() {
            let j = assignments[i];
            for d in 0..dim {
                new_cen[j][d] += p[d];
            }
            counts[j] += 1;
        }
        for j in 0..centroids.len() {
            if counts[j] > 0 {
                l2_renorm(&mut new_cen[j]);
                centroids[j] = new_cen[j].clone();
            }
        }
        if !changed {
            break;
        }
    }

    let mut counts = vec![0u32; centroids.len()];
    for &a in &assignments {
        counts[a] += 1;
    }
    let total_f = n as f32;
    let weights: Vec<f32> = counts.iter().map(|&c| c as f32 / total_f).collect();

    KMeansResult {
        centroids,
        assignments,
        weights,
    }
}

/// Convenience: cluster the `rhythm_vec` across all tracks.
pub fn cluster_rhythms(tracks: &[TrackFeatures], k: usize, seed: u64) -> KMeansResult {
    let points: Vec<Vec<f32>> = tracks.iter().map(|t| t.rhythm_vec.clone()).collect();
    kmeans_cluster(&points, k, seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_two_clusters() {
        // Two tight clusters in 4D: [1,0,0,0] and [0,0,0,1].
        let mut pts = Vec::new();
        for _ in 0..10 {
            pts.push(vec![1.0, 0.01, 0.0, 0.0]);
        }
        for _ in 0..10 {
            pts.push(vec![0.0, 0.0, 0.01, 1.0]);
        }
        // Normalize.
        for p in pts.iter_mut() {
            l2_renorm(p);
        }
        let res = kmeans_cluster(&pts, 2, 1);
        // First 10 assigned to one cluster, second 10 to another.
        let a = res.assignments[0];
        let b = res.assignments[10];
        assert_ne!(a, b);
        for i in 0..10 {
            assert_eq!(res.assignments[i], a);
        }
        for i in 10..20 {
            assert_eq!(res.assignments[i], b);
        }
    }
}
