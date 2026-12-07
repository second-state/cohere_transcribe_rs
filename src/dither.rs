//! Deterministic dither, bit-compatible with the reference feature extractor.
//!
//! The reference adds `dither * torch.randn(n)` to the waveform, drawing from
//! a `torch.Generator` seeded with the number of samples. The noise is far
//! below the signal, but it decides the value of near-silent mel bins, so a
//! different noise sequence gives slightly different features — enough to
//! flip a close decoding decision now and then. This module reproduces
//! PyTorch's CPU sampler (MT19937 + its batched Box-Muller transform) so the
//! features match the reference.

/// MT19937, as `std::mt19937` / PyTorch's `at::mt19937`.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn refill(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut next = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                next ^= 0x9908_b0df;
            }
            self.state[i] = next;
        }
        self.index = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.refill();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Uniform f32 in [0, 1) from the low 24 bits of one draw.
    fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform f64 in [0, 1) from the low 53 bits of two draws.
    fn uniform_f64(&mut self) -> f64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (((hi << 32) | lo) & ((1u64 << 53) - 1)) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Box-Muller over 16 uniforms in place: the first eight give the radius,
/// the last eight the angle.
fn normal_fill_16(data: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0 - data[j];
        let u2 = data[j + 8];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        data[j] = radius * theta.cos();
        data[j + 8] = radius * theta.sin();
    }
}

/// `torch.randn(n, generator=torch.Generator().manual_seed(seed))` as f32.
pub fn torch_randn(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Mt19937::new(seed as u32);
    if n < 16 {
        // Short tensors are sampled one value at a time in double precision,
        // each Box-Muller pair yielding two values.
        let mut out = Vec::with_capacity(n);
        let mut cached: Option<f64> = None;
        for _ in 0..n {
            if let Some(value) = cached.take() {
                out.push(value as f32);
                continue;
            }
            let u1 = rng.uniform_f64();
            let u2 = rng.uniform_f64();
            let radius = (-2.0 * (-u2).ln_1p()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u1;
            cached = Some(radius * theta.sin());
            out.push((radius * theta.cos()) as f32);
        }
        return out;
    }

    let mut data: Vec<f32> = (0..n).map(|_| rng.uniform_f32()).collect();
    for block in data.chunks_exact_mut(16) {
        normal_fill_16(block);
    }
    if n % 16 != 0 {
        // The last 16 values are redrawn so the tail is a full block.
        let tail = &mut data[n - 16..];
        for v in tail.iter_mut() {
            *v = rng.uniform_f32();
        }
        normal_fill_16(tail);
    }
    data
}

/// Add the reference's deterministic dither to a chunk of audio.
pub fn add_dither(samples: &[f32], dither: f32) -> Vec<f32> {
    if dither <= 0.0 {
        return samples.to_vec();
    }
    let noise = torch_randn(samples.len() as u64, samples.len());
    samples
        .iter()
        .zip(&noise)
        .map(|(&s, &n)| s + dither * n)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f32], want: &[f32]) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
        }
    }

    // Expected values are from PyTorch 2.10:
    //   g = torch.Generator(); g.manual_seed(n); torch.randn(n, generator=g)
    #[test]
    fn matches_torch_randn_for_whole_blocks() {
        let x = torch_randn(32, 32);
        assert_close(&x[..3], &[-1.741_562_7, -0.363_503_3, 0.980_327_5]);
        assert_close(&x[29..], &[-1.816_618_4, 0.775_994_1, -0.670_710_0]);
    }

    #[test]
    fn matches_torch_randn_with_a_partial_last_block() {
        let x = torch_randn(37, 37);
        assert_close(&x[..3], &[-0.093_847_5, -0.495_990_7, 0.962_138_4]);
        assert_close(&x[34..], &[0.808_045_4, 2.526_301_6, 2.527_747_4]);
    }

    #[test]
    fn matches_torch_randn_for_short_tensors() {
        let x = torch_randn(10, 10);
        assert_close(&x[..3], &[-0.601_392_8, -1.012_209_8, -0.302_269_3]);
        assert_close(&x[7..], &[-0.958_171_2, -1.192_046_5, 1.904_995_6]);
    }
}
