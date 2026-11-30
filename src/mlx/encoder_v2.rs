//! MLX Conformer encoder for `cohere_asr_v2` (coscribe) checkpoints —
//! mirrors src/encoder_v2.rs using Array + ops::*.
//!
//! Differences from the original MLX encoder in encoder.rs:
//!   - ConvSubsampling uses SiLU instead of ReLU.
//!   - Norms are bias-free RMSNorm, pre-norm only (+ one final norm).
//!   - Feed-forward is gated: down(silu(gate(x)) * up(x)).
//!   - Self-attention uses rotary positions (RoPE) with per-head RMSNorm on
//!     Q and K; there is no relative-position projection.
//!
//! Convolution layout rules are unchanged (channels-last, weights transposed
//! at load time, NCHW-order flatten after subsampling).

use anyhow::{Context, Result};

use super::array::Array;
use super::ops;
use super::weights::MlxWeights;
use crate::config::V2Config;

// ---------------------------------------------------------------------------
// Weight transposition helpers (PyTorch layout → MLX layout)
// ---------------------------------------------------------------------------

/// PyTorch Conv2d weight: (O, I/g, kH, kW) → MLX: (O, kH, kW, I/g)
fn pt_conv2d_to_mlx(w: Array) -> Array {
    ops::transpose(&w, &[0, 2, 3, 1])
}

/// Add a (C,) bias to an NHWC array by broadcasting over N, H, W.
fn add_bias_nhwc(x: &Array, bias: &Array) -> Array {
    let c = bias.dim(0);
    let b = ops::reshape(bias, &[1, 1, 1, c]);
    ops::add(x, &b)
}

// ---------------------------------------------------------------------------
// Rotary position embeddings (shared with decoder_v2.rs)
// ---------------------------------------------------------------------------

/// Rotary position tables: (cos, sin), each (n_pos, head_dim), for positions
/// `start..start + n_pos`. Uses the "rotate half" layout — frequencies are
/// repeated across the two halves of the head dimension.
pub(crate) fn rope_tables(start: i32, n_pos: i32, head_dim: i32, theta: f64) -> (Array, Array) {
    let d = head_dim as usize;
    let half = d / 2;
    let mut cos = vec![0.0f32; n_pos as usize * d];
    let mut sin = vec![0.0f32; n_pos as usize * d];
    for p in 0..n_pos as usize {
        for i in 0..half {
            let inv_freq = theta.powf(-(2.0 * i as f64) / d as f64);
            let angle = (start as usize + p) as f64 * inv_freq;
            cos[p * d + i] = angle.cos() as f32;
            cos[p * d + half + i] = angle.cos() as f32;
            sin[p * d + i] = angle.sin() as f32;
            sin[p * d + half + i] = angle.sin() as f32;
        }
    }
    (
        Array::from_data_f32(&cos, &[n_pos, head_dim]),
        Array::from_data_f32(&sin, &[n_pos, head_dim]),
    )
}

/// Apply RoPE to x: (B, H, T, head_dim) with cos/sin: (T, head_dim).
pub(crate) fn apply_rope(x: &Array, cos: &Array, sin: &Array) -> Array {
    let shape = x.shape();
    let half = shape[3] / 2;
    let x1 = ops::slice(x, &[0, 0, 0, 0], &[shape[0], shape[1], shape[2], half]);
    let x2 = ops::slice(x, &[0, 0, 0, half], &shape);
    let rotated = ops::cat(&[&ops::neg(&x2), &x1], 3);
    ops::add(&ops::mul(x, cos), &ops::mul(&rotated, sin))
}

// ---------------------------------------------------------------------------
// ConvSubsampling — same layout as v1, SiLU activations
// ---------------------------------------------------------------------------
struct ConvSubsampling {
    c0_w: Array,
    c0_b: Array,
    c2_w: Array,
    c2_b: Array,
    c3_w: Array,
    c3_b: Array,
    c5_w: Array,
    c5_b: Array,
    c6_w: Array,
    c6_b: Array,
    out_w: Array,
    out_b: Array,
    conv_channels: i32,
}

impl ConvSubsampling {
    fn load(weights: &MlxWeights, prefix: &str, conv_channels: i32) -> Result<Self> {
        let get = |n: &str| -> Result<Array> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        Ok(Self {
            c0_w: pt_conv2d_to_mlx(get("conv.0.weight")?),
            c0_b: get("conv.0.bias")?,
            c2_w: pt_conv2d_to_mlx(get("conv.2.weight")?),
            c2_b: get("conv.2.bias")?,
            c3_w: pt_conv2d_to_mlx(get("conv.3.weight")?),
            c3_b: get("conv.3.bias")?,
            c5_w: pt_conv2d_to_mlx(get("conv.5.weight")?),
            c5_b: get("conv.5.bias")?,
            c6_w: pt_conv2d_to_mlx(get("conv.6.weight")?),
            c6_b: get("conv.6.bias")?,
            out_w: get("out.weight")?,
            out_b: get("out.bias")?,
            conv_channels,
        })
    }

    /// x: (1, n_mels, T) → (1, T', d_model)
    fn forward(&self, x: &Array) -> Array {
        // (1, n_mels, T) → (1, T, n_mels) → (1, T, n_mels, 1)
        let x = ops::transpose(x, &[0, 2, 1]);
        let x = ops::expand_dims(&x, &[3]);

        let x = ops::conv2d(&x, &self.c0_w, 2, 2, 1, 1, 1);
        let x = ops::silu(&add_bias_nhwc(&x, &self.c0_b));

        let x = ops::conv2d(&x, &self.c2_w, 2, 2, 1, 1, self.conv_channels);
        let x = add_bias_nhwc(&x, &self.c2_b);
        let x = ops::conv2d(&x, &self.c3_w, 1, 1, 0, 0, 1);
        let x = ops::silu(&add_bias_nhwc(&x, &self.c3_b));

        let x = ops::conv2d(&x, &self.c5_w, 2, 2, 1, 1, self.conv_channels);
        let x = add_bias_nhwc(&x, &self.c5_b);
        let x = ops::conv2d(&x, &self.c6_w, 1, 1, 0, 0, 1);
        let x = ops::silu(&add_bias_nhwc(&x, &self.c6_b));

        // x: (1, T', n_mels/8, 256) in NHWC — transpose to match PyTorch's
        // NCHW flatten order: (1, T', 256, n_mels/8) → (1, T', 256*n_mels/8)
        let x = ops::transpose(&x, &[0, 1, 3, 2]);
        let t_prime = x.dim(1);
        let feat = x.dim(2) * x.dim(3);
        let x = ops::reshape(&x, &[1, t_prime, feat]);

        ops::linear(&x, &self.out_w, &self.out_b)
    }
}

// ---------------------------------------------------------------------------
// Gated feed-forward: down(silu(gate(x)) * up(x))
// Encoder layers carry biases; decoder layers do not.
// ---------------------------------------------------------------------------
pub(crate) struct GatedFeedForward {
    gate_w: Array,
    gate_b: Option<Array>,
    up_w: Array,
    up_b: Option<Array>,
    down_w: Array,
    down_b: Option<Array>,
}

fn linear_opt(x: &Array, w: &Array, b: Option<&Array>) -> Array {
    match b {
        Some(b) => ops::linear(x, w, b),
        None => ops::linear_no_bias(x, w),
    }
}

impl GatedFeedForward {
    pub(crate) fn load(weights: &MlxWeights, prefix: &str) -> Result<Self> {
        let get = |n: &str| -> Result<Array> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        let opt = |n: &str| -> Option<Array> {
            weights
                .get(&format!("{}{}", prefix, n))
                .ok()
                .map(|a| a.shallow_clone())
        };
        Ok(Self {
            gate_w: get("gate_proj.weight")?,
            gate_b: opt("gate_proj.bias"),
            up_w: get("up_proj.weight")?,
            up_b: opt("up_proj.bias"),
            down_w: get("down_proj.weight")?,
            down_b: opt("down_proj.bias"),
        })
    }

    pub(crate) fn forward(&self, x: &Array) -> Array {
        let gate = ops::silu(&linear_opt(x, &self.gate_w, self.gate_b.as_ref()));
        let up = linear_opt(x, &self.up_w, self.up_b.as_ref());
        linear_opt(&ops::mul(&gate, &up), &self.down_w, self.down_b.as_ref())
    }
}

// ---------------------------------------------------------------------------
// ConformerConvolution
//   pointwise_conv1 → GLU → depthwise_conv → BatchNorm → SiLU → pointwise_conv2
// ---------------------------------------------------------------------------
struct ConformerConv {
    pw1_w: Array, // (2*d_model, d_model) — pointwise convs are plain linears
    pw1_b: Array,
    // Depthwise conv with the eval-mode BatchNorm folded in:
    //   dw_taps[j]: (d_model,) weights of kernel tap j, dw_b: (d_model,)
    dw_taps: Vec<Array>,
    dw_b: Array,
    pw2_w: Array, // (d_model, d_model)
    pw2_b: Array,
    d_model: i32,
}

impl ConformerConv {
    fn load(weights: &MlxWeights, prefix: &str, d_model: i32) -> Result<Self> {
        let get = |n: &str| -> Result<Array> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        // PyTorch Conv1d weight (O, I, 1) → linear weight (O, I)
        let pointwise = |n: &str| -> Result<Array> {
            let w = get(n)?;
            Ok(ops::reshape(&w, &[w.dim(0), w.dim(1)]))
        };

        // BatchNorm (eval): y = x * scale + shift, with
        //   scale = w / sqrt(var + eps), shift = b - mean * scale.
        // It directly follows the depthwise conv, so both fold into the conv:
        //   weight' = weight * scale, bias' = bias * scale + shift.
        let eps = Array::from_data_f32(&[1e-5f32], &[1]);
        let inv_std = ops::rsqrt(&ops::add(&get("batch_norm.running_var")?, &eps));
        let bn_scale = ops::mul(&get("batch_norm.weight")?, &inv_std);
        let bn_shift = ops::sub(
            &get("batch_norm.bias")?,
            &ops::mul(&get("batch_norm.running_mean")?, &bn_scale),
        );

        // PyTorch depthwise weight (C, 1, kW) → one (C,) vector per tap
        let dw_w = get("depthwise_conv.weight")?;
        let kw = dw_w.dim(2);
        let dw_w = ops::mul(
            &ops::reshape(&dw_w, &[d_model, kw]),
            &ops::reshape(&bn_scale, &[d_model, 1]),
        );
        let dw_taps: Vec<Array> = (0..kw)
            .map(|j| {
                let tap = ops::reshape(&ops::slice(&dw_w, &[0, j], &[d_model, j + 1]), &[d_model]);
                tap.eval();
                tap
            })
            .collect();
        let dw_b = ops::add(
            &ops::mul(&get("depthwise_conv.bias")?, &bn_scale),
            &bn_shift,
        );
        dw_b.eval();

        Ok(Self {
            pw1_w: pointwise("pointwise_conv1.weight")?,
            pw1_b: get("pointwise_conv1.bias")?,
            dw_taps,
            dw_b,
            pw2_w: pointwise("pointwise_conv2.weight")?,
            pw2_b: get("pointwise_conv2.bias")?,
            d_model,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        // x: (B, T, d_model)
        let x = ops::linear(x, &self.pw1_w, &self.pw1_b);

        // GLU: split along last dim, gate with sigmoid
        let (b, t) = (x.dim(0), x.dim(1));
        let a = ops::slice(&x, &[0, 0, 0], &[b, t, self.d_model]);
        let gate = ops::slice(&x, &[0, 0, self.d_model], &[b, t, 2 * self.d_model]);
        let x = ops::mul(&a, &ops::sigmoid(&gate));

        // Depthwise conv (+ folded BatchNorm) as a sum of shifted copies:
        //   y[t] = bias + Σ_j w[j] * x[t + j - pad]
        // A grouped conv1d with one group per channel is much slower here.
        let kw = self.dw_taps.len() as i32;
        let pad = (kw - 1) / 2;
        let zeros = ops::zeros(&[b, pad, self.d_model]);
        let padded = ops::cat(&[&zeros, &x, &zeros], 1);
        let mut y = self.dw_b.shallow_clone();
        for (j, tap) in self.dw_taps.iter().enumerate() {
            let j = j as i32;
            let shifted = ops::slice(&padded, &[0, j, 0], &[b, j + t, self.d_model]);
            y = ops::add(&y, &ops::mul(&shifted, tap));
        }

        ops::linear(&ops::silu(&y), &self.pw2_w, &self.pw2_b)
    }
}

// ---------------------------------------------------------------------------
// Rotary self-attention with QK-norm
// ---------------------------------------------------------------------------
struct RopeAttn {
    q_w: Array,
    k_w: Array,
    v_w: Array,
    out_w: Array,
    out_b: Array,
    q_norm_w: Array, // (head_dim,)
    k_norm_w: Array,
    n_heads: i32,
    d_k: i32,
}

impl RopeAttn {
    fn load(weights: &MlxWeights, prefix: &str, n_heads: i32, d_model: i32) -> Result<Self> {
        let get = |n: &str| -> Result<Array> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        Ok(Self {
            q_w: get("linear_q.weight")?,
            k_w: get("linear_k.weight")?,
            v_w: get("linear_v.weight")?,
            out_w: get("linear_out.weight")?,
            out_b: get("linear_out.bias")?,
            q_norm_w: get("q_norm.weight")?,
            k_norm_w: get("k_norm.weight")?,
            n_heads,
            d_k: d_model / n_heads,
        })
    }

    fn forward(&self, x: &Array, cos: &Array, sin: &Array, eps: f32) -> Array {
        let b = x.dim(0);
        let t = x.dim(1);

        // (B, T, d_model) → (B, H, T, d_k)
        let split = |z: &Array| -> Array {
            let r = ops::reshape(z, &[b, t, self.n_heads, self.d_k]);
            ops::transpose(&r, &[0, 2, 1, 3])
        };

        let q = split(&ops::linear_no_bias(x, &self.q_w));
        let k = split(&ops::linear_no_bias(x, &self.k_w));
        let v = split(&ops::linear_no_bias(x, &self.v_w));

        // Normalise per head, then rotate
        let q = apply_rope(&ops::rms_norm(&q, &self.q_norm_w, eps), cos, sin);
        let k = apply_rope(&ops::rms_norm(&k, &self.k_norm_w, eps), cos, sin);

        let scale = (self.d_k as f32).powf(-0.5);
        let out = ops::scaled_dot_product_attention(&q, &k, &v, scale, None);

        // (B, H, T, d_k) → (B, T, d_model)
        let out = ops::transpose(&out, &[0, 2, 1, 3]);
        let out = ops::reshape(&out, &[b, t, self.n_heads * self.d_k]);
        ops::linear(&out, &self.out_w, &self.out_b)
    }
}

// ---------------------------------------------------------------------------
// ConformerLayer (pre-norm, no per-layer output norm)
// ---------------------------------------------------------------------------
struct ConformerLayer {
    norm_ff1: Array,
    ff1: GatedFeedForward,
    norm_self_att: Array,
    self_attn: RopeAttn,
    norm_conv: Array,
    conv: ConformerConv,
    norm_ff2: Array,
    ff2: GatedFeedForward,
}

impl ConformerLayer {
    fn load(weights: &MlxWeights, prefix: &str, n_heads: i32, d_model: i32) -> Result<Self> {
        let norm = |n: &str| -> Result<Array> {
            Ok(weights
                .get(&format!("{}{}.weight", prefix, n))?
                .shallow_clone())
        };
        Ok(Self {
            norm_ff1: norm("norm_feed_forward1")?,
            ff1: GatedFeedForward::load(weights, &format!("{}feed_forward1.", prefix))?,
            norm_self_att: norm("norm_self_att")?,
            self_attn: RopeAttn::load(weights, &format!("{}self_attn.", prefix), n_heads, d_model)?,
            norm_conv: norm("norm_conv")?,
            conv: ConformerConv::load(weights, &format!("{}conv.", prefix), d_model)?,
            norm_ff2: norm("norm_feed_forward2")?,
            ff2: GatedFeedForward::load(weights, &format!("{}feed_forward2.", prefix))?,
        })
    }

    fn forward(&self, x: &Array, cos: &Array, sin: &Array, eps: f32, ff_scale: f32) -> Array {
        let ff1_out = self.ff1.forward(&ops::rms_norm(x, &self.norm_ff1, eps));
        let x = ops::add(x, &ops::scale(&ff1_out, ff_scale));

        let attn_out =
            self.self_attn
                .forward(&ops::rms_norm(&x, &self.norm_self_att, eps), cos, sin, eps);
        let x = ops::add(&x, &attn_out);

        let conv_out = self.conv.forward(&ops::rms_norm(&x, &self.norm_conv, eps));
        let x = ops::add(&x, &conv_out);

        let ff2_out = self.ff2.forward(&ops::rms_norm(&x, &self.norm_ff2, eps));
        ops::add(&x, &ops::scale(&ff2_out, ff_scale))
    }
}

// ---------------------------------------------------------------------------
// ConformerEncoderV2 (public)
// ---------------------------------------------------------------------------
pub struct ConformerEncoderV2 {
    pre_encode: ConvSubsampling,
    layers: Vec<ConformerLayer>,
    final_norm: Array,
    head_dim: i32,
    rope_theta: f64,
    eps: f32,
    ff_scale: f32,
}

impl ConformerEncoderV2 {
    pub fn load(weights: &MlxWeights, cfg: &V2Config) -> Result<Self> {
        let enc = &cfg.encoder_config;
        let d_model = enc.hidden_size as i32;
        let n_heads = enc.num_attention_heads as i32;

        let pre_encode = ConvSubsampling::load(
            weights,
            "encoder.pre_encode.",
            enc.subsampling_conv_channels as i32,
        )?;

        let mut layers = Vec::with_capacity(enc.num_hidden_layers);
        for i in 0..enc.num_hidden_layers {
            let prefix = format!("encoder.layers.{}.", i);
            let layer = ConformerLayer::load(weights, &prefix, n_heads, d_model)
                .with_context(|| format!("Loading ConformerLayer {}", i))?;
            layers.push(layer);
        }

        Ok(Self {
            pre_encode,
            layers,
            final_norm: weights.get("encoder.final_norm.weight")?.shallow_clone(),
            head_dim: d_model / n_heads,
            rope_theta: enc.rope_parameters.rope_theta,
            eps: enc.rms_norm_eps as f32,
            ff_scale: enc.feed_forward_residual_scale as f32,
        })
    }

    /// x: (1, n_mels, T) → (1, T', d_model)
    pub fn forward(&self, x: &Array) -> Array {
        self.forward_with_taps(x, &[]).0
    }

    /// As `forward`, also returning the output of each encoder block listed
    /// in `tap_layers` (before the final norm) — the states the word
    /// timestamp heads read.
    pub fn forward_with_taps(&self, x: &Array, tap_layers: &[usize]) -> (Array, Vec<Array>) {
        let mut x = self.pre_encode.forward(x);

        let t_prime = x.dim(1);
        let (cos, sin) = rope_tables(0, t_prime, self.head_dim, self.rope_theta);

        let mut taps: Vec<Option<Array>> = tap_layers.iter().map(|_| None).collect();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x, &cos, &sin, self.eps, self.ff_scale);
            for (tap, &tap_layer) in taps.iter_mut().zip(tap_layers) {
                if tap_layer == i {
                    *tap = Some(x.shallow_clone());
                }
            }
        }

        let taps = taps
            .into_iter()
            .map(|t| t.expect("tap layer index out of range"))
            .collect();
        (ops::rms_norm(&x, &self.final_norm, self.eps), taps)
    }
}
