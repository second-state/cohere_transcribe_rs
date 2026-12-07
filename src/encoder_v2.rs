/// Conformer encoder for `cohere_asr_v2` (coscribe) checkpoints.
///
/// Differences from the original encoder in src/encoder.rs:
///   ConvSubsampling    → SiLU instead of ReLU
///   Norms              → bias-free RMSNorm, pre-norm only (+ one final norm)
///   FeedForward        → gated: down(silu(gate(x)) * up(x))
///   Self-attention     → rotary positions (RoPE) with per-head RMSNorm on Q and K,
///                        no relative-position projection or bias terms
use anyhow::{Context, Result};
use tch::{Kind, Tensor};

use crate::config::V2Config;
use crate::weights::{build_parallel, Weights};

// ---------------------------------------------------------------------------
// Helpers shared with src/decoder_v2.rs
// ---------------------------------------------------------------------------
pub(crate) fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Tensor {
    x.linear(w, b)
}

/// RMSNorm over the last dimension: x / sqrt(mean(x²) + eps) * w
pub(crate) fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Tensor {
    // mean(x²) = ‖x‖² / d — one pass over x instead of squaring into a temporary
    let d = x.size().last().copied().unwrap() as f64;
    let norm = x.norm_scalaropt_dim(2.0, &[-1i64][..], true);
    x * (norm.square() / d + eps).rsqrt() * w
}

/// Rotary position tables: (cos, sin), each (n_pos, head_dim), for positions
/// `start..start + n_pos`. Uses the "rotate half" layout — frequencies are
/// repeated across the two halves of the head dimension.
pub(crate) fn rope_tables(start: i64, n_pos: i64, head_dim: i64, theta: f64) -> (Tensor, Tensor) {
    let half = (head_dim / 2) as usize;
    let mut cos = vec![0.0f32; n_pos as usize * head_dim as usize];
    let mut sin = vec![0.0f32; n_pos as usize * head_dim as usize];
    for p in 0..n_pos as usize {
        for i in 0..half {
            let inv_freq = theta.powf(-(2.0 * i as f64) / head_dim as f64);
            let angle = (start as usize + p) as f64 * inv_freq;
            let row = p * head_dim as usize;
            cos[row + i] = angle.cos() as f32;
            cos[row + half + i] = angle.cos() as f32;
            sin[row + i] = angle.sin() as f32;
            sin[row + half + i] = angle.sin() as f32;
        }
    }
    (
        Tensor::from_slice(&cos).view([n_pos, head_dim]),
        Tensor::from_slice(&sin).view([n_pos, head_dim]),
    )
}

/// Apply RoPE to x: (B, H, T, head_dim) with cos/sin: (T, head_dim).
pub(crate) fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
    let half = x.size().last().copied().unwrap() / 2;
    let x1 = x.narrow(-1, 0, half);
    let x2 = x.narrow(-1, half, half);
    let rotated = Tensor::cat(&[-x2, x1], -1);
    x * cos + rotated * sin
}

// ---------------------------------------------------------------------------
// Helper: depthwise Conv2d, kernel 3×3, stride 2, padding 1
// x: (B, C, H, W), w: (C, 1, 3, 3), b: (C,)
//
// Computed as a sum of the nine strided, weighted copies of the input rather
// than a grouped conv2d: without oneDNN (e.g. macOS arm64) libtorch runs
// grouped convolutions one group at a time.
// ---------------------------------------------------------------------------
fn depthwise_conv2d_3x3_s2(x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
    let (batch, c, h, wd) = x.size4().unwrap();
    let (out_h, out_w) = ((h - 1) / 2 + 1, (wd - 1) / 2 + 1);
    let padded = x.constant_pad_nd([1, 1, 1, 1]);
    let mut y = b
        .view([1, c, 1, 1])
        .expand([batch, c, out_h, out_w], false)
        .contiguous();
    for i in 0..3 {
        for j in 0..3 {
            let tap = padded
                .slice(2, i, i + 2 * out_h - 1, 2)
                .slice(3, j, j + 2 * out_w - 1, 2);
            // y += tap * w[:, 0, i, j], in place
            let _ = y.addcmul_(&tap, &w.select(3, j).select(2, i).view([1, c, 1, 1]));
        }
    }
    y
}

// ---------------------------------------------------------------------------
// ConvSubsampling — same layout as v1, SiLU activations
// ---------------------------------------------------------------------------
struct ConvSubsampling {
    c0_w: Tensor,
    c0_b: Tensor,
    c2_w: Tensor,
    c2_b: Tensor,
    c3_w: Tensor,
    c3_b: Tensor,
    c5_w: Tensor,
    c5_b: Tensor,
    c6_w: Tensor,
    c6_b: Tensor,
    out_w: Tensor,
    out_b: Tensor,
}

impl ConvSubsampling {
    fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        let w = |n: &str| -> Result<Tensor> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        Ok(Self {
            c0_w: w("conv.0.weight")?,
            c0_b: w("conv.0.bias")?,
            c2_w: w("conv.2.weight")?,
            c2_b: w("conv.2.bias")?,
            c3_w: w("conv.3.weight")?,
            c3_b: w("conv.3.bias")?,
            c5_w: w("conv.5.weight")?,
            c5_b: w("conv.5.bias")?,
            c6_w: w("conv.6.weight")?,
            c6_b: w("conv.6.bias")?,
            out_w: w("out.weight")?,
            out_b: w("out.bias")?,
        })
    }

    /// x: (1, n_mels, T)  → (1, T', d_model)
    fn forward(&self, x: &Tensor) -> Tensor {
        // Reshape: (1, n_mels, T) → (1, 1, T, n_mels)
        let x = x.transpose(1, 2).unsqueeze(1);

        let x = x
            .conv2d(&self.c0_w, Some(&self.c0_b), &[2, 2], &[1, 1], &[1, 1], 1)
            .silu();
        let x = depthwise_conv2d_3x3_s2(&x, &self.c2_w, &self.c2_b)
            .conv2d(&self.c3_w, Some(&self.c3_b), &[1, 1], &[0, 0], &[1, 1], 1)
            .silu();
        let x = depthwise_conv2d_3x3_s2(&x, &self.c5_w, &self.c5_b)
            .conv2d(&self.c6_w, Some(&self.c6_b), &[1, 1], &[0, 0], &[1, 1], 1)
            .silu();

        // x shape: (1, 256, T', n_mels/8) → (1, T', 256 * (n_mels/8))
        let sz = x.size();
        let (b, t) = (sz[0], sz[2]);
        let x = x.transpose(1, 2).reshape(&[b, t, -1]);
        linear(&x, &self.out_w, Some(&self.out_b))
    }
}

// ---------------------------------------------------------------------------
// Gated feed-forward: down(silu(gate(x)) * up(x))
// Encoder layers carry biases; decoder layers do not.
// ---------------------------------------------------------------------------
struct GatedFeedForward {
    // gate_proj and up_proj read the same input, so their weights are stacked
    // into one (2 * hidden, d_model) projection: one product instead of two.
    gate_up_w: Tensor,
    gate_up_b: Tensor,
    down_w: Tensor,
    down_b: Tensor,
    hidden: i64,
}

impl GatedFeedForward {
    fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        let w = |n: &str| -> Result<&Tensor> { weights.get(&format!("{}{}", prefix, n)) };
        let gate_w = w("gate_proj.weight")?;
        Ok(Self {
            gate_up_w: Tensor::cat(&[gate_w, w("up_proj.weight")?], 0),
            gate_up_b: Tensor::cat(&[w("gate_proj.bias")?, w("up_proj.bias")?], 0),
            down_w: w("down_proj.weight")?.shallow_clone(),
            down_b: w("down_proj.bias")?.shallow_clone(),
            hidden: gate_w.size()[0],
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let gate_up = linear(x, &self.gate_up_w, Some(&self.gate_up_b));
        let gate = gate_up.narrow(-1, 0, self.hidden).silu();
        let up = gate_up.narrow(-1, self.hidden, self.hidden);
        linear(&(gate * up), &self.down_w, Some(&self.down_b))
    }
}

// ---------------------------------------------------------------------------
// ConformerConvolution
//   pointwise_conv1 → GLU → depthwise_conv → BatchNorm → SiLU → pointwise_conv2
// ---------------------------------------------------------------------------
struct ConformerConv {
    pw1_w: Tensor, // (2*d_model, d_model) — pointwise convs are plain linears
    pw1_b: Tensor,
    // Depthwise conv with the eval-mode BatchNorm folded in
    dw_w: Tensor,  // (d_model, kW)
    dw_b: Tensor,  // (d_model,)
    pw2_w: Tensor, // (d_model, d_model)
    pw2_b: Tensor,
    d_model: i64,
}

impl ConformerConv {
    fn load(weights: &Weights, prefix: &str, d_model: i64) -> Result<Self> {
        let w = |n: &str| -> Result<Tensor> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        // Conv1d weight (O, I, 1) → linear weight (O, I)
        let pointwise = |n: &str| -> Result<Tensor> { Ok(w(n)?.squeeze_dim(2).contiguous()) };

        // BatchNorm (eval): y = x * scale + shift, with
        //   scale = w / sqrt(var + eps), shift = b - mean * scale.
        // It directly follows the depthwise conv, so both fold into the conv:
        //   weight' = weight * scale, bias' = bias * scale + shift.
        let bn_scale = w("batch_norm.weight")? * (w("batch_norm.running_var")? + 1e-5f64).rsqrt();
        let bn_shift = w("batch_norm.bias")? - w("batch_norm.running_mean")? * &bn_scale;
        let dw_w = w("depthwise_conv.weight")?.squeeze_dim(1) * bn_scale.unsqueeze(1);
        let dw_b = w("depthwise_conv.bias")? * &bn_scale + bn_shift;

        Ok(Self {
            pw1_w: pointwise("pointwise_conv1.weight")?,
            pw1_b: w("pointwise_conv1.bias")?,
            dw_w,
            dw_b,
            pw2_w: pointwise("pointwise_conv2.weight")?,
            pw2_b: w("pointwise_conv2.bias")?,
            d_model,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        // x: (B, T, d_model)
        let x = linear(x, &self.pw1_w, Some(&self.pw1_b));

        // GLU along the channel dim: x[..., :d] * sigmoid(x[..., d:])
        let x = x.narrow(2, 0, self.d_model) * x.narrow(2, self.d_model, self.d_model).sigmoid();

        // Depthwise conv (+ folded BatchNorm) as unfold + weighted sum rather
        // than a grouped conv1d: without oneDNN (e.g. macOS arm64) libtorch
        // runs grouped convolutions one group at a time, costing tens of ms
        // per layer.
        let kernel_size = self.dw_w.size()[1];
        let pad = (kernel_size - 1) / 2;
        let windows = x
            .constant_pad_nd([0, 0, pad, pad])
            .unfold(1, kernel_size, 1); // (B, T, C, k)
        let x = (windows * &self.dw_w).sum_dim_intlist(Some(&[-1i64][..]), false, Kind::Float)
            + &self.dw_b;

        linear(&x.silu(), &self.pw2_w, Some(&self.pw2_b))
    }
}

// ---------------------------------------------------------------------------
// Rotary self-attention with QK-norm
// ---------------------------------------------------------------------------
struct RopeAttn {
    // linear_q, linear_k and linear_v read the same input, so their weights
    // are stacked into one (3 * d_model, d_model) projection.
    qkv_w: Tensor,
    out_w: Tensor,
    out_b: Tensor,
    q_norm_w: Tensor, // (head_dim,)
    k_norm_w: Tensor,
    n_heads: i64,
    d_k: i64,
}

impl RopeAttn {
    fn load(weights: &Weights, prefix: &str, n_heads: i64, d_model: i64) -> Result<Self> {
        let w = |n: &str| -> Result<Tensor> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        Ok(Self {
            qkv_w: Tensor::cat(
                &[
                    w("linear_q.weight")?,
                    w("linear_k.weight")?,
                    w("linear_v.weight")?,
                ],
                0,
            ),
            out_w: w("linear_out.weight")?,
            out_b: w("linear_out.bias")?,
            q_norm_w: w("q_norm.weight")?,
            k_norm_w: w("k_norm.weight")?,
            n_heads,
            d_k: d_model / n_heads,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, eps: f64) -> Tensor {
        let (b, t, d_model) = x.size3().unwrap();
        // (B, T, 3 * d_model) → three (B, H, T, d_k) tensors
        let qkv = linear(x, &self.qkv_w, None);
        let split = |i: i64| -> Tensor {
            qkv.narrow(-1, i * d_model, d_model)
                .view([b, t, self.n_heads, self.d_k])
                .transpose(1, 2)
        };
        let (q, k, v) = (split(0), split(1), split(2));

        // Normalise per head, then rotate
        let q = apply_rope(&rms_norm(&q, &self.q_norm_w, eps), cos, sin);
        let k = apply_rope(&rms_norm(&k, &self.k_norm_w, eps), cos, sin);

        let scale = 1.0 / (self.d_k as f64).sqrt();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let out = scores.softmax(-1, Kind::Float).matmul(&v);

        let out = out
            .transpose(1, 2)
            .contiguous()
            .view([b, t, self.n_heads * self.d_k]);
        linear(&out, &self.out_w, Some(&self.out_b))
    }
}

// ---------------------------------------------------------------------------
// ConformerLayer (pre-norm, no per-layer output norm)
// ---------------------------------------------------------------------------
struct ConformerLayer {
    norm_ff1: Tensor,
    ff1: GatedFeedForward,
    norm_self_att: Tensor,
    self_attn: RopeAttn,
    norm_conv: Tensor,
    conv: ConformerConv,
    norm_ff2: Tensor,
    ff2: GatedFeedForward,
}

impl ConformerLayer {
    fn load(weights: &Weights, prefix: &str, n_heads: i64, d_model: i64) -> Result<Self> {
        let norm = |n: &str| -> Result<Tensor> {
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

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, eps: f64, ff_scale: f64) -> Tensor {
        let x = x + self.ff1.forward(&rms_norm(x, &self.norm_ff1, eps)) * ff_scale;
        let x = &x
            + self
                .self_attn
                .forward(&rms_norm(&x, &self.norm_self_att, eps), cos, sin, eps);
        let x = &x + self.conv.forward(&rms_norm(&x, &self.norm_conv, eps));
        &x + self.ff2.forward(&rms_norm(&x, &self.norm_ff2, eps)) * ff_scale
    }
}

// ---------------------------------------------------------------------------
// ConformerEncoderV2 (public)
// ---------------------------------------------------------------------------
pub struct ConformerEncoderV2 {
    pre_encode: ConvSubsampling,
    layers: Vec<ConformerLayer>,
    final_norm: Tensor,
    head_dim: i64,
    rope_theta: f64,
    eps: f64,
    ff_scale: f64,
}

impl ConformerEncoderV2 {
    pub fn load(weights: &Weights, cfg: &V2Config) -> Result<Self> {
        let enc = &cfg.encoder_config;
        let d_model = enc.hidden_size as i64;
        let n_heads = enc.num_attention_heads as i64;

        let pre_encode = ConvSubsampling::load(weights, "encoder.pre_encode.")?;

        let layers = build_parallel(enc.num_hidden_layers, |i| {
            let prefix = format!("encoder.layers.{}.", i);
            ConformerLayer::load(weights, &prefix, n_heads, d_model)
                .with_context(|| format!("Loading ConformerLayer {}", i))
        })?;

        Ok(Self {
            pre_encode,
            layers,
            final_norm: weights.get("encoder.final_norm.weight")?.shallow_clone(),
            head_dim: d_model / n_heads,
            rope_theta: enc.rope_parameters.rope_theta,
            eps: enc.rms_norm_eps,
            ff_scale: enc.feed_forward_residual_scale,
        })
    }

    /// Encode mel features.
    /// x: (1, n_mels, T) → encoder_hs: (1, T', d_model)
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_with_taps(x, &[]).0
    }

    /// As `forward`, also returning the output of each encoder block listed
    /// in `tap_layers` (before the final norm) — the states the word
    /// timestamp heads read.
    pub fn forward_with_taps(&self, x: &Tensor, tap_layers: &[usize]) -> (Tensor, Vec<Tensor>) {
        let mut x = self.pre_encode.forward(x);

        let t_prime = x.size()[1];
        let (cos, sin) = rope_tables(0, t_prime, self.head_dim, self.rope_theta);

        let mut taps: Vec<Option<Tensor>> = tap_layers.iter().map(|_| None).collect();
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
        (rms_norm(&x, &self.final_norm, self.eps), taps)
    }
}
