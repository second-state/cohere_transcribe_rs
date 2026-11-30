//! MLX Transformer decoder for `cohere_asr_v2` (coscribe) checkpoints —
//! mirrors src/decoder_v2.rs using Array + ops::*.
//!
//! Self-attention K/V cache grows by one token per decoding step.
//! Cross-attention K/V are pre-computed once from encoder output and reused.

use anyhow::Result;

use super::array::Array;
use super::encoder_v2::{apply_rope, rope_tables};
use super::ops;
use super::weights::MlxWeights;
use crate::config::V2Config;

// ---------------------------------------------------------------------------
// Half-precision projections
//
// A decode step multiplies a handful of row vectors by every decoder weight
// matrix, so its cost is the time to stream those weights through memory.
// Keeping the matrices in float16 halves that. Activations stay float32: the
// input is cast down for the product and the result cast back up. (The
// checkpoint stores BF16 and the reference implementation runs in BF16, so
// float16 keeps more precision than the reference.)
// ---------------------------------------------------------------------------
fn load_half(weights: &MlxWeights, name: &str) -> Result<Array> {
    let w = ops::to_f16(weights.get(name)?);
    w.eval();
    Ok(w)
}

/// x @ w.T for a float16 weight; float32 in, float32 out.
fn linear_half(x: &Array, w: &Array) -> Array {
    ops::to_f32(&ops::linear_no_bias(&ops::to_f16(x), w))
}

// ---------------------------------------------------------------------------
// Gated feed-forward (bias-free): down(silu(gate(x)) * up(x))
// ---------------------------------------------------------------------------
struct DecoderFfn {
    gate_w: Array,
    up_w: Array,
    down_w: Array,
}

impl DecoderFfn {
    fn load(weights: &MlxWeights, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_w: load_half(weights, &format!("{}gate_proj.weight", prefix))?,
            up_w: load_half(weights, &format!("{}up_proj.weight", prefix))?,
            down_w: load_half(weights, &format!("{}down_proj.weight", prefix))?,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let gate = ops::silu(&linear_half(x, &self.gate_w));
        let up = linear_half(x, &self.up_w);
        linear_half(&ops::mul(&gate, &up), &self.down_w)
    }
}

// ---------------------------------------------------------------------------
// Decoder attention block (used for both self-attn and cross-attn)
// ---------------------------------------------------------------------------
struct DecoderAttn {
    q_w: Array,
    k_w: Array,
    v_w: Array,
    out_w: Array,
    q_norm_w: Array, // (head_dim,)
    k_norm_w: Array,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
}

impl DecoderAttn {
    fn load(weights: &MlxWeights, prefix: &str, n_heads: i32, head_dim: i32) -> Result<Self> {
        let get = |n: &str| -> Result<Array> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        let half = |n: &str| load_half(weights, &format!("{}{}", prefix, n));
        let k_w = half("k_proj.weight")?;
        // Self-attention shares each K/V head between several query heads;
        // the head count is read off the projection width.
        let n_kv_heads = k_w.dim(0) / head_dim;
        Ok(Self {
            q_w: half("q_proj.weight")?,
            k_w,
            v_w: half("v_proj.weight")?,
            out_w: half("o_proj.weight")?,
            q_norm_w: get("q_norm.weight")?,
            k_norm_w: get("k_norm.weight")?,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Normalised queries for one token: (B, 1, hidden) → (B, H, 1, head_dim).
    fn project_q(&self, hidden: &Array, eps: f32) -> Array {
        let q = linear_half(hidden, &self.q_w);
        let q = ops::reshape(&q, &[-1, self.n_heads, 1, self.head_dim]);
        ops::rms_norm(&q, &self.q_norm_w, eps)
    }

    /// Keys (normalised) and values: (B, S, hidden) → (B, H_kv, S, head_dim).
    fn project_kv(&self, source: &Array, eps: f32) -> (Array, Array) {
        let s = source.dim(1);
        let split = |z: &Array| -> Array {
            let r = ops::reshape(z, &[-1, s, self.n_kv_heads, self.head_dim]);
            ops::transpose(&r, &[0, 2, 1, 3])
        };
        let k = split(&linear_half(source, &self.k_w));
        let k = ops::rms_norm(&k, &self.k_norm_w, eps);
        let v = split(&linear_half(source, &self.v_w));
        (k, v)
    }

    /// Attend one query token over k/v and project out: → (B, 1, hidden).
    ///
    /// q: (B, H, 1, head_dim); k, v: (B, H_kv, S, head_dim). Query heads are
    /// regrouped as (B, H_kv, H / H_kv, head_dim) so each group attends over
    /// its shared K/V head without materialising repeated keys.
    /// mask: optional additive (B, 1, 1, S) mask over the key positions.
    fn attend(&self, q: &Array, k: &Array, v: &Array, mask: Option<&Array>) -> Array {
        let group = self.n_heads / self.n_kv_heads;
        let q = ops::reshape(q, &[-1, self.n_kv_heads, group, self.head_dim]);
        let scale = (self.head_dim as f32).powf(-0.5);
        let out = ops::scaled_dot_product_attention(&q, k, v, scale, mask);
        let out = ops::reshape(&out, &[-1, 1, self.n_heads * self.head_dim]);
        linear_half(&out, &self.out_w)
    }
}

// ---------------------------------------------------------------------------
// DecoderLayer
// ---------------------------------------------------------------------------
pub struct DecoderLayer {
    self_norm: Array,
    self_attn: DecoderAttn,
    cross_norm: Array,
    cross_attn: DecoderAttn,
    ffn_norm: Array,
    ffn: DecoderFfn,
}

impl DecoderLayer {
    fn load(weights: &MlxWeights, prefix: &str, n_heads: i32, head_dim: i32) -> Result<Self> {
        let norm = |n: &str| -> Result<Array> {
            Ok(weights
                .get(&format!("{}{}.weight", prefix, n))?
                .shallow_clone())
        };
        Ok(Self {
            self_norm: norm("self_norm")?,
            self_attn: DecoderAttn::load(
                weights,
                &format!("{}self_attention.", prefix),
                n_heads,
                head_dim,
            )?,
            cross_norm: norm("cross_norm")?,
            cross_attn: DecoderAttn::load(
                weights,
                &format!("{}cross_attention.", prefix),
                n_heads,
                head_dim,
            )?,
            ffn_norm: norm("ffn_norm")?,
            ffn: DecoderFfn::load(weights, &format!("{}ffn.", prefix))?,
        })
    }

    /// Single-token forward with KV cache.
    ///
    /// hidden: (B, 1, hidden)
    /// self_kv: accumulated self-attention K/V, (B, H_kv, T_prev, head_dim);
    ///          updated in place with this token appended
    /// cross_kv: encoder K/V (B, H, T_enc, head_dim) — pre-computed once
    /// cross_mask: additive padding mask for the encoder positions
    /// cos / sin: RoPE rows for this token's position, (1, head_dim)
    #[allow(clippy::too_many_arguments)]
    fn forward_cached(
        &self,
        hidden: &Array,
        self_kv: &mut Option<(Array, Array)>,
        cross_kv: &(Array, Array),
        cross_mask: Option<&Array>,
        cos: &Array,
        sin: &Array,
        eps: f32,
    ) -> Array {
        // --- Self-attention (cached keys are already rotated) ---
        let normed = ops::rms_norm(hidden, &self.self_norm, eps);
        let q = apply_rope(&self.self_attn.project_q(&normed, eps), cos, sin);
        let (k_new, v_new) = self.self_attn.project_kv(&normed, eps);
        let k_new = apply_rope(&k_new, cos, sin);

        let (k_full, v_full) = match self_kv.take() {
            Some((kc, vc)) => (
                ops::cat(&[&kc, &k_new], 2), // concat along T dim
                ops::cat(&[&vc, &v_new], 2),
            ),
            None => (k_new, v_new),
        };

        let self_out = self.self_attn.attend(&q, &k_full, &v_full, None);
        let hidden = ops::add(hidden, &self_out);
        *self_kv = Some((k_full, v_full));

        // --- Cross-attention ---
        let normed = ops::rms_norm(&hidden, &self.cross_norm, eps);
        let q = self.cross_attn.project_q(&normed, eps);
        let cross_out = self
            .cross_attn
            .attend(&q, &cross_kv.0, &cross_kv.1, cross_mask);
        let hidden = ops::add(&hidden, &cross_out);

        // --- FFN ---
        let ffn_out = self
            .ffn
            .forward(&ops::rms_norm(&hidden, &self.ffn_norm, eps));
        ops::add(&hidden, &ffn_out)
    }
}

/// Decoding state for a batch of utterances.
pub struct DecodeState {
    /// Per decoder layer: self-attention K/V cache, (B, H_kv, T, head_dim).
    self_kv: Vec<Option<(Array, Array)>>,
    /// Per decoder layer: cross-attention K and V, (B, H, T_enc, head_dim).
    cross_kv: Vec<(Array, Array)>,
    /// Additive (B, 1, 1, T_enc) mask hiding the padding of shorter
    /// utterances; `None` when every utterance has the same length.
    cross_mask: Option<Array>,
}

impl DecodeState {
    /// Keep only the batch rows listed in `keep` (e.g. drop utterances that
    /// have finished), so later steps do not pay for them.
    pub fn retain(&mut self, keep: &[i32]) {
        let idx = Array::from_slice_i32(keep);
        let select = |a: &Array| {
            let kept = ops::take(a, &idx, 0);
            kept.eval();
            kept
        };
        for kv in self.self_kv.iter_mut().flatten() {
            *kv = (select(&kv.0), select(&kv.1));
        }
        for kv in self.cross_kv.iter_mut() {
            *kv = (select(&kv.0), select(&kv.1));
        }
        if let Some(mask) = &self.cross_mask {
            self.cross_mask = Some(select(mask));
        }
    }
}

// ---------------------------------------------------------------------------
// TransformerDecoderV2 (public)
// ---------------------------------------------------------------------------
pub struct TransformerDecoderV2 {
    token_emb: Array, // (vocab, hidden), float16 — also the output head
    bridge_w: Array,  // (hidden, enc_hidden)
    pub layers: Vec<DecoderLayer>,
    final_norm: Array,
    hidden: i32,
    head_dim: i32,
    rope_theta: f64,
    eps: f32,
}

impl TransformerDecoderV2 {
    pub fn load(weights: &MlxWeights, cfg: &V2Config) -> Result<Self> {
        let dec = &cfg.decoder_config;
        let n_heads = dec.num_attention_heads as i32;
        let head_dim = dec.head_dim as i32;

        let prefix = "transf_decoder._decoder.";

        let token_emb = load_half(
            weights,
            &format!("{}embedding.token_embedding.weight", prefix),
        )?;

        let mut layers = Vec::with_capacity(dec.num_hidden_layers);
        for i in 0..dec.num_hidden_layers {
            let layer_prefix = format!("{}layers.{}.", prefix, i);
            layers.push(DecoderLayer::load(
                weights,
                &layer_prefix,
                n_heads,
                head_dim,
            )?);
        }

        Ok(Self {
            token_emb,
            bridge_w: weights
                .get(&format!("{}encoder_bridge.weight", prefix))?
                .shallow_clone(),
            layers,
            final_norm: weights
                .get(&format!("{}final_norm.weight", prefix))?
                .shallow_clone(),
            hidden: dec.hidden_size as i32,
            head_dim,
            rope_theta: dec.rope_parameters.rope_theta,
            eps: dec.rms_norm_eps as f32,
        })
    }

    /// Start decoding a batch: project the encoder outputs into the decoder
    /// width and pre-compute the cross-attention K/V for all decoder layers.
    /// The results are evaluated here so they are not recomputed inside every
    /// decode step's graph.
    ///
    /// encoder_hs: one (1, T_i, enc_hidden) array per utterance. Shorter
    /// utterances are zero-padded to the longest and masked out.
    pub fn start(&self, encoder_hs: &[Array]) -> DecodeState {
        let lens: Vec<i32> = encoder_hs.iter().map(|h| h.dim(1)).collect();
        let max_len = lens.iter().copied().max().unwrap_or(0);

        let padded: Vec<Array> = encoder_hs
            .iter()
            .map(|h| {
                let pad = max_len - h.dim(1);
                if pad == 0 {
                    h.shallow_clone()
                } else {
                    ops::cat(&[h, &ops::zeros(&[1, pad, h.dim(2)])], 1)
                }
            })
            .collect();
        let refs: Vec<&Array> = padded.iter().collect();
        let memory = ops::linear_no_bias(&ops::cat(&refs, 0), &self.bridge_w);

        let cross_mask = if lens.iter().all(|&l| l == max_len) {
            None
        } else {
            let mut m = vec![0.0f32; lens.len() * max_len as usize];
            for (b, &len) in lens.iter().enumerate() {
                for v in &mut m[b * max_len as usize + len as usize..(b + 1) * max_len as usize] {
                    *v = f32::NEG_INFINITY;
                }
            }
            Some(Array::from_data_f32(
                &m,
                &[lens.len() as i32, 1, 1, max_len],
            ))
        };

        let cross_kv = self
            .layers
            .iter()
            .map(|layer| {
                let (k, v) = layer.cross_attn.project_kv(&memory, self.eps);
                k.eval();
                v.eval();
                (k, v)
            })
            .collect();

        DecodeState {
            self_kv: self.layers.iter().map(|_| None).collect(),
            cross_kv,
            cross_mask,
        }
    }

    /// One greedy-decoding step for a batch of utterances.
    ///
    /// token_ids: the latest token of each utterance, all at `position`.
    /// Returns the argmax next token per utterance.
    /// Argmax is computed on GPU — only one i32 per utterance reaches the CPU.
    pub fn step(&self, state: &mut DecodeState, token_ids: &[i32], position: i32) -> Vec<i32> {
        let batch = token_ids.len() as i32;

        // Token embedding lookup
        let idx = Array::from_slice_i32(token_ids);
        let emb = ops::to_f32(&ops::take(&self.token_emb, &idx, 0)); // (B, hidden)
        let mut hidden = ops::reshape(&emb, &[batch, 1, self.hidden]);

        let (cos, sin) = rope_tables(position, 1, self.head_dim, self.rope_theta);

        for (i, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_cached(
                &hidden,
                &mut state.self_kv[i],
                &state.cross_kv[i],
                state.cross_mask.as_ref(),
                &cos,
                &sin,
                self.eps,
            );
        }

        // Final norm + tied-embedding head
        let hidden = ops::rms_norm(&hidden, &self.final_norm, self.eps);
        // (vocab, hidden) @ (hidden, B) — avoids transposing the embedding table
        let hidden_t = ops::transpose(&ops::reshape(&hidden, &[batch, self.hidden]), &[1, 0]);
        let logits = ops::to_f32(&ops::matmul(&self.token_emb, &ops::to_f16(&hidden_t))); // (vocab, B)

        // Argmax on GPU — transfers B i32s instead of B × 16,384 floats
        let next = ops::argmax(&logits, 0, false).to_vec_u32();

        next.into_iter().map(|t| t as i32).collect()
    }
}
