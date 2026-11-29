//! MLX Transformer decoder for `cohere_asr_v2` (coscribe) checkpoints —
//! mirrors src/decoder_v2.rs using Array + ops::*.
//!
//! Self-attention K/V cache grows by one token per decoding step.
//! Cross-attention K/V are pre-computed once from encoder output and reused.

use anyhow::Result;

use super::array::Array;
use super::encoder_v2::{apply_rope, rope_tables, GatedFeedForward};
use super::ops;
use super::weights::MlxWeights;
use crate::config::V2Config;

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
        let k_w = get("k_proj.weight")?;
        // Self-attention shares each K/V head between several query heads;
        // the head count is read off the projection width.
        let n_kv_heads = k_w.dim(0) / head_dim;
        Ok(Self {
            q_w: get("q_proj.weight")?,
            k_w,
            v_w: get("v_proj.weight")?,
            out_w: get("o_proj.weight")?,
            q_norm_w: get("q_norm.weight")?,
            k_norm_w: get("k_norm.weight")?,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Normalised queries for one token: (1, 1, hidden) → (1, H, 1, head_dim).
    fn project_q(&self, hidden: &Array, eps: f32) -> Array {
        let q = ops::linear_no_bias(hidden, &self.q_w);
        let q = ops::reshape(&q, &[1, self.n_heads, 1, self.head_dim]);
        ops::rms_norm(&q, &self.q_norm_w, eps)
    }

    /// Keys (normalised) and values: (1, S, hidden) → (1, H_kv, S, head_dim).
    fn project_kv(&self, source: &Array, eps: f32) -> (Array, Array) {
        let s = source.dim(1);
        let split = |z: &Array| -> Array {
            let r = ops::reshape(z, &[1, s, self.n_kv_heads, self.head_dim]);
            ops::transpose(&r, &[0, 2, 1, 3])
        };
        let k = split(&ops::linear_no_bias(source, &self.k_w));
        let k = ops::rms_norm(&k, &self.k_norm_w, eps);
        let v = split(&ops::linear_no_bias(source, &self.v_w));
        (k, v)
    }

    /// Attend one query token over k/v and project out: → (1, 1, hidden).
    ///
    /// q: (1, H, 1, head_dim); k, v: (1, H_kv, S, head_dim). Query heads are
    /// regrouped as (1, H_kv, H / H_kv, head_dim) so each group attends over
    /// its shared K/V head without materialising repeated keys.
    fn attend(&self, q: &Array, k: &Array, v: &Array) -> Array {
        let group = self.n_heads / self.n_kv_heads;
        let q = ops::reshape(q, &[1, self.n_kv_heads, group, self.head_dim]);
        let scale = (self.head_dim as f32).powf(-0.5);
        let out = ops::scaled_dot_product_attention(&q, k, v, scale, None);
        let out = ops::reshape(&out, &[1, 1, self.n_heads * self.head_dim]);
        ops::linear_no_bias(&out, &self.out_w)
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
    ffn: GatedFeedForward,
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
            ffn: GatedFeedForward::load(weights, &format!("{}ffn.", prefix))?,
        })
    }

    /// Single-token forward with KV cache.
    ///
    /// hidden: (1, 1, hidden)
    /// self_k_cache / self_v_cache: Option<(1, H_kv, T_prev, head_dim)>
    /// cross_k / cross_v: (1, H, T_enc, head_dim) — pre-computed once
    /// cos / sin: RoPE rows for this token's position, (1, head_dim)
    ///
    /// Returns (out, new_self_k, new_self_v).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached(
        &self,
        hidden: &Array,
        self_k_cache: Option<&Array>,
        self_v_cache: Option<&Array>,
        cross_k: &Array,
        cross_v: &Array,
        cos: &Array,
        sin: &Array,
        eps: f32,
    ) -> (Array, Array, Array) {
        // --- Self-attention (cached keys are already rotated) ---
        let normed = ops::rms_norm(hidden, &self.self_norm, eps);
        let q = apply_rope(&self.self_attn.project_q(&normed, eps), cos, sin);
        let (k_new, v_new) = self.self_attn.project_kv(&normed, eps);
        let k_new = apply_rope(&k_new, cos, sin);

        let (k_full, v_full) = match (self_k_cache, self_v_cache) {
            (Some(kc), Some(vc)) => (
                ops::cat(&[kc, &k_new], 2), // concat along T dim
                ops::cat(&[vc, &v_new], 2),
            ),
            _ => (k_new, v_new),
        };

        let self_out = self.self_attn.attend(&q, &k_full, &v_full);
        let hidden = ops::add(hidden, &self_out);

        // --- Cross-attention ---
        let normed = ops::rms_norm(&hidden, &self.cross_norm, eps);
        let q = self.cross_attn.project_q(&normed, eps);
        let cross_out = self.cross_attn.attend(&q, cross_k, cross_v);
        let hidden = ops::add(&hidden, &cross_out);

        // --- FFN ---
        let ffn_out = self
            .ffn
            .forward(&ops::rms_norm(&hidden, &self.ffn_norm, eps));
        let hidden = ops::add(&hidden, &ffn_out);

        (hidden, k_full, v_full)
    }
}

// ---------------------------------------------------------------------------
// TransformerDecoderV2 (public)
// ---------------------------------------------------------------------------
pub struct TransformerDecoderV2 {
    token_emb: Array, // (vocab, hidden) — also the output head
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

        let token_emb = weights
            .get(&format!("{}embedding.token_embedding.weight", prefix))?
            .shallow_clone();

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

    /// Project the encoder output into the decoder width and pre-compute the
    /// cross-attention K/V for all decoder layers. The results are evaluated
    /// here so they are not recomputed inside every decode step's graph.
    pub fn precompute_cross_kv(&self, encoder_hs: &Array) -> Vec<(Array, Array)> {
        let memory = ops::linear_no_bias(encoder_hs, &self.bridge_w);
        self.layers
            .iter()
            .map(|layer| {
                let (k, v) = layer.cross_attn.project_kv(&memory, self.eps);
                k.eval();
                v.eval();
                (k, v)
            })
            .collect()
    }

    /// One greedy-decoding step.
    ///
    /// Returns (next_token_id, updated self_kv_cache).
    /// Argmax is computed on GPU — only a single i32 is transferred to CPU.
    pub fn step(
        &self,
        token_id: i32,
        position: i32,
        self_kv_cache: &[(Option<Array>, Option<Array>)],
        cross_kv: &[(Array, Array)],
    ) -> (i32, Vec<(Option<Array>, Option<Array>)>) {
        // Token embedding lookup
        let idx = Array::from_slice_i32(&[token_id]);
        let emb = ops::take(&self.token_emb, &idx, 0); // (1, hidden)
        let mut hidden = ops::reshape(&emb, &[1, 1, self.hidden]);

        let (cos, sin) = rope_tables(position, 1, self.head_dim, self.rope_theta);

        let mut new_kv: Vec<(Option<Array>, Option<Array>)> = Vec::with_capacity(self.layers.len());

        for (i, layer) in self.layers.iter().enumerate() {
            let (kc, vc) = &self_kv_cache[i];
            let (ck, cv) = &cross_kv[i];

            let (new_hidden, k_full, v_full) = layer.forward_cached(
                &hidden,
                kc.as_ref(),
                vc.as_ref(),
                ck,
                cv,
                &cos,
                &sin,
                self.eps,
            );
            hidden = new_hidden;
            new_kv.push((Some(k_full), Some(v_full)));
        }

        // Final norm + tied-embedding head
        let hidden = ops::rms_norm(&hidden, &self.final_norm, self.eps);
        // (vocab, hidden) @ (hidden, 1) — avoids transposing the embedding table
        let logits = ops::matmul(&self.token_emb, &ops::reshape(&hidden, &[self.hidden, 1]));
        let logits = ops::reshape(&logits, &[-1]); // (vocab,)

        // Argmax on GPU — transfers a single i32 instead of 16,384 floats
        let next_token = logits.argmax_flat() as i32;

        (next_token, new_kv)
    }
}
