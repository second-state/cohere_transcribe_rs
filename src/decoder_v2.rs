/// Transformer decoder for `cohere_asr_v2` (coscribe) checkpoints.
///
/// Architecture:
///   Token embedding (no positional table — positions come from RoPE)
///   encoder_bridge  → Linear(enc_hidden, hidden), applied once to the encoder output
///   DecoderLayer × N
///     ├─ Pre-RMSNorm self-attention  (RoPE, QK-norm, grouped K/V heads, KV cache)
///     ├─ Pre-RMSNorm cross-attention (QK-norm, no RoPE, K/V pre-computed once)
///     └─ Pre-RMSNorm gated FFN       (SiLU)
///   Final RMSNorm → logits via the tied token embedding
use anyhow::Result;
use tch::{Kind, Tensor};

use crate::config::V2Config;
use crate::encoder_v2::{apply_rope, linear, rms_norm, rope_tables, GatedFeedForward};
use crate::weights::Weights;

// ---------------------------------------------------------------------------
// Decoder attention (used for both self-attn and cross-attn)
// ---------------------------------------------------------------------------
struct DecoderAttn {
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    out_w: Tensor,
    q_norm_w: Tensor, // (head_dim,)
    k_norm_w: Tensor,
    n_heads: i64,
    n_kv_heads: i64,
    head_dim: i64,
}

impl DecoderAttn {
    fn load(weights: &Weights, prefix: &str, n_heads: i64, head_dim: i64) -> Result<Self> {
        let w = |n: &str| -> Result<Tensor> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        let k_w = w("k_proj.weight")?;
        // Self-attention shares each K/V head between several query heads;
        // the head count is read off the projection width.
        let n_kv_heads = k_w.size()[0] / head_dim;
        Ok(Self {
            q_w: w("q_proj.weight")?,
            k_w,
            v_w: w("v_proj.weight")?,
            out_w: w("o_proj.weight")?,
            q_norm_w: w("q_norm.weight")?,
            k_norm_w: w("k_norm.weight")?,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Normalised queries for one token: (1, 1, hidden) → (1, H, 1, head_dim).
    fn project_q(&self, hidden: &Tensor, eps: f64) -> Tensor {
        let q = linear(hidden, &self.q_w, None)
            .view([1, 1, self.n_heads, self.head_dim])
            .transpose(1, 2);
        rms_norm(&q, &self.q_norm_w, eps)
    }

    /// Keys (normalised) and values: (1, S, hidden) → (1, H_kv, S, head_dim).
    fn project_kv(&self, source: &Tensor, eps: f64) -> (Tensor, Tensor) {
        let s = source.size()[1];
        let split = |z: Tensor| -> Tensor {
            z.view([1, s, self.n_kv_heads, self.head_dim])
                .transpose(1, 2)
        };
        let k = rms_norm(&split(linear(source, &self.k_w, None)), &self.k_norm_w, eps);
        let v = split(linear(source, &self.v_w, None));
        (k, v)
    }

    /// Attend one query token over k/v and project out: → (1, 1, hidden).
    ///
    /// q: (1, H, 1, head_dim); k, v: (1, H_kv, S, head_dim). Query heads are
    /// regrouped as (1, H_kv, H / H_kv, head_dim) so each group attends over
    /// its shared K/V head without materialising repeated keys.
    fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let group = self.n_heads / self.n_kv_heads;
        let q = q.reshape(&[1, self.n_kv_heads, group, self.head_dim]);
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let out = scores.softmax(-1, Kind::Float).matmul(v);
        let out = out.reshape(&[1, 1, self.n_heads * self.head_dim]);
        linear(&out, &self.out_w, None)
    }
}

// ---------------------------------------------------------------------------
// DecoderLayer
// ---------------------------------------------------------------------------
pub struct DecoderLayer {
    self_norm: Tensor,
    self_attn: DecoderAttn,
    cross_norm: Tensor,
    cross_attn: DecoderAttn,
    ffn_norm: Tensor,
    ffn: GatedFeedForward,
}

impl DecoderLayer {
    fn load(weights: &Weights, prefix: &str, n_heads: i64, head_dim: i64) -> Result<Self> {
        let norm = |n: &str| -> Result<Tensor> {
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
    /// self_k_cache / self_v_cache: accumulated K/V (1, H_kv, T_prev, head_dim)
    /// cross_k / cross_v: encoder K/V (1, H, T_enc, head_dim) — pre-computed once
    /// cos / sin: RoPE rows for this token's position, (1, head_dim)
    ///
    /// Returns (out, new_self_k, new_self_v).
    #[allow(clippy::too_many_arguments)]
    fn forward_cached(
        &self,
        hidden: &Tensor,
        self_k_cache: Option<&Tensor>,
        self_v_cache: Option<&Tensor>,
        cross_k: &Tensor,
        cross_v: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        eps: f64,
    ) -> (Tensor, Tensor, Tensor) {
        // Self-attention with KV cache; cached keys are already rotated.
        let normed = rms_norm(hidden, &self.self_norm, eps);
        let q = apply_rope(&self.self_attn.project_q(&normed, eps), cos, sin);
        let (k_new, v_new) = self.self_attn.project_kv(&normed, eps);
        let k_new = apply_rope(&k_new, cos, sin);

        let (k_full, v_full) = match (self_k_cache, self_v_cache) {
            (Some(kc), Some(vc)) => (Tensor::cat(&[kc, &k_new], 2), Tensor::cat(&[vc, &v_new], 2)),
            _ => (k_new, v_new),
        };
        let hidden = hidden + self.self_attn.attend(&q, &k_full, &v_full);

        // Cross-attention: Q from decoder, K/V from encoder (pre-computed)
        let normed = rms_norm(&hidden, &self.cross_norm, eps);
        let q = self.cross_attn.project_q(&normed, eps);
        let hidden = &hidden + self.cross_attn.attend(&q, cross_k, cross_v);

        // FFN
        let hidden = &hidden + self.ffn.forward(&rms_norm(&hidden, &self.ffn_norm, eps));

        (hidden, k_full, v_full)
    }
}

// ---------------------------------------------------------------------------
// TransformerDecoderV2 (public)
// ---------------------------------------------------------------------------
pub struct TransformerDecoderV2 {
    token_emb: Tensor, // (vocab, hidden) — also the output head
    bridge_w: Tensor,  // (hidden, enc_hidden)
    pub layers: Vec<DecoderLayer>,
    final_norm: Tensor,
    head_dim: i64,
    rope_theta: f64,
    eps: f64,
}

impl TransformerDecoderV2 {
    pub fn load(weights: &Weights, cfg: &V2Config) -> Result<Self> {
        let dec = &cfg.decoder_config;
        let n_heads = dec.num_attention_heads as i64;
        let head_dim = dec.head_dim as i64;

        let prefix = "transf_decoder._decoder.";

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
            token_emb: weights
                .get(&format!("{}embedding.token_embedding.weight", prefix))?
                .shallow_clone(),
            bridge_w: weights
                .get(&format!("{}encoder_bridge.weight", prefix))?
                .shallow_clone(),
            layers,
            final_norm: weights
                .get(&format!("{}final_norm.weight", prefix))?
                .shallow_clone(),
            head_dim,
            rope_theta: dec.rope_parameters.rope_theta,
            eps: dec.rms_norm_eps,
        })
    }

    /// Project the encoder output into the decoder width and pre-compute the
    /// cross-attention K and V for each decoder layer.
    pub fn precompute_cross_kv(&self, encoder_hs: &Tensor) -> Vec<(Tensor, Tensor)> {
        let memory = linear(encoder_hs, &self.bridge_w, None);
        self.layers
            .iter()
            .map(|layer| layer.cross_attn.project_kv(&memory, self.eps))
            .collect()
    }

    /// One greedy-decoding step.
    ///
    /// Returns (logits: Vec<f32> of shape vocab_size, updated self_kv_cache).
    pub fn step(
        &self,
        token_id: i64,
        position: i64,
        self_kv_cache: &[(Option<Tensor>, Option<Tensor>)],
        cross_kv: &[(Tensor, Tensor)],
    ) -> (Vec<f32>, Vec<(Option<Tensor>, Option<Tensor>)>) {
        let ids = Tensor::from_slice(&[token_id]);
        let mut hidden = self.token_emb.index_select(0, &ids).unsqueeze(0); // (1, 1, hidden)

        let (cos, sin) = rope_tables(position, 1, self.head_dim, self.rope_theta);

        let mut new_kv: Vec<(Option<Tensor>, Option<Tensor>)> =
            Vec::with_capacity(self.layers.len());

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
        let hidden = rms_norm(&hidden, &self.final_norm, self.eps);
        let logits = linear(&hidden.squeeze_dim(1), &self.token_emb, None); // (1, vocab)
        let logits_vec: Vec<f32> = Vec::try_from(logits.squeeze()).expect("logits to Vec<f32>");

        (logits_vec, new_kv)
    }
}
