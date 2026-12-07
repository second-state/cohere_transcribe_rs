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
use crate::encoder_v2::{apply_rope, linear, rms_norm, rope_tables};
use crate::weights::{build_parallel, Weights};

// ---------------------------------------------------------------------------
// Helpers
//
// Decoder projections are stored transposed, (in, out), and applied as
// `x.matmul(w_t)`. During decoding x has only a handful of rows (one per
// utterance in the batch); in that regime Accelerate/OpenBLAS run a
// row-vector × matrix product several times faster than F.linear's
// matrix × transposed-matrix form once there is more than one row.
// ---------------------------------------------------------------------------
fn load_transposed(weights: &Weights, name: &str) -> Result<Tensor> {
    Ok(weights.get(name)?.tr().contiguous())
}

// ---------------------------------------------------------------------------
// Gated feed-forward (bias-free): down(silu(gate(x)) * up(x))
// ---------------------------------------------------------------------------
struct DecoderFfn {
    gate_wt: Tensor,
    up_wt: Tensor,
    down_wt: Tensor,
}

impl DecoderFfn {
    fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_wt: load_transposed(weights, &format!("{}gate_proj.weight", prefix))?,
            up_wt: load_transposed(weights, &format!("{}up_proj.weight", prefix))?,
            down_wt: load_transposed(weights, &format!("{}down_proj.weight", prefix))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        (x.matmul(&self.gate_wt).silu() * x.matmul(&self.up_wt)).matmul(&self.down_wt)
    }
}

// ---------------------------------------------------------------------------
// Decoder attention (used for both self-attn and cross-attn)
// ---------------------------------------------------------------------------
struct DecoderAttn {
    q_wt: Tensor, // transposed: (hidden, H * head_dim)
    k_wt: Tensor,
    v_wt: Tensor,
    out_wt: Tensor,
    q_norm_w: Tensor, // (head_dim,)
    k_norm_w: Tensor,
    n_heads: i64,
    n_kv_heads: i64,
    head_dim: i64,
}

impl DecoderAttn {
    fn load(weights: &Weights, prefix: &str, n_heads: i64, head_dim: i64) -> Result<Self> {
        let wt = |n: &str| load_transposed(weights, &format!("{}{}", prefix, n));
        let norm = |n: &str| -> Result<Tensor> {
            Ok(weights.get(&format!("{}{}", prefix, n))?.shallow_clone())
        };
        let k_wt = wt("k_proj.weight")?;
        // Self-attention shares each K/V head between several query heads;
        // the head count is read off the projection width.
        let n_kv_heads = k_wt.size()[1] / head_dim;
        Ok(Self {
            q_wt: wt("q_proj.weight")?,
            k_wt,
            v_wt: wt("v_proj.weight")?,
            out_wt: wt("o_proj.weight")?,
            q_norm_w: norm("q_norm.weight")?,
            k_norm_w: norm("k_norm.weight")?,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Normalised queries for one token: (B, 1, hidden) → (B, H, 1, head_dim).
    fn project_q(&self, hidden: &Tensor, eps: f64) -> Tensor {
        let q = hidden
            .matmul(&self.q_wt)
            .view([-1, 1, self.n_heads, self.head_dim])
            .transpose(1, 2);
        rms_norm(&q, &self.q_norm_w, eps)
    }

    /// Keys (normalised) and values: (B, S, hidden) → (B, H_kv, S, head_dim).
    fn project_kv(&self, source: &Tensor, eps: f64) -> (Tensor, Tensor) {
        let s = source.size()[1];
        let split = |z: Tensor| -> Tensor {
            z.view([-1, s, self.n_kv_heads, self.head_dim])
                .transpose(1, 2)
        };
        let k = rms_norm(&split(source.matmul(&self.k_wt)), &self.k_norm_w, eps);
        let v = split(source.matmul(&self.v_wt));
        (k, v)
    }

    /// Attend one query token over k/v and project out: → (B, 1, hidden).
    ///
    /// q: (B, H, 1, head_dim); k, v: (B, H_kv, S, head_dim). Query heads are
    /// regrouped as (B, H_kv, H / H_kv, head_dim) so each group attends over
    /// its shared K/V head without materialising repeated keys.
    /// mask: optional additive (B, 1, 1, S) mask over the key positions.
    fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let group = self.n_heads / self.n_kv_heads;
        let q = q.reshape(&[-1, self.n_kv_heads, group, self.head_dim]);
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let scores = match mask {
            Some(m) => scores + m,
            None => scores,
        };
        let out = scores.softmax(-1, Kind::Float).matmul(v);
        let out = out.reshape(&[-1, 1, self.n_heads * self.head_dim]);
        out.matmul(&self.out_wt)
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
    ffn: DecoderFfn,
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
        hidden: &Tensor,
        self_kv: &mut Option<(Tensor, Tensor)>,
        cross_kv: &(Tensor, Tensor),
        cross_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        eps: f64,
    ) -> Tensor {
        // Self-attention with KV cache; cached keys are already rotated.
        let normed = rms_norm(hidden, &self.self_norm, eps);
        let q = apply_rope(&self.self_attn.project_q(&normed, eps), cos, sin);
        let (k_new, v_new) = self.self_attn.project_kv(&normed, eps);
        let k_new = apply_rope(&k_new, cos, sin);

        let (k_full, v_full) = match self_kv.take() {
            Some((kc, vc)) => (
                Tensor::cat(&[&kc, &k_new], 2),
                Tensor::cat(&[&vc, &v_new], 2),
            ),
            None => (k_new, v_new),
        };
        let hidden = hidden + self.self_attn.attend(&q, &k_full, &v_full, None);
        *self_kv = Some((k_full, v_full));

        // Cross-attention: Q from decoder, K/V from encoder (pre-computed)
        let normed = rms_norm(&hidden, &self.cross_norm, eps);
        let q = self.cross_attn.project_q(&normed, eps);
        let hidden = &hidden
            + self
                .cross_attn
                .attend(&q, &cross_kv.0, &cross_kv.1, cross_mask);

        // FFN
        &hidden + self.ffn.forward(&rms_norm(&hidden, &self.ffn_norm, eps))
    }
}

/// Decoding state for a batch of utterances.
pub struct DecodeState {
    /// Per decoder layer: self-attention K/V cache, (B, H_kv, T, head_dim).
    self_kv: Vec<Option<(Tensor, Tensor)>>,
    /// Per decoder layer: cross-attention K and V, (B, H, T_enc, head_dim).
    cross_kv: Vec<(Tensor, Tensor)>,
    /// Additive (B, 1, 1, T_enc) mask hiding the padding of shorter
    /// utterances; `None` when every utterance has the same length.
    cross_mask: Option<Tensor>,
}

impl DecodeState {
    /// Keep only the batch rows listed in `keep` (e.g. drop utterances that
    /// have finished), so later steps do not pay for them.
    pub fn retain(&mut self, keep: &[i64]) {
        let idx = Tensor::from_slice(keep);
        let select = |t: &Tensor| t.index_select(0, &idx);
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
/// Largest batch for which the output head runs one matrix × vector product
/// per utterance instead of one matrix × matrix product.
const LOGITS_MV_MAX_BATCH: i64 = 3;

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

        let layers = build_parallel(dec.num_hidden_layers, |i| {
            let layer_prefix = format!("{}layers.{}.", prefix, i);
            DecoderLayer::load(weights, &layer_prefix, n_heads, head_dim)
        })?;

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

    /// Start decoding a batch: project the encoder outputs into the decoder
    /// width and pre-compute the cross-attention K and V for each layer.
    ///
    /// encoder_hs: one (1, T_i, enc_hidden) tensor per utterance. Shorter
    /// utterances are zero-padded to the longest and masked out.
    pub fn start(&self, encoder_hs: &[Tensor]) -> DecodeState {
        let lens: Vec<i64> = encoder_hs.iter().map(|h| h.size()[1]).collect();
        let max_len = lens.iter().copied().max().unwrap_or(0);

        let padded: Vec<Tensor> = encoder_hs
            .iter()
            .map(|h| h.constant_pad_nd([0, 0, 0, max_len - h.size()[1]]))
            .collect();
        let memory = linear(&Tensor::cat(&padded, 0), &self.bridge_w, None);

        let cross_mask = if lens.iter().all(|&l| l == max_len) {
            None
        } else {
            let mut m = vec![0.0f32; lens.len() * max_len as usize];
            for (b, &len) in lens.iter().enumerate() {
                for v in &mut m[b * max_len as usize + len as usize..(b + 1) * max_len as usize] {
                    *v = f32::NEG_INFINITY;
                }
            }
            Some(Tensor::from_slice(&m).view([lens.len() as i64, 1, 1, max_len]))
        };

        DecodeState {
            self_kv: self.layers.iter().map(|_| None).collect(),
            cross_kv: self
                .layers
                .iter()
                .map(|layer| layer.cross_attn.project_kv(&memory, self.eps))
                .collect(),
            cross_mask,
        }
    }

    /// One greedy-decoding step for a batch of utterances.
    ///
    /// token_ids: the latest token of each utterance, all at `position`.
    /// Returns the argmax next token per utterance.
    pub fn step(&self, state: &mut DecodeState, token_ids: &[i64], position: i64) -> Vec<i64> {
        let ids = Tensor::from_slice(token_ids);
        let mut hidden = self.token_emb.index_select(0, &ids).unsqueeze(1); // (B, 1, hidden)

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
        let hidden = rms_norm(&hidden, &self.final_norm, self.eps).squeeze_dim(1); // (B, hidden)
        let batch = token_ids.len() as i64;
        let next = if batch <= LOGITS_MV_MAX_BATCH {
            // One matrix × vector product per utterance: for a few rows this
            // beats a single matrix × matrix product against the 16k-row table.
            let rows: Vec<Tensor> = (0..batch)
                .map(|b| self.token_emb.mv(&hidden.get(b)).argmax(-1, false))
                .collect();
            Tensor::stack(&rows, 0)
        } else {
            linear(&hidden, &self.token_emb, None).argmax(-1, false)
        };

        Vec::try_from(next).expect("argmax to Vec<i64>")
    }
}
