//! Word timestamp heads of cohere_asr_v2 models (MLX backend) — mirrors
//! src/timestamps_v2.rs in MLX's channels-last layout.

use anyhow::Result;

use super::array::Array;
use super::ops;
use super::weights::MlxWeights;
use crate::align::ChunkLogits;
use crate::config::V2Config;

const GROUP_NORM_EPS: f32 = 1e-5;

/// PyTorch Conv1d weight (O, I, k) → MLX (O, k, I).
fn pt_conv1d_to_mlx(w: &Array) -> Array {
    let w = ops::transpose(w, &[0, 2, 1]);
    w.eval();
    w
}

/// GroupNorm with one group over a (1, T, C) input: statistics over all of
/// T and C, then a per-channel affine.
fn group_norm_1(x: &Array, weight: &Array, bias: &Array) -> Array {
    let mean = ops::mean(x, &[1, 2], true);
    let centered = ops::sub(x, &mean);
    let var = ops::mean(&ops::mul(&centered, &centered), &[1, 2], true);
    let eps = Array::from_slice_f32(&[GROUP_NORM_EPS]);
    let normed = ops::mul(&centered, &ops::rsqrt(&ops::add(&var, &eps)));
    ops::add(&ops::mul(&normed, weight), bias)
}

struct BoundaryBlock {
    norm_w: Array,
    norm_b: Array,
    conv_w: Array,
    conv_b: Array,
    pw_w: Array,
    pw_b: Array,
    dilation: i32,
}

impl BoundaryBlock {
    /// x: (1, T, C)
    fn forward(&self, x: &Array) -> Array {
        let kernel = self.conv_w.dim(1);
        let pad = self.dilation * (kernel / 2);
        let h = group_norm_1(x, &self.norm_w, &self.norm_b);
        let h = ops::conv1d_dilated(&h, &self.conv_w, 1, pad, self.dilation, 1);
        let h = ops::gelu(&ops::add(&h, &self.conv_b));
        let h = ops::linear(&h, &self.pw_w, &self.pw_b);
        ops::add(x, &h)
    }
}

struct BoundaryHead {
    layer: usize,
    enc_proj_w: Array,
    enc_proj_b: Array,
    /// (subsampling_factor, C)
    subframe: Array,
    mel_w: Array,
    mel_b: Array,
    blocks: Vec<BoundaryBlock>,
    out_w: Array,
    out_b: Array,
}

impl BoundaryHead {
    fn load(weights: &MlxWeights, layer: usize, dilations: &[usize]) -> Result<Self> {
        let p = "aux_ctc.boundary_head.";
        let get = |name: &str| -> Result<Array> {
            Ok(weights.get(&format!("{p}{name}"))?.shallow_clone())
        };
        // A 1×1 convolution weight (O, I, 1) as a linear weight (O, I).
        let pointwise = |name: &str| -> Result<Array> {
            let w = get(name)?;
            Ok(ops::reshape(&w, &[w.dim(0), w.dim(1)]))
        };
        let blocks = dilations
            .iter()
            .enumerate()
            .map(|(i, &dilation)| {
                Ok(BoundaryBlock {
                    norm_w: get(&format!("blocks.{i}.norm.weight"))?,
                    norm_b: get(&format!("blocks.{i}.norm.bias"))?,
                    conv_w: pt_conv1d_to_mlx(&get(&format!("blocks.{i}.conv.weight"))?),
                    conv_b: get(&format!("blocks.{i}.conv.bias"))?,
                    pw_w: pointwise(&format!("blocks.{i}.pw.weight"))?,
                    pw_b: get(&format!("blocks.{i}.pw.bias"))?,
                    dilation: dilation as i32,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layer,
            enc_proj_w: get("enc_proj.weight")?,
            enc_proj_b: get("enc_proj.bias")?,
            subframe: get("sub")?,
            mel_w: pt_conv1d_to_mlx(&get("mel_proj.weight")?),
            mel_b: get("mel_proj.bias")?,
            blocks,
            out_w: pointwise("out.weight")?,
            out_b: get("out.bias")?,
        })
    }

    /// hidden: (1, T', enc_hidden), mel: (1, n_mels, T) → (T, 2) logits.
    fn forward(&self, hidden: &Array, mel: &Array) -> Array {
        let mel_frames = mel.dim(2);
        let channels = self.subframe.dim(1);
        // Spread every encoder frame over its spectrogram frames.
        let x = ops::linear(hidden, &self.enc_proj_w, &self.enc_proj_b);
        let x = ops::add(&ops::expand_dims(&x, &[2]), &self.subframe); // (1, T', factor, C)
        let spread = x.dim(1) * x.dim(2);
        let mut x = ops::reshape(&x, &[1, spread, channels]);
        if spread < mel_frames {
            let pad = ops::zeros(&[1, mel_frames - spread, channels]);
            x = ops::cat(&[&x, &pad], 1);
        } else if spread > mel_frames {
            x = ops::slice(&x, &[0, 0, 0], &[1, mel_frames, channels]);
        }
        let mel_nlc = ops::transpose(mel, &[0, 2, 1]);
        let kernel = self.mel_w.dim(1);
        let mel_proj = ops::conv1d(&mel_nlc, &self.mel_w, 1, kernel / 2, 1);
        let mut x = ops::add(&x, &ops::add(&mel_proj, &self.mel_b));
        for block in &self.blocks {
            x = block.forward(&x);
        }
        let logits = ops::linear(&x, &self.out_w, &self.out_b); // (1, T, 2)
        ops::reshape(&logits, &[mel_frames, 2])
    }
}

pub struct TimestampHeads {
    ctc_layer: usize,
    /// (classes, enc_hidden)
    ctc_w: Array,
    ctc_b: Array,
    boundary: Option<BoundaryHead>,
}

impl TimestampHeads {
    /// `None` when the checkpoint has no word timestamp head.
    pub fn load(weights: &MlxWeights, cfg: &V2Config) -> Result<Option<Self>> {
        let Some(ctc_layer) = cfg.word_timestamp_layer else {
            return Ok(None);
        };
        let prefix = format!("aux_ctc.heads.{ctc_layer}.net.1.");
        let Ok(w) = weights.get(&format!("{prefix}weight")) else {
            return Ok(None);
        };
        let ctc_w = ops::reshape(w, &[w.dim(0), w.dim(1)]);
        let ctc_b = weights.get(&format!("{prefix}bias"))?.shallow_clone();

        let boundary = match cfg.word_boundary_layer {
            Some(layer) if weights.get("aux_ctc.boundary_head.out.weight").is_ok() => Some(
                BoundaryHead::load(weights, layer, &cfg.word_boundary_dilations)?,
            ),
            _ => None,
        };
        Ok(Some(Self {
            ctc_layer,
            ctc_w,
            ctc_b,
            boundary,
        }))
    }

    /// Encoder blocks whose outputs `logits` needs, in the order it expects.
    pub fn tap_layers(&self) -> Vec<usize> {
        let mut layers = vec![self.ctc_layer];
        layers.extend(self.boundary.as_ref().map(|b| b.layer));
        layers
    }

    /// taps: outputs of the `tap_layers` encoder blocks, each (1, T', hidden);
    /// mel: (1, n_mels, T).
    pub fn logits(&self, taps: &[Array], mel: &Array) -> ChunkLogits {
        let ctc = ops::linear(&taps[0], &self.ctc_w, &self.ctc_b); // (1, T', classes)
        let (ctc_frames, classes) = (ctc.dim(1) as usize, ctc.dim(2) as usize);
        let boundary = self
            .boundary
            .as_ref()
            .map(|head| head.forward(&taps[1], mel).to_vec_f32());
        ChunkLogits {
            ctc: ctc.to_vec_f32(),
            ctc_frames,
            classes,
            boundary,
            mel_frames: mel.dim(2) as usize,
        }
    }
}
