//! Word timestamp heads of cohere_asr_v2 models (libtorch backend).
//!
//! Two small heads read intermediate encoder states:
//!   - the word timestamp head, a linear CTC classifier over a vocabulary
//!     derived from the tokenizer, on the encoder's 80 ms frames;
//!   - the word boundary head, a dilated-convolution stack over those states
//!     (spread to the 10 ms spectrogram frames) plus the mel features, which
//!     scores a word start and a word end at every spectrogram frame.
//!
//! This module only produces their logits; `crate::align` turns them into
//! word times.

use anyhow::Result;
use tch::Tensor;

use crate::align::ChunkLogits;
use crate::config::V2Config;
use crate::weights::Weights;

const GROUP_NORM_EPS: f64 = 1e-5;

struct BoundaryBlock {
    norm_w: Tensor,
    norm_b: Tensor,
    conv_w: Tensor,
    conv_b: Tensor,
    pw_w: Tensor,
    pw_b: Tensor,
    dilation: i64,
}

impl BoundaryBlock {
    /// x: (1, C, T)
    fn forward(&self, x: &Tensor) -> Tensor {
        let kernel = self.conv_w.size()[2];
        let pad = self.dilation * (kernel / 2);
        let h = x
            .group_norm(
                1,
                Some(&self.norm_w),
                Some(&self.norm_b),
                GROUP_NORM_EPS,
                false,
            )
            .conv1d(
                &self.conv_w,
                Some(&self.conv_b),
                [1],
                [pad],
                [self.dilation],
                1,
            )
            .gelu("none")
            .conv1d(&self.pw_w, Some(&self.pw_b), [1], [0], [1], 1);
        x + h
    }
}

struct BoundaryHead {
    layer: usize,
    enc_proj_w: Tensor,
    enc_proj_b: Tensor,
    /// (subsampling_factor, C): one embedding per spectrogram frame of an
    /// encoder frame.
    subframe: Tensor,
    mel_w: Tensor,
    mel_b: Tensor,
    blocks: Vec<BoundaryBlock>,
    out_w: Tensor,
    out_b: Tensor,
}

impl BoundaryHead {
    fn load(weights: &Weights, layer: usize, dilations: &[usize]) -> Result<Self> {
        let p = "aux_ctc.boundary_head.";
        let get = |name: &str| -> Result<Tensor> {
            Ok(weights.get(&format!("{p}{name}"))?.shallow_clone())
        };
        let blocks = dilations
            .iter()
            .enumerate()
            .map(|(i, &dilation)| {
                Ok(BoundaryBlock {
                    norm_w: get(&format!("blocks.{i}.norm.weight"))?,
                    norm_b: get(&format!("blocks.{i}.norm.bias"))?,
                    conv_w: get(&format!("blocks.{i}.conv.weight"))?,
                    conv_b: get(&format!("blocks.{i}.conv.bias"))?,
                    pw_w: get(&format!("blocks.{i}.pw.weight"))?,
                    pw_b: get(&format!("blocks.{i}.pw.bias"))?,
                    dilation: dilation as i64,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layer,
            enc_proj_w: get("enc_proj.weight")?,
            enc_proj_b: get("enc_proj.bias")?,
            subframe: get("sub")?,
            mel_w: get("mel_proj.weight")?,
            mel_b: get("mel_proj.bias")?,
            blocks,
            out_w: get("out.weight")?,
            out_b: get("out.bias")?,
        })
    }

    /// hidden: (1, T', enc_hidden), mel: (1, n_mels, T) → (T, 2) logits.
    fn forward(&self, hidden: &Tensor, mel: &Tensor) -> Tensor {
        let mel_frames = mel.size()[2];
        // Spread every encoder frame over its spectrogram frames.
        let x = hidden
            .linear(&self.enc_proj_w, Some(&self.enc_proj_b))
            .unsqueeze(2)
            + &self.subframe; // (1, T', factor, C)
        let mut x = x.flatten(1, 2); // (1, T' * factor, C)
        let spread = x.size()[1];
        if spread < mel_frames {
            x = x.constant_pad_nd([0, 0, 0, mel_frames - spread]);
        }
        let x = x.narrow(1, 0, mel_frames).transpose(1, 2); // (1, C, T)
        let kernel = self.mel_w.size()[2];
        let mut x = x + mel.conv1d(&self.mel_w, Some(&self.mel_b), [1], [kernel / 2], [1], 1);
        for block in &self.blocks {
            x = block.forward(&x);
        }
        x.conv1d(&self.out_w, Some(&self.out_b), [1], [0], [1], 1)
            .squeeze_dim(0)
            .transpose(0, 1) // (T, 2)
    }
}

pub struct TimestampHeads {
    ctc_layer: usize,
    /// (enc_hidden, classes) — transposed for `x.matmul(w_t)`.
    ctc_w_t: Tensor,
    ctc_b: Tensor,
    boundary: Option<BoundaryHead>,
}

impl TimestampHeads {
    /// `None` when the checkpoint has no word timestamp head.
    pub fn load(weights: &Weights, cfg: &V2Config) -> Result<Option<Self>> {
        let Some(ctc_layer) = cfg.word_timestamp_layer else {
            return Ok(None);
        };
        let prefix = format!("aux_ctc.heads.{ctc_layer}.net.1.");
        let Some(w) = weights.get_opt(&format!("{prefix}weight")) else {
            return Ok(None);
        };
        let ctc_w_t = w.squeeze_dim(2).transpose(0, 1).contiguous();
        let ctc_b = weights.get(&format!("{prefix}bias"))?.shallow_clone();

        let boundary = match cfg.word_boundary_layer {
            Some(layer)
                if weights
                    .get_opt("aux_ctc.boundary_head.out.weight")
                    .is_some() =>
            {
                Some(BoundaryHead::load(
                    weights,
                    layer,
                    &cfg.word_boundary_dilations,
                )?)
            }
            _ => None,
        };
        Ok(Some(Self {
            ctc_layer,
            ctc_w_t,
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
    pub fn logits(&self, taps: &[Tensor], mel: &Tensor) -> ChunkLogits {
        let ctc = taps[0].squeeze_dim(0).matmul(&self.ctc_w_t) + &self.ctc_b;
        let (ctc_frames, classes) = (ctc.size()[0] as usize, ctc.size()[1] as usize);
        let boundary = self.boundary.as_ref().map(|head| {
            let logits = head.forward(&taps[1], mel).contiguous().view(-1);
            Vec::<f32>::try_from(logits).expect("boundary logits to Vec<f32>")
        });
        ChunkLogits {
            ctc: Vec::<f32>::try_from(ctc.view(-1)).expect("CTC logits to Vec<f32>"),
            ctc_frames,
            classes,
            boundary,
            mel_frames: mel.size()[2] as usize,
        }
    }
}
