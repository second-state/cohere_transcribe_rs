//! Backend-neutral model wrapper shared by the CLI and the API server.
//!
//! Detects the checkpoint family from `config.json`, loads the matching
//! encoder/decoder for the compiled backend, and runs the full
//! samples → mel → encode → greedy decode → text pipeline, including
//! long-audio chunking.
//!
//! Two checkpoint families are supported:
//!   - v1: CohereLabs/cohere-transcribe-03-2026 (`vocab.json` required)
//!   - v2: `cohere_asr_v2` / coscribe (reads `tokenizer.json` and
//!     `processor_config.json` directly — no Python step)

use std::path::Path;

use anyhow::{Context, Result};

use crate::audio::{self, MelConfig};
use crate::config::{self, ModelConfig, ProcessorConfig, V2Config};
use crate::tokenizer::Tokenizer;

#[cfg(feature = "tch-backend")]
mod backend {
    pub use crate::decoder::TransformerDecoder;
    pub use crate::decoder_v2::TransformerDecoderV2;
    pub use crate::encoder::ConformerEncoder;
    pub use crate::encoder_v2::ConformerEncoderV2;
    pub use crate::inference::{transcribe, transcribe_v2};
    pub use crate::weights::Weights;

    pub const NAME: &str = "libtorch (tch)";

    pub fn init() {}

    /// (1, n_mels, T) mel tensor from flat row-major data.
    pub fn mel_input(flat: &[f32], shape: &[i64]) -> tch::Tensor {
        tch::Tensor::from_slice(flat)
            .reshape(shape)
            .to_kind(tch::Kind::Float)
    }
}

#[cfg(feature = "mlx")]
mod backend {
    pub use crate::mlx::decoder::TransformerDecoder;
    pub use crate::mlx::decoder_v2::TransformerDecoderV2;
    pub use crate::mlx::encoder::ConformerEncoder;
    pub use crate::mlx::encoder_v2::ConformerEncoderV2;
    pub use crate::mlx::inference::{transcribe, transcribe_v2};
    pub use crate::mlx::weights::MlxWeights as Weights;

    pub const NAME: &str = "MLX (Apple Metal)";

    /// Initialise the MLX runtime (GPU by default).
    pub fn init() {
        crate::mlx::stream::init_mlx(true);
    }

    /// (1, n_mels, T) mel array from flat row-major data.
    pub fn mel_input(flat: &[f32], shape: &[i64]) -> crate::mlx::array::Array {
        // Convert shape from i64 (tch convention in audio.rs) to i32 (MLX)
        let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        crate::mlx::array::Array::from_data_f32(flat, &shape_i32)
    }
}

/// Languages written without spaces between words — chunk transcripts are
/// joined without a separator.
const NO_SPACE_LANGS: &[&str] = &["ja", "zh"];

/// Sliding-window size (samples) used to find the quietest split point when
/// chunking long audio.
const MIN_ENERGY_WINDOW_SAMPLES: usize = 1600;

/// Per-request decoding options.
pub struct TranscribeOptions<'a> {
    /// Language code, or "auto" (v2 models only) to let the model detect it.
    pub language: &'a str,
    /// Emit punctuation (v1 models only — v2 models always punctuate).
    pub punctuation: bool,
    /// "verbatim" or "clean" (v2 models only). `None` uses the model default.
    pub transcript_mode: Option<&'a str>,
    /// Maximum number of tokens to generate per audio chunk.
    pub max_tokens: usize,
}

enum Arch {
    V1 {
        encoder: backend::ConformerEncoder,
        decoder: backend::TransformerDecoder,
    },
    V2 {
        encoder: backend::ConformerEncoderV2,
        decoder: backend::TransformerDecoderV2,
        processor: ProcessorConfig,
        eos_id: i64,
    },
}

pub struct Model {
    pub mel_cfg: MelConfig,
    pub tokenizer: Tokenizer,
    pub supported_languages: Vec<String>,
    max_audio_clip_s: f64,
    overlap_chunk_second: f64,
    arch: Arch,
}

impl Model {
    /// Load config, tokenizer and weights from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        anyhow::ensure!(
            model_dir.exists(),
            "Model directory does not exist: {:?}",
            model_dir
        );
        for required in &["config.json", "model.safetensors"] {
            anyhow::ensure!(
                model_dir.join(required).exists(),
                "Missing required file '{}' in {:?}.",
                required,
                model_dir,
            );
        }

        tracing::info!("Backend: {}", backend::NAME);
        if config::is_v2(model_dir)? {
            Self::load_v2(model_dir)
        } else {
            Self::load_v1(model_dir)
        }
    }

    fn load_v1(model_dir: &Path) -> Result<Self> {
        anyhow::ensure!(
            model_dir.join("vocab.json").exists(),
            "Missing required file 'vocab.json' in {:?}. \
             Run `python tools/extract_vocab.py --model_dir {:?}` to generate vocab.json.",
            model_dir,
            model_dir,
        );

        tracing::info!("Loading model config...");
        let cfg = ModelConfig::load(model_dir)?;

        tracing::info!("Loading tokenizer...");
        let tokenizer = Tokenizer::load(model_dir)?;

        let mel_cfg = MelConfig::from_model_config(&cfg);

        backend::init();
        tracing::info!("Loading model weights (this may take a minute)...");
        let weights = backend::Weights::load(model_dir.join("model.safetensors"))?;

        tracing::info!("Building encoder...");
        let encoder = backend::ConformerEncoder::load(&weights, &cfg)
            .context("Failed to load ConformerEncoder")?;

        tracing::info!("Building decoder...");
        let decoder = backend::TransformerDecoder::load(&weights, &cfg)
            .context("Failed to load TransformerDecoder")?;

        Ok(Self {
            mel_cfg,
            tokenizer,
            supported_languages: cfg.supported_languages,
            max_audio_clip_s: cfg.max_audio_clip_s,
            overlap_chunk_second: cfg.overlap_chunk_second,
            arch: Arch::V1 { encoder, decoder },
        })
    }

    fn load_v2(model_dir: &Path) -> Result<Self> {
        for required in &["tokenizer.json", "processor_config.json"] {
            anyhow::ensure!(
                model_dir.join(required).exists(),
                "Missing required file '{}' in {:?}.",
                required,
                model_dir,
            );
        }

        tracing::info!("Loading model config (cohere_asr_v2)...");
        let cfg = V2Config::load(model_dir)?;
        let processor = ProcessorConfig::load(model_dir)?;

        tracing::info!("Loading tokenizer...");
        let tokenizer = Tokenizer::load(model_dir)?;

        let fe = &processor.feature_extractor;
        let mel_cfg = MelConfig::from_feature_extractor(fe);

        backend::init();
        tracing::info!("Loading model weights (this may take a minute)...");
        let weights = backend::Weights::load(model_dir.join("model.safetensors"))?;

        tracing::info!("Building encoder...");
        let encoder = backend::ConformerEncoderV2::load(&weights, &cfg)
            .context("Failed to load ConformerEncoderV2")?;

        tracing::info!("Building decoder...");
        let decoder = backend::TransformerDecoderV2::load(&weights, &cfg)
            .context("Failed to load TransformerDecoderV2")?;

        Ok(Self {
            mel_cfg,
            tokenizer,
            supported_languages: processor.prompt_slots.language.values.clone(),
            max_audio_clip_s: fe.max_audio_clip_s,
            overlap_chunk_second: fe.overlap_chunk_second,
            arch: Arch::V2 {
                encoder,
                decoder,
                eos_id: cfg.eos_token_id,
                processor,
            },
        })
    }

    /// True when the model can detect the spoken language itself
    /// (`--language auto`).
    pub fn supports_auto_language(&self) -> bool {
        match &self.arch {
            Arch::V1 { .. } => false,
            Arch::V2 { processor, .. } => processor.prompt_slots.language.auto.is_some(),
        }
    }

    /// Check that `language` is a supported code (or "auto" where available).
    pub fn validate_language(&self, language: &str) -> Result<()> {
        if language == "auto" && self.supports_auto_language() {
            return Ok(());
        }
        anyhow::ensure!(
            self.supported_languages.iter().any(|l| l == language),
            "Language '{}' is not supported. Supported: {:?}{}",
            language,
            self.supported_languages,
            if self.supports_auto_language() {
                " or 'auto'"
            } else {
                ""
            }
        );
        Ok(())
    }

    /// Check that `mode` is a transcript mode this model understands.
    pub fn validate_transcript_mode(&self, mode: &str) -> Result<()> {
        match &self.arch {
            Arch::V1 { .. } => anyhow::bail!(
                "Transcript modes are only available with cohere_asr_v2 models; \
                 this model does not support '{}'.",
                mode
            ),
            Arch::V2 { processor, .. } => {
                let values = &processor.prompt_slots.transcript_mode.values;
                anyhow::ensure!(
                    values.iter().any(|v| v == mode),
                    "Transcript mode '{}' is not supported. Supported: {:?}",
                    mode,
                    values
                );
                Ok(())
            }
        }
    }

    /// Transcribe 16 kHz mono samples. Audio longer than `max_audio_clip_s`
    /// is split at quiet points and the chunk transcripts are joined.
    pub fn transcribe(&self, samples: &[f32], opts: &TranscribeOptions) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let chunks = self.split_audio_chunks(samples);
        if chunks.len() == 1 {
            return self.transcribe_chunk(samples, opts);
        }

        let mut transcripts: Vec<String> = Vec::new();
        for (start, end) in chunks {
            let t = self.transcribe_chunk(&samples[start..end], opts)?;
            let t = t.trim();
            if !t.is_empty() {
                transcripts.push(t.to_string());
            }
        }

        let separator = if NO_SPACE_LANGS.contains(&opts.language) {
            ""
        } else {
            " "
        };
        Ok(transcripts.join(separator))
    }

    /// Split long audio into consecutive, non-overlapping `(start, end)`
    /// sample ranges of at most `max_audio_clip_s`. Each boundary is placed at
    /// the quietest point within the last `overlap_chunk_second` of the chunk
    /// (despite its name, that setting is a search window, not an overlap),
    /// matching the reference feature extractor.
    fn split_audio_chunks(&self, samples: &[f32]) -> Vec<(usize, usize)> {
        let sr = self.mel_cfg.sample_rate as f64;
        let chunk_size = ((self.max_audio_clip_s * sr).round() as usize).max(1);
        let boundary_context = ((self.overlap_chunk_second * sr).round() as usize).max(1);
        let total = samples.len();

        if total <= chunk_size {
            return vec![(0, total)];
        }

        let mut chunks = Vec::new();
        let mut idx = 0;
        while idx < total {
            if idx + chunk_size >= total {
                chunks.push((idx, total));
                break;
            }

            let search_end = idx + chunk_size;
            let search_start = search_end.saturating_sub(boundary_context).max(idx);
            let split_point = if search_end <= search_start {
                search_end
            } else {
                find_split_point_energy(samples, search_start, search_end)
            };

            let split_point = split_point.min(total).max(idx + 1);
            chunks.push((idx, split_point));
            idx = split_point;
        }
        chunks
    }

    fn transcribe_chunk(&self, samples: &[f32], opts: &TranscribeOptions) -> Result<String> {
        tracing::debug!("Computing mel features for {} samples...", samples.len());
        let dithered = add_dither(samples, self.mel_cfg.dither as f32, samples.len() as u64);
        let mel = audio::compute_mel_features(&dithered, &self.mel_cfg);
        let (flat, shape) = audio::mel_to_tensor_data(&mel);
        tracing::debug!("Mel features shape: {:?}", shape);
        let mel_input = backend::mel_input(&flat, &shape);

        match &self.arch {
            Arch::V1 { encoder, decoder } => backend::transcribe(
                &mel_input,
                encoder,
                decoder,
                &self.tokenizer,
                opts.language,
                opts.punctuation,
                opts.max_tokens,
            ),
            Arch::V2 {
                encoder,
                decoder,
                processor,
                eos_id,
            } => {
                let slots = &processor.prompt_slots;
                let language = match (opts.language, &slots.language.auto) {
                    ("auto", Some(auto_token)) => auto_token.as_str(),
                    (lang, _) => lang,
                };
                let mode = opts
                    .transcript_mode
                    .unwrap_or(&slots.transcript_mode.default);
                let prompt =
                    self.tokenizer
                        .build_prompt_v2(&processor.prompt_template, language, mode)?;
                backend::transcribe_v2(
                    &mel_input,
                    encoder,
                    decoder,
                    &self.tokenizer,
                    &prompt,
                    *eos_id,
                    opts.max_tokens,
                )
            }
        }
    }
}

/// Start index of the lowest-RMS window in `samples[start..end]`.
fn find_split_point_energy(samples: &[f32], start: usize, end: usize) -> usize {
    let segment = &samples[start..end];
    if segment.len() <= MIN_ENERGY_WINDOW_SAMPLES {
        return (start + end) / 2;
    }

    let mut min_energy = f64::INFINITY;
    let mut quietest = start;
    let upper = segment.len() - MIN_ENERGY_WINDOW_SAMPLES;
    for i in (0..upper).step_by(MIN_ENERGY_WINDOW_SAMPLES) {
        let window = &segment[i..i + MIN_ENERGY_WINDOW_SAMPLES];
        let energy = (window.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / window.len() as f64)
            .sqrt();
        if energy < min_energy {
            min_energy = energy;
            quietest = start + i;
        }
    }
    quietest
}

/// Simple deterministic dithering (matches the Python model's seeded approach).
fn add_dither(samples: &[f32], dither: f32, seed: u64) -> Vec<f32> {
    if dither == 0.0 {
        return samples.to_vec();
    }
    // Simple LCG pseudo-random for reproducibility
    let mut rng = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut out = samples.to_vec();
    for s in out.iter_mut() {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (rng >> 33) as f32 / (1u64 << 31) as f32;
        // Box-Muller transform for Gaussian noise
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = (rng >> 33) as f32 / (1u64 << 31) as f32;
        let noise = (-2.0 * u.max(1e-38).ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos();
        *s += dither * noise;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_point_lands_on_the_quietest_window() {
        let mut samples = vec![0.5f32; 16000];
        for s in &mut samples[8000..9600] {
            *s = 0.0;
        }
        assert_eq!(find_split_point_energy(&samples, 0, 16000), 8000);
        assert_eq!(find_split_point_energy(&samples, 4800, 16000), 8000);
    }

    #[test]
    fn split_point_falls_back_to_midpoint_for_short_segments() {
        let samples = vec![0.5f32; 16000];
        assert_eq!(find_split_point_energy(&samples, 1000, 2000), 1500);
    }
}
