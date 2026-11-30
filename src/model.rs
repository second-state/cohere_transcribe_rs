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

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result};

pub use crate::align::Word;
use crate::align::{self, AlignSettings, Aligner, ChunkLogits};
use crate::audio::{self, MelConfig};
use crate::config::{self, ModelConfig, ProcessorConfig, V2Config};
use crate::tokenizer::Tokenizer;

#[cfg(feature = "tch-backend")]
mod backend {
    pub use crate::decoder::TransformerDecoder;
    pub use crate::decoder_v2::TransformerDecoderV2;
    pub use crate::encoder::ConformerEncoder;
    pub use crate::encoder_v2::ConformerEncoderV2;
    pub use crate::inference::{decode_v2, encode_v2, transcribe};
    pub use crate::timestamps_v2::TimestampHeads;
    pub use crate::weights::Weights;

    pub const NAME: &str = "libtorch (tch)";

    pub fn load_weights_v2(path: &std::path::Path) -> anyhow::Result<Weights> {
        Weights::load(path)
    }

    pub fn init() {}

    pub type MelInput = tch::Tensor;

    /// (1, n_mels, T) mel tensor from flat row-major data.
    pub fn mel_input(flat: &[f32], shape: &[i64]) -> MelInput {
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
    pub use crate::mlx::inference::{decode_v2, encode_v2, transcribe};
    pub use crate::mlx::timestamps_v2::TimestampHeads;
    pub use crate::mlx::weights::MlxWeights as Weights;

    pub const NAME: &str = "MLX (Apple Metal)";

    /// The v2 decoder keeps its projections in float16, so its tensors are
    /// left lazy rather than materialised as F32 first.
    pub fn load_weights_v2(path: &std::path::Path) -> anyhow::Result<Weights> {
        Weights::load_with_lazy(path, |name| name.starts_with("transf_decoder."))
    }

    /// Initialise the MLX runtime (GPU by default).
    pub fn init() {
        crate::mlx::stream::init_mlx(true);
    }

    pub type MelInput = crate::mlx::array::Array;

    /// (1, n_mels, T) mel array from flat row-major data.
    pub fn mel_input(flat: &[f32], shape: &[i64]) -> MelInput {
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

/// Most chunks of one recording decoded together (v2 models). Each decoder
/// step costs one pass over the decoder weights regardless of batch size, so
/// decoding a long recording's chunks in lock-step is far cheaper than
/// decoding them one after another.
const MAX_DECODE_BATCH: usize = 16;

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
    /// Also time every word (v2 models with timestamp heads only). Used by
    /// `Model::transcribe_detailed`; adds a little work per chunk.
    pub word_timestamps: bool,
}

impl Default for TranscribeOptions<'_> {
    /// English, punctuated, the model's default transcript mode, up to 448
    /// tokens per chunk, no word timestamps.
    fn default() -> Self {
        Self {
            language: "en",
            punctuation: true,
            transcript_mode: None,
            max_tokens: 448,
            word_timestamps: false,
        }
    }
}

/// Result of `Model::transcribe_detailed`.
#[derive(Debug, Clone)]
pub struct Transcription {
    pub text: String,
    /// Start and end of every word, in seconds — `Some` when
    /// `TranscribeOptions::word_timestamps` was set. Words that are only
    /// punctuation are left out.
    pub words: Option<Vec<Word>>,
    /// Why words are missing from `words`, if the alignment of a chunk
    /// failed (the transcript itself is unaffected).
    pub alignment_error: Option<String>,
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
        /// Word timestamp heads, when the checkpoint has them.
        heads: Option<backend::TimestampHeads>,
    },
}

pub struct Model {
    pub mel_cfg: MelConfig,
    pub tokenizer: Tokenizer,
    pub supported_languages: Vec<String>,
    max_audio_clip_s: f64,
    overlap_chunk_second: f64,
    arch: Arch,
    model_dir: PathBuf,
    /// Built on the first word-timestamp request.
    aligner: OnceLock<Aligner>,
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
            model_dir: model_dir.to_path_buf(),
            aligner: OnceLock::new(),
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
        let weights = backend::load_weights_v2(&model_dir.join("model.safetensors"))?;

        tracing::info!("Building encoder...");
        let encoder = backend::ConformerEncoderV2::load(&weights, &cfg)
            .context("Failed to load ConformerEncoderV2")?;

        tracing::info!("Building decoder...");
        let decoder = backend::TransformerDecoderV2::load(&weights, &cfg)
            .context("Failed to load TransformerDecoderV2")?;

        let heads = backend::TimestampHeads::load(&weights, &cfg)
            .context("Failed to load the word timestamp heads")?;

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
                heads,
            },
            model_dir: model_dir.to_path_buf(),
            aligner: OnceLock::new(),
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

    /// True when the model can time words (`TranscribeOptions::word_timestamps`).
    pub fn supports_word_timestamps(&self) -> bool {
        matches!(&self.arch, Arch::V2 { heads: Some(_), .. })
    }

    fn aligner(&self) -> Result<&Aligner> {
        if let Some(aligner) = self.aligner.get() {
            return Ok(aligner);
        }
        let aligner = Aligner::load(&self.model_dir)?;
        Ok(self.aligner.get_or_init(|| aligner))
    }

    /// Transcribe 16 kHz mono samples. Audio longer than `max_audio_clip_s`
    /// is split at quiet points and the chunk transcripts are joined.
    pub fn transcribe(&self, samples: &[f32], opts: &TranscribeOptions) -> Result<String> {
        Ok(self.transcribe_detailed(samples, opts)?.text)
    }

    /// As `transcribe`, also returning word timestamps when
    /// `opts.word_timestamps` is set.
    pub fn transcribe_detailed(
        &self,
        samples: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<Transcription> {
        if opts.word_timestamps {
            anyhow::ensure!(
                self.supports_word_timestamps(),
                "Word timestamps need a cohere_asr_v2 model with a word timestamp head; \
                 this model has none."
            );
        }
        if samples.is_empty() {
            return Ok(Transcription {
                text: String::new(),
                words: opts.word_timestamps.then(Vec::new),
                alignment_error: None,
            });
        }

        let chunks = self.split_audio_chunks(samples);

        let mut transcripts: Vec<String> = Vec::with_capacity(chunks.len());
        // Timestamp head outputs per chunk (word timestamps only).
        let mut chunk_logits: Vec<ChunkLogits> = Vec::new();
        match &self.arch {
            Arch::V1 { encoder, decoder } => {
                for &(start, end) in &chunks {
                    transcripts.push(backend::transcribe(
                        &self.mel_input(&samples[start..end]),
                        encoder,
                        decoder,
                        &self.tokenizer,
                        opts.language,
                        opts.punctuation,
                        opts.max_tokens,
                    )?);
                }
            }
            Arch::V2 {
                encoder,
                decoder,
                processor,
                eos_id,
                heads,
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
                let heads = heads.as_ref().filter(|_| opts.word_timestamps);

                // Per group of chunks: mel features for all chunks in parallel
                // on CPU threads, then encode chunk by chunk, then decode the
                // whole group in one batch.
                for group in chunks.chunks(MAX_DECODE_BATCH) {
                    let mels = self.mel_features_parallel(samples, group);
                    let mut encoder_hs = Vec::with_capacity(mels.len());
                    for (flat, shape) in &mels {
                        let mel = backend::mel_input(flat, shape);
                        let (hs, logits) = backend::encode_v2(&mel, encoder, heads);
                        encoder_hs.push(hs);
                        chunk_logits.extend(logits);
                    }
                    transcripts.extend(backend::decode_v2(
                        &encoder_hs,
                        decoder,
                        &self.tokenizer,
                        &prompt,
                        *eos_id,
                        opts.max_tokens,
                    )?);
                }
            }
        }

        let parts: Vec<&str> = transcripts
            .iter()
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .collect();
        // Chinese and Japanese are written without spaces. When the model
        // detected the language itself, the script of the text decides.
        let no_space = NO_SPACE_LANGS.contains(&opts.language)
            || (opts.language == "auto" && align::is_chinese_or_japanese_script(&parts.concat()));
        let text = parts.join(if no_space { "" } else { " " });

        let (mut words, mut alignment_error) = (None, None);
        if let (true, Arch::V2 { processor, .. }) = (opts.word_timestamps, &self.arch) {
            let started = std::time::Instant::now();
            let aligner = self.aligner()?;
            let settings = AlignSettings::from_processor(processor);
            let aligned = align_chunks(aligner, &settings, &transcripts, &chunk_logits, no_space)?;

            let mut all_words = Vec::new();
            let mut errors: Vec<String> = Vec::new();
            // Chunks are consecutive: each starts where the previous ended.
            let mut offset = 0.0;
            for ((chunk_words, error), logits) in aligned.into_iter().zip(&chunk_logits) {
                all_words.extend(align::offset_words(chunk_words, offset));
                errors.extend(error);
                offset += logits.mel_frames as f64 * settings.hop_seconds;
            }
            tracing::debug!(
                "timing: align {:.1} ms, {} words",
                started.elapsed().as_secs_f64() * 1e3,
                all_words.len()
            );
            words = Some(all_words);
            alignment_error = (!errors.is_empty()).then(|| errors.join(" "));
        }

        Ok(Transcription {
            text,
            words,
            alignment_error,
        })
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

    /// Mel features for one chunk, as the backend's (1, n_mels, T) input.
    fn mel_input(&self, samples: &[f32]) -> backend::MelInput {
        let (flat, shape) = mel_features(&self.mel_cfg, samples, false);
        backend::mel_input(&flat, &shape)
    }

    /// Mel features for several chunks, computed on one thread per chunk.
    fn mel_features_parallel(
        &self,
        samples: &[f32],
        chunks: &[(usize, usize)],
    ) -> Vec<(Vec<f32>, Vec<i64>)> {
        let mel_cfg = &self.mel_cfg;
        if chunks.len() == 1 {
            let (start, end) = chunks[0];
            return vec![mel_features(mel_cfg, &samples[start..end], true)];
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .iter()
                .map(|&(start, end)| {
                    scope.spawn(move || mel_features(mel_cfg, &samples[start..end], true))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("mel feature thread panicked"))
                .collect()
        })
    }
}

/// Mel features for one chunk as flat row-major data plus its
/// (1, n_mels, T) shape. Pure CPU work, safe to run on any thread.
///
/// The STFT yields one frame more than fits inside the audio; the reference
/// zeroes it and masks it out of the encoder. With `valid_frames_only` the
/// frame is dropped instead, which gives the encoder the same view (a zero
/// frame and convolution padding are indistinguishable) without a mask.
fn mel_features(
    mel_cfg: &MelConfig,
    samples: &[f32],
    valid_frames_only: bool,
) -> (Vec<f32>, Vec<i64>) {
    tracing::debug!("Computing mel features for {} samples...", samples.len());
    let started = std::time::Instant::now();
    let dithered = crate::dither::add_dither(samples, mel_cfg.dither as f32);
    let mut mel = audio::compute_mel_features(&dithered, mel_cfg);
    if valid_frames_only {
        let valid = (samples.len() / mel_cfg.hop_length).max(1);
        for row in mel.iter_mut() {
            row.truncate(valid);
        }
    }
    let (flat, shape) = audio::mel_to_tensor_data(&mel);
    tracing::debug!("Mel features shape: {:?}", shape);
    tracing::debug!(
        "timing: mel {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    (flat, shape)
}

/// Align every chunk's transcript to its timestamp logits, one thread per
/// chunk (pure CPU work).
fn align_chunks(
    aligner: &Aligner,
    settings: &AlignSettings,
    transcripts: &[String],
    chunk_logits: &[ChunkLogits],
    no_space: bool,
) -> Result<Vec<(Vec<Word>, Option<String>)>> {
    let align_one = |text: &String, logits: &ChunkLogits| {
        aligner.align_chunk(text.trim(), no_space, logits, settings)
    };
    if transcripts.len() == 1 {
        return Ok(vec![align_one(&transcripts[0], &chunk_logits[0])?]);
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = transcripts
            .iter()
            .zip(chunk_logits)
            .map(|(text, logits)| scope.spawn(move || align_one(text, logits)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("alignment thread panicked"))
            .collect()
    })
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
