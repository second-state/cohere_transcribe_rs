use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub encoder: EncoderConfig,
    pub transf_decoder: TransfDecoderConfig,
    pub head: HeadConfig,
    pub preprocessor: PreprocessorConfig,
    pub vocab_size: usize,
    pub max_audio_clip_s: f64,
    pub overlap_chunk_second: f64,
    pub sample_rate: usize,
    pub supported_languages: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct EncoderConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ff_expansion_factor: usize,
    pub conv_kernel_size: usize,
    pub dropout: f64,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub feat_in: usize,
    pub pos_emb_max_len: usize,
}

#[derive(Debug, Deserialize)]
pub struct TransfDecoderConfig {
    pub config_dict: DecoderConfigDict,
}

#[derive(Debug, Deserialize)]
pub struct DecoderConfigDict {
    pub hidden_size: usize,
    pub inner_size: usize,
    pub num_attention_heads: usize,
    pub num_layers: usize,
    pub max_sequence_length: usize,
    pub hidden_act: String,
}

#[derive(Debug, Deserialize)]
pub struct HeadConfig {
    pub hidden_size: usize,
    pub num_classes: usize,
}

#[derive(Debug, Deserialize)]
pub struct PreprocessorConfig {
    pub sample_rate: usize,
    pub features: usize,
    pub n_fft: usize,
    pub window_size: f64,
    pub window_stride: f64,
    pub window: String,
    pub normalize: String,
    pub dither: f64,
    pub log: bool,
    pub frame_splicing: usize,
}

impl ModelConfig {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read config.json at {:?}", path))?;
        serde_json::from_str(&content).context("Failed to parse config.json")
    }
}

// ---------------------------------------------------------------------------
// cohere_asr_v2 (coscribe) — HF-style config.json + processor_config.json
// ---------------------------------------------------------------------------

/// True when `config.json` describes a `cohere_asr_v2` model (RoPE + RMSNorm
/// conformer encoder, GQA decoder) rather than the original
/// cohere-transcribe-03-2026 layout.
pub fn is_v2(model_dir: impl AsRef<Path>) -> Result<bool> {
    let path = model_dir.as_ref().join("config.json");
    let content = std::fs::read_to_string(&path)
        .with_context(|| format!("Cannot read config.json at {:?}", path))?;
    let v: serde_json::Value =
        serde_json::from_str(&content).context("Failed to parse config.json")?;
    Ok(v.get("model_type").and_then(|m| m.as_str()) == Some("cohere_asr_v2"))
}

#[derive(Debug, Deserialize)]
pub struct V2Config {
    pub encoder_config: V2EncoderConfig,
    pub decoder_config: V2DecoderConfig,
    pub eos_token_id: i64,
    /// Encoder block whose output the word timestamp (CTC) head reads.
    #[serde(default)]
    pub word_timestamp_layer: Option<usize>,
    /// Encoder block whose output the word boundary head reads.
    #[serde(default)]
    pub word_boundary_layer: Option<usize>,
    #[serde(default = "default_word_boundary_dilations")]
    pub word_boundary_dilations: Vec<usize>,
}

fn default_word_boundary_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}

fn default_subsampling_factor() -> usize {
    8
}

#[derive(Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

#[derive(Debug, Deserialize)]
pub struct V2EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub subsampling_conv_channels: usize,
    pub feed_forward_residual_scale: f64,
}

#[derive(Debug, Deserialize)]
pub struct V2DecoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
}

impl V2Config {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read config.json at {:?}", path))?;
        serde_json::from_str(&content).context("Failed to parse cohere_asr_v2 config.json")
    }
}

#[derive(Debug, Deserialize)]
pub struct ProcessorConfig {
    pub feature_extractor: FeatureExtractorConfig,
    pub prompt_template: Vec<String>,
    pub prompt_slots: PromptSlots,
    /// Spectrogram frames per encoder frame.
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    /// How far (spectrogram frames) the word boundary head may move a word's
    /// start or end from where the word timestamp head puts it.
    #[serde(default = "default_word_boundary_window_frames")]
    pub word_boundary_window_frames: usize,
    /// Score subtracted per spectrogram frame a boundary is moved.
    #[serde(default = "default_word_boundary_penalty")]
    pub word_boundary_penalty: f64,
    /// Shortest word, in spectrogram frames.
    #[serde(default = "default_word_boundary_min_duration_frames")]
    pub word_boundary_min_duration_frames: usize,
}

fn default_word_boundary_window_frames() -> usize {
    48
}

fn default_word_boundary_penalty() -> f64 {
    0.05
}

fn default_word_boundary_min_duration_frames() -> usize {
    6
}

#[derive(Debug, Deserialize)]
pub struct FeatureExtractorConfig {
    pub feature_size: usize,
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemphasis: f64,
    pub dither: f64,
    pub max_audio_clip_s: f64,
    pub overlap_chunk_second: f64,
}

#[derive(Debug, Deserialize)]
pub struct PromptSlots {
    pub language: LanguageSlot,
    pub transcript_mode: TranscriptModeSlot,
}

#[derive(Debug, Deserialize)]
pub struct LanguageSlot {
    pub values: Vec<String>,
    /// Token name substituted when the caller asks for language auto-detection.
    pub auto: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct TranscriptModeSlot {
    pub values: Vec<String>,
    pub default: String,
}

impl ProcessorConfig {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("processor_config.json");
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read processor_config.json at {:?}", path))?;
        serde_json::from_str(&content).context("Failed to parse processor_config.json")
    }
}
