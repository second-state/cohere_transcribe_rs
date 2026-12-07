use cohere_transcribe_rs::audio;
use cohere_transcribe_rs::model::{Model, TranscribeOptions};

use anyhow::{Context, Result};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "transcribe",
    about = "Cohere Transcribe ASR — Rust implementation",
    long_about = "Transcribe audio files using the Cohere Transcribe models.\n\n\
                  Model weights must be downloaded from HuggingFace, e.g.\n\
                  https://huggingface.co/CohereLabs/cohere-transcribe-03-2026\n\n\
                  For cohere-transcribe-03-2026, run \
                  `python tools/extract_vocab.py --model_dir <model_dir>` once \
                  to generate vocab.json before using this tool. Newer \
                  cohere_asr_v2 (coscribe) models need no extra step."
)]
struct Args {
    /// Path to the model directory (config.json, model.safetensors, and
    /// vocab.json or tokenizer.json + processor_config.json)
    #[arg(short, long)]
    model_dir: PathBuf,

    /// Audio file(s) to transcribe
    #[arg(required = true)]
    audio_files: Vec<PathBuf>,

    /// Language code (en, fr, de, es, it, pt, nl, pl, el, ar, ja, zh, vi, ko),
    /// or "auto" to detect it (cohere_asr_v2 models only)
    #[arg(short, long, default_value = "en")]
    language: String,

    /// Disable punctuation in the output (cohere-transcribe-03-2026 only)
    #[arg(long)]
    no_punctuation: bool,

    /// Transcript style: "verbatim" or "clean" (cohere_asr_v2 models only)
    #[arg(long)]
    transcript_mode: Option<String>,

    /// Maximum number of tokens to generate per audio segment
    #[arg(long, default_value = "448")]
    max_tokens: usize,

    /// Also print the start and end time of every word, one word per line
    /// after the transcript (cohere_asr_v2 models only)
    #[arg(long)]
    word_timestamps: bool,

    /// Log verbosity (-v for debug, -vv for trace)
    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Logging
    let log_level = match args.verbose {
        0 => "warn",
        1 => "info",
        2 => "debug",
        _ => "trace",
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(log_level)),
        )
        .init();

    run(&args)
}

fn run(args: &Args) -> Result<()> {
    let started = std::time::Instant::now();
    let model = Model::load(&args.model_dir)?;
    tracing::info!("Model loaded in {:.3}s", started.elapsed().as_secs_f64());

    model.validate_language(&args.language)?;
    if let Some(mode) = &args.transcript_mode {
        model.validate_transcript_mode(mode)?;
    }

    let opts = TranscribeOptions {
        language: &args.language,
        punctuation: !args.no_punctuation,
        transcript_mode: args.transcript_mode.as_deref(),
        max_tokens: args.max_tokens,
        word_timestamps: args.word_timestamps,
    };

    for audio_path in &args.audio_files {
        if args.audio_files.len() > 1 {
            eprintln!("[{}]", audio_path.display());
        }

        tracing::info!("Loading audio: {:?}", audio_path);
        let samples = audio::load_audio(audio_path, model.mel_cfg.sample_rate)
            .with_context(|| format!("Failed to load audio: {:?}", audio_path))?;
        tracing::info!(
            "Audio loaded: {} samples ({:.2}s)",
            samples.len(),
            samples.len() as f64 / model.mel_cfg.sample_rate as f64
        );

        let started = std::time::Instant::now();
        let result = model.transcribe_detailed(&samples, &opts)?;
        tracing::info!("Transcribed in {:.3}s", started.elapsed().as_secs_f64());
        println!("{}", result.text);
        if let Some(error) = &result.alignment_error {
            tracing::warn!("Word timestamps are incomplete: {}", error);
        }
        // start, end (seconds), word
        for word in result.words.iter().flatten() {
            println!("{:7.2} {:7.2}  {}", word.start, word.end, word.text);
        }
    }
    Ok(())
}
