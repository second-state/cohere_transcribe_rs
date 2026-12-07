//! Minimal use of the library: load a model once, transcribe one file.
//!
//!   cargo run --release --example transcribe_file -- <model_dir> <audio_file>
//!
//! Pass the same backend flags and environment as for a normal build.

use anyhow::{Context, Result};
use cohere_transcribe_rs::audio;
use cohere_transcribe_rs::model::{Model, TranscribeOptions};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_dir = args.next().context("usage: <model_dir> <audio_file>")?;
    let audio_file = args.next().context("usage: <model_dir> <audio_file>")?;

    // Loading is the slow part — do it once and reuse the model.
    let model = Model::load(model_dir.as_ref())?;

    // Decode any supported format to 16 kHz mono f32 samples.
    let samples = audio::load_audio(&audio_file, model.mel_cfg.sample_rate)?;

    let text = model.transcribe(
        &samples,
        &TranscribeOptions {
            language: "en",         // or "auto"
            punctuation: true,      // ignored by coscribe models
            transcript_mode: None,  // None = "verbatim"; Some("clean") drops fillers
            max_tokens: 448,        // per audio chunk
            word_timestamps: false, // true + transcribe_detailed() times every word
        },
    )?;

    println!("{text}");
    Ok(())
}
