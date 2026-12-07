//! OpenAI-compatible transcription API server.
//!
//! Loads the model once at startup, then serves:
//!   POST /v1/audio/transcriptions   — OpenAI-compatible multipart upload
//!   GET  /health                    — liveness probe
//!
//! Usage:
//!   transcribe-server --model-dir models/cohere-transcribe-03-2026
//!   transcribe-server --model-dir models/... --host 127.0.0.1 --port 8080
//!
//! Compatible with OpenAI clients — drop-in replacement for the Whisper API.

use std::io::Write as _;
use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::{
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use serde::Serialize;
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use cohere_transcribe_rs::audio;
use cohere_transcribe_rs::model::{Model, TranscribeOptions};

// ─────────────────────────────────────────────────────────────────────────────
// CLI
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(
    name = "transcribe-server",
    version,
    about = "OpenAI-compatible transcription API server",
    long_about = "Serves the Cohere Transcribe model as an OpenAI-compatible REST API.\n\n\
                  Compatible endpoint: POST /v1/audio/transcriptions\n\n\
                  Drop-in replacement for OpenAI Whisper API — works with any OpenAI client."
)]
struct Args {
    /// Path to the model directory
    #[arg(short, long)]
    model_dir: std::path::PathBuf,

    /// Host address to bind
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Port to listen on
    #[arg(short, long, default_value = "8080")]
    port: u16,

    /// Default language when the client does not specify one
    #[arg(short, long, default_value = "en")]
    language: String,

    /// Maximum tokens to generate per audio segment
    #[arg(long, default_value = "448")]
    max_tokens: usize,

    /// Largest accepted upload, in MB
    #[arg(long, default_value = "256")]
    max_upload_mb: usize,

    /// Log verbosity (-v for info, -vv for debug)
    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,
}

// ─────────────────────────────────────────────────────────────────────────────
// Shared model state
// ─────────────────────────────────────────────────────────────────────────────

/// All model components needed to run inference.
/// Wrapped in Arc<Mutex<_>> so concurrent requests serialize through one model.
struct ModelState {
    model: Model,
    default_language: String,
    max_tokens: usize,
}

type SharedState = Arc<Mutex<ModelState>>;

// ─────────────────────────────────────────────────────────────────────────────
// OpenAI API types
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Serialize)]
struct VerboseTranscriptionResponse {
    task: &'static str,
    language: String,
    duration: f64,
    text: String,
    segments: Vec<Segment>,
    /// Present when the request asked for `timestamp_granularities[]=word`.
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<WordTimestamp>>,
}

#[derive(Serialize)]
struct WordTimestamp {
    word: String,
    start: f64,
    end: f64,
}

#[derive(Serialize)]
struct Segment {
    id: u32,
    seek: u32,
    start: f64,
    end: f64,
    text: String,
    tokens: Vec<u32>,
    temperature: f64,
    avg_logprob: f64,
    compression_ratio: f64,
    no_speech_prob: f64,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

/// An error response: HTTP 500 for failures, 400 for invalid requests.
struct AppError {
    status: StatusCode,
    error: anyhow::Error,
}

impl AppError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error: anyhow::anyhow!(message.into()),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (self.status, format!("Error: {:#}", self.error)).into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error: e.into(),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Handlers
// ─────────────────────────────────────────────────────────────────────────────

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

/// POST /v1/audio/transcriptions
///
/// Accepts multipart/form-data with these fields (OpenAI compatible):
///   file            — audio bytes (required)
///   model           — model name (required by spec; any string accepted)
///   language        — ISO-639-1 code, e.g. "en" (optional)
///   response_format — "json" | "text" | "verbose_json" | "srt" | "vtt" (optional, default "json")
///   timestamp_granularities[] — "word" adds a `words` array with the start
///                     and end of every word; needs response_format
///                     "verbose_json" (optional; "segment" is accepted)
///   temperature     — float (optional, ignored — always greedy)
///   prompt          — string (optional, ignored)
async fn transcribe_audio(
    State(state): State<SharedState>,
    mut multipart: Multipart,
) -> Result<Response, AppError> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut language: Option<String> = None;
    let mut response_format = "json".to_string();
    let mut word_timestamps = false;
    let punctuation = true;

    // Parse multipart fields
    while let Some(field) = multipart.next_field().await? {
        match field.name() {
            Some("file") => {
                filename = field.file_name().map(|s| s.to_string());
                audio_bytes = Some(field.bytes().await?.to_vec());
            }
            Some("language") => {
                language = Some(field.text().await?);
            }
            Some("response_format") => {
                response_format = field.text().await?;
            }
            // OpenAI clients repeat the field once per granularity.
            Some("timestamp_granularities[]") | Some("timestamp_granularities") => {
                let value = field.text().await?;
                for granularity in value.split(',').map(str::trim) {
                    match granularity {
                        "word" => word_timestamps = true,
                        "segment" | "" => {}
                        other => {
                            return Err(AppError::bad_request(format!(
                                "Unsupported timestamp granularity '{other}'. \
                                 Supported: 'word', 'segment'."
                            )))
                        }
                    }
                }
            }
            Some("temperature") | Some("prompt") | Some("model") => {
                // Consume and ignore
                let _ = field.bytes().await?;
            }
            _ => {
                let _ = field.bytes().await?;
            }
        }
    }

    let audio_data = audio_bytes
        .ok_or_else(|| AppError::bad_request("Missing required field 'file' in multipart form"))?;
    if word_timestamps && response_format != "verbose_json" {
        return Err(AppError::bad_request(
            "timestamp_granularities[]=word requires response_format=verbose_json",
        ));
    }

    // Write audio bytes to a temporary file so the audio loader can read it
    let ext = filename
        .as_deref()
        .and_then(|f| f.rsplit('.').next())
        .unwrap_or("wav");
    let mut tmp = tempfile::Builder::new()
        .suffix(&format!(".{}", ext))
        .tempfile()?;
    tmp.write_all(&audio_data)?;
    let tmp_path = tmp.path().to_path_buf();

    // Run inference (acquires the model lock)
    let state = state.lock().await;
    let lang = language
        .as_deref()
        .unwrap_or(&state.default_language)
        .to_string();

    // Validate language
    state
        .model
        .validate_language(&lang)
        .map_err(|e| AppError::bad_request(format!("{e:#}")))?;
    if word_timestamps && !state.model.supports_word_timestamps() {
        return Err(AppError::bad_request(
            "This model has no word timestamp head; timestamp_granularities[]=word \
             is not available.",
        ));
    }

    let sample_rate = state.model.mel_cfg.sample_rate;
    let samples =
        audio::load_audio(&tmp_path, sample_rate).with_context(|| "Failed to decode audio")?;

    let duration_s = samples.len() as f64 / sample_rate as f64;

    let result = state.model.transcribe_detailed(
        &samples,
        &TranscribeOptions {
            language: &lang,
            punctuation,
            transcript_mode: None,
            max_tokens: state.max_tokens,
            word_timestamps,
        },
    )?;
    if let Some(error) = &result.alignment_error {
        tracing::warn!("Word timestamps are incomplete: {}", error);
    }
    let text = result.text;
    let words = result.words.map(|words| {
        words
            .into_iter()
            .map(|w| WordTimestamp {
                word: w.text,
                start: w.start,
                end: w.end,
            })
            .collect()
    });

    drop(state); // release model lock before building response

    let response: Response = match response_format.as_str() {
        "text" => (StatusCode::OK, text).into_response(),

        "verbose_json" => {
            let segment = Segment {
                id: 0,
                seek: 0,
                start: 0.0,
                end: duration_s,
                text: text.clone(),
                tokens: vec![],
                temperature: 0.0,
                avg_logprob: 0.0,
                compression_ratio: 1.0,
                no_speech_prob: 0.0,
            };
            Json(VerboseTranscriptionResponse {
                task: "transcribe",
                language: lang,
                duration: duration_s,
                text,
                segments: vec![segment],
                words,
            })
            .into_response()
        }

        "srt" => {
            let srt = format!(
                "1\n{} --> {}\n{}\n",
                format_srt_time(0.0),
                format_srt_time(duration_s),
                text
            );
            (
                StatusCode::OK,
                [(
                    axum::http::header::CONTENT_TYPE,
                    "text/plain; charset=utf-8",
                )],
                srt,
            )
                .into_response()
        }

        "vtt" => {
            let vtt = format!(
                "WEBVTT\n\n{} --> {}\n{}\n",
                format_vtt_time(0.0),
                format_vtt_time(duration_s),
                text
            );
            (
                StatusCode::OK,
                [(axum::http::header::CONTENT_TYPE, "text/vtt; charset=utf-8")],
                vtt,
            )
                .into_response()
        }

        // Default: "json"
        _ => Json(TranscriptionResponse { text }).into_response(),
    };

    Ok(response)
}

// ─────────────────────────────────────────────────────────────────────────────
// Time formatting helpers
// ─────────────────────────────────────────────────────────────────────────────

fn format_srt_time(seconds: f64) -> String {
    let h = (seconds / 3600.0) as u64;
    let m = ((seconds % 3600.0) / 60.0) as u64;
    let s = (seconds % 60.0) as u64;
    let ms = ((seconds.fract()) * 1000.0) as u64;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, ms)
}

fn format_vtt_time(seconds: f64) -> String {
    let h = (seconds / 3600.0) as u64;
    let m = ((seconds % 3600.0) / 60.0) as u64;
    let s = (seconds % 60.0) as u64;
    let ms = ((seconds.fract()) * 1000.0) as u64;
    format!("{:02}:{:02}:{:02}.{:03}", h, m, s, ms)
}

// ─────────────────────────────────────────────────────────────────────────────
// Model loading
// ─────────────────────────────────────────────────────────────────────────────

fn load_model(args: &Args) -> Result<ModelState> {
    let model = Model::load(&args.model_dir)?;

    model
        .validate_language(&args.language)
        .context("Invalid default language")?;

    tracing::info!("Model ready.");
    Ok(ModelState {
        model,
        default_language: args.language.clone(),
        max_tokens: args.max_tokens,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// Entry point
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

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

    // Load model synchronously before accepting requests
    let model_state = load_model(&args)?;
    let state: SharedState = Arc::new(Mutex::new(model_state));

    let app = Router::new()
        .route("/v1/audio/transcriptions", post(transcribe_audio))
        .route("/health", get(health))
        // Axum's default request body limit is 2 MB — about a minute of WAV.
        .layer(DefaultBodyLimit::max(args.max_upload_mb * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .context("Invalid host/port")?;

    tracing::warn!("Listening on http://{}", addr);
    tracing::warn!("Endpoint: POST http://{}/v1/audio/transcriptions", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
