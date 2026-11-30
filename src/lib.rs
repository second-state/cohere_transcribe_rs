//! cohere_transcribe_rs — library root.
//!
//! Exposes all shared modules so that both the CLI (`transcribe`) and
//! the API server (`transcribe-server`) binaries can reuse the same code.

// Exactly one backend must be selected.
#[cfg(not(any(feature = "tch-backend", feature = "mlx")))]
compile_error!(
    "No backend selected. Build with the default `tch-backend` feature or \
     `--no-default-features --features mlx`."
);

pub mod align;
pub mod audio;
pub mod config;
pub mod dither;
pub mod model;
pub mod tokenizer;

#[cfg(feature = "tch-backend")]
pub mod decoder;
#[cfg(feature = "tch-backend")]
pub mod decoder_v2;
#[cfg(feature = "tch-backend")]
pub mod encoder;
#[cfg(feature = "tch-backend")]
pub mod encoder_v2;
#[cfg(feature = "tch-backend")]
pub mod inference;
#[cfg(feature = "tch-backend")]
pub mod timestamps_v2;
#[cfg(feature = "tch-backend")]
pub mod weights;

#[cfg(feature = "mlx")]
pub mod mlx;
