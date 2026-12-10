# CLAUDE.md — cohere_transcribe_rs

## Project Introduction

`cohere_transcribe_rs` is a pure-Rust CLI that runs the
[CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
automatic speech recognition model without any Python or PyTorch runtime dependency.

Two backends are supported, selected at compile time via Cargo features:

| Feature | Platform | Library | Accelerator |
|---------|----------|---------|-------------|
| `tch-backend` (default) | Linux x86\_64 / aarch64 | libtorch C++ | CPU |
| `mlx` | macOS Apple Silicon | mlx-c (C bindings for Apple MLX) | Metal GPU |

The `tch-backend` follows the same approach as
[second-state/qwen3_asr_rs](https://github.com/second-state/qwen3_asr_rs):
use the `tch` Rust crate as a thin binding to libtorch, load SafeTensors weights directly,
and implement the full model in Rust.

The `mlx` backend uses direct `extern "C"` FFI against the mlx-c library — no published
Rust crate; same pattern as calling any C API. All model ops are re-implemented using
MLX primitives (channels-last layout, lazy evaluation, fused Metal kernels).

---

## Architecture and Design

```
Audio file
  └─ symphonia → decode WAV/MP3/FLAC/AAC/OGG to f32 samples
  └─ rubato     → resample to 16 kHz mono

Pre-processing (pure Rust, src/audio.rs)
  ├─ Pre-emphasis filter (α = 0.97)
  ├─ Hann-windowed STFT via rustfft (n_fft=512, win=400, hop=160)
  ├─ Mel filterbank (128 bins, 0–8 kHz, Slaney norm)
  ├─ Log energy
  └─ Per-feature normalisation (mean/std over time)

ConformerEncoder (src/encoder.rs)   ← 48 layers, d_model=1280, 8 heads
  ├─ ConvSubsampling — 5 × Conv2d + Linear (stride=8 total)
  ├─ ConformerLayer × 48
  │    ├─ FeedForward  (SiLU, expansion factor 4)
  │    ├─ RelPosAttn   (relative-position multi-head self-attention)
  │    ├─ ConformerConv (pointwise→GLU→depthwise→BN→SiLU→pointwise)
  │    └─ FeedForward  (second macaron half)
  └─ Linear projection 1280→1024  (encoder_decoder_proj)

TransformerDecoder (src/decoder.rs)  ← 8 layers, hidden=1024, 8 heads
  ├─ Token embedding + fixed sinusoidal positional encoding + LayerNorm
  ├─ DecoderLayer × 8
  │    ├─ Pre-LN self-attention  (with KV cache, grows per step)
  │    ├─ Pre-LN cross-attention (K/V pre-computed once from encoder)
  │    └─ Pre-LN FFN  (ReLU, hidden 4096)
  └─ Final LayerNorm → Linear(1024, 16384) = logits

Inference (src/inference.rs)
  ├─ Encode mel → encoder hidden states
  ├─ Pre-compute cross-attention K/V (one-time per utterance)
  ├─ Feed 9-token prompt to prime the KV cache
  └─ Greedy decode: argmax → next token, append to KV cache, repeat until EOS

Output: SentencePiece detokenization (▁ word-boundary markers, <0xXX> byte tokens)
```

**Prompt format** (9 tokens):
```
<|startofcontext|> <|startoftranscript|> <|emo:undefined|>
<|{lang}|> <|{lang}|> <|pnc|or|nopnc|> <|noitn|> <|notimestamp|> <|nodiarize|>
```

**Long audio**: files exceeding `max_audio_clip_s` (~35 s) are split into overlapping
chunks (5 s overlap) and the transcripts concatenated.

---

## File Descriptions

### Shared (both backends, both binaries)

| File | Purpose |
|------|---------|
| `src/lib.rs` | Library crate root. Re-exports all shared modules so both binaries (`transcribe` and `transcribe-server`) access the same code without duplication. |
| `src/main.rs` | CLI entry point. Parses args, loads a `model::Model`, transcribes each file. |
| `src/bin/server.rs` | Axum API server. OpenAI-compatible `POST /v1/audio/transcriptions` + `GET /health`. Loads model at startup, serialises inference through `Arc<Mutex<ModelState>>`. |
| `src/model.rs` | Backend-neutral `Model`: detects v1 vs `cohere_asr_v2` from `config.json`, loads the matching encoder/decoder for the compiled backend, splits long audio at quiet points, runs mel → encode → decode. Used by both binaries. |
| `src/config.rs` | Deserialises `config.json` into typed structs (v1 `ModelConfig`; v2 `V2Config` + `ProcessorConfig` from `processor_config.json`). |
| `src/audio.rs` | Pure-Rust audio pipeline: symphonia decode, rubato resample, STFT + mel filterbank, per-feature normalisation. |
| `src/dither.rs` | Deterministic dither bit-compatible with the reference (`torch.randn` from a generator seeded with the sample count: MT19937 + PyTorch's batched Box-Muller). |
| `src/align.rs` | Word timestamps for v2 models, pure Rust: CTC vocabulary built from `tokenizer.json`, text normalisation, forced alignment (as torchaudio), word-boundary dynamic program. Uses the `tokenizers` crate to BPE-encode the transcript. |
| `src/tokenizer.rs` | Loads `vocab.json` (v1) or `tokenizer.json` (v2). Builds prompts; decodes token IDs to text (▁ boundaries, `<0xXX>` UTF-8 bytes, special token suppression). |

### tch-backend (Linux)

| File | Purpose |
|------|---------|
| `src/weights.rs` | Memory-maps `model.safetensors`, converts BF16/F16/F32 → `tch::Tensor` (F32) on parallel threads. `build_parallel` builds model layers on threads. |
| `src/encoder.rs` | `ConformerEncoder`: ConvSubsampling (NCHW), RelPosAttn, ConformerConv (GLU + BN), FeedForward (SiLU). |
| `src/decoder.rs` | `TransformerDecoder`: DecoderAttn, DecoderFFN (ReLU), KV cache, `precompute_cross_kv`. |
| `src/inference.rs` | Greedy decode loops using `tch::Tensor`: `transcribe` (v1), `encode_v2` + batched `decode_v2` (v2). |
| `src/encoder_v2.rs` | `ConformerEncoderV2` for `cohere_asr_v2`: RMSNorm, RoPE + QK-norm attention, gated FFN (stacked gate/up and q/k/v projections), depthwise convs without grouped conv ops, BatchNorm folded into the conv. |
| `src/timestamps_v2.rs` | Word timestamp (CTC) head and word boundary head of v2 models: logits only, `src/align.rs` does the rest. |
| `src/decoder_v2.rs` | `TransformerDecoderV2` for `cohere_asr_v2`: RoPE self-attn with grouped K/V heads, `encoder_bridge`, tied output head. `DecodeState` holds a batch of utterances and shrinks as they finish; projection weights stored transposed. |

### MLX backend (macOS Apple Silicon)

| File | Purpose |
|------|---------|
| `src/mlx/ffi.rs` | Raw `extern "C"` FFI declarations for libmlxc: array lifecycle, shapes, arithmetic, conv, norm, attention. |
| `src/mlx/array.rs` | RAII `Array` wrapper (Drop → `mlx_array_free`). `from_data_f32`, `to_vec_f32`, `argmax_flat`, `shallow_clone`. |
| `src/mlx/stream.rs` | Global `OnceLock<MlxContext>` — `init_mlx(use_gpu)` and `default_stream()`. |
| `src/mlx/ops.rs` | Safe wrappers: `matmul`, `linear`, `conv2d`, `conv1d`, `layer_norm`, `scaled_dot_product_attention`, etc. |
| `src/mlx/weights.rs` | Memory-maps `model.safetensors`, hands tensors to MLX in their stored dtype and converts to F32 on the GPU (`astype`). |
| `src/mlx/encoder.rs` | MLX `ConformerEncoder`: weights transposed OIHW→OHWI for channels-last conv; BN eval via running stats. |
| `src/mlx/decoder.rs` | MLX `TransformerDecoder`: KV cache with `ops::cat`, cross-attn K/V pre-computed once. |
| `src/mlx/inference.rs` | Greedy decode loops using `Array`: `transcribe` (v1), `encode_v2` + batched `decode_v2` (v2). |
| `src/mlx/encoder_v2.rs` | MLX `ConformerEncoderV2` (mirrors `src/encoder_v2.rs`; BatchNorm folded to an affine at load). |
| `src/mlx/decoder_v2.rs` | MLX `TransformerDecoderV2` (mirrors `src/decoder_v2.rs`); projection weights kept in float16. |
| `src/mlx/timestamps_v2.rs` | MLX word timestamp and word boundary heads (mirrors `src/timestamps_v2.rs`, channels-last). |
| `src/mlx/mod.rs` | Module re-exports + mutual-exclusivity `compile_error!` for tch-backend + mlx. |

### Build / tooling

| File | Purpose |
|------|---------|
| `examples/transcribe_file.rs` | Minimal library usage (`Model::load` + `Model::transcribe`); mirrored in the README. |
| `tools/extract_vocab.py` | One-time, v1 model only: dumps 16,384-token vocab to `vocab.json`. Python not needed after. |
| `tools/check_samples.py` | Runs the CLI on the 28 test clips shipped with a 2.0 model and compares transcripts and word times with its `tests/samples.json`. Standard library only. |
| `Cargo.toml` | Features: `tch-backend` (default), `mlx`. `tch = { version = "0.20", optional = true }`. |
| `.cargo/config.toml` | `LIBTORCH_BYPASS_VERSION_CHECK=1`. |
| `build.rs` | Links Metal frameworks when `mlx` feature active; links libtorch rpath for `tch-backend`. |
| `.github/workflows/ci.yml` | CI (manual): fmt, build, unit tests, smoke tests on Linux x86\_64 (tch), Linux aarch64 (tch), macOS M-series (mlx). No model weights. |
| `.github/workflows/integration-test.yml` | Manual: downloads a 2.0 model, then CLI, `tools/check_samples.py` and server tests on the same three platforms. |
| `.github/workflows/release.yml` | Manual: builds the three release zips from a tag and uploads them to that GitHub release. |
| `.gitignore` | Excludes `models/`, `*.safetensors`, `libtorch/`, `/target`. |

---

## Build Instructions

### Linux — tch-backend

**1. Download libtorch:**

```bash
# x86_64:
curl -Lo libtorch.zip \
  'https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.0%2Bcpu.zip'
sudo unzip libtorch.zip -d /opt    # → /opt/libtorch/

# ARM64 (requires SVE on the CPU — see Key Learning #3):
curl -Lo libtorch.tar.gz \
  'https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-aarch64-2.7.1.tar.gz'
sudo tar xzf libtorch.tar.gz -C /opt    # → /opt/libtorch/
```

> **Docker on macOS:** do NOT extract libtorch to the macOS volume mount.
> Use `/opt/libtorch` or `/tmp/libtorch` (native Linux filesystem).

**2. Generate vocab.json (one time):**
```bash
pip install sentencepiece
python tools/extract_vocab.py --model_dir models/cohere-transcribe-03-2026
```

**3. Compile:**
```bash
# Native Linux:
LIBTORCH=/opt/libtorch cargo build --release

# Docker volume-mount source (avoids SIGBUS):
LIBTORCH=/opt/libtorch CARGO_TARGET_DIR=/tmp/cohere_target cargo build --release -j 1
```

`LIBTORCH_BYPASS_VERSION_CHECK=1` is set automatically via `.cargo/config.toml`.

`build.rs` emits `-Wl,-rpath,<libtorch>/lib` so the binary runs without `LD_LIBRARY_PATH`.
This mirrors the approach in second-state/qwen3_asr_rs.

**4. Run:**
```bash
./target/release/transcribe --model-dir models/cohere-transcribe-03-2026 audio.wav
# No LD_LIBRARY_PATH needed — RPATH is baked in at build time.
```

---

### macOS — MLX backend

**1. Install mlx-c:**
```bash
brew install mlx
git clone --depth 1 https://github.com/ml-explore/mlx-c.git /tmp/mlx-c
cmake -S /tmp/mlx-c -B /tmp/mlx-c/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix mlx)" \
  -DCMAKE_INSTALL_PREFIX=/opt/mlx
cmake --build /tmp/mlx-c/build --parallel "$(sysctl -n hw.logicalcpu)"
sudo cmake --install /tmp/mlx-c/build
```

**2. Generate vocab.json** — same as Linux (Step 2 above).

**3. Compile:**
```bash
MLX_DIR=/opt/mlx cargo build --release --no-default-features --features mlx
```

**4. Run:**
```bash
./target/release/transcribe --model-dir models/cohere-transcribe-03-2026 audio.wav
# No DYLD_LIBRARY_PATH needed — RPATH is baked in at build time.
```

---

## Testing

`cargo test --lib` runs a few pure-Rust unit tests (mel filterbank, dither, tokenizer
decoding, chunk splitting, word alignment); it still links the selected backend. Everything else is manual:

```bash
# Smoke test — binary starts and prints help:
LD_LIBRARY_PATH=/opt/libtorch/lib ./target/release/transcribe --help

# Functional test with a synthetic WAV (pure tone — model will output silence/short text):
python3 -c "
import wave, struct, math
sr, dur = 16000, 3
s = [int(32767*math.sin(2*math.pi*440*t/sr)) for t in range(sr*dur)]
with wave.open('/tmp/test.wav','wb') as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
    f.writeframes(struct.pack('<'+'h'*len(s),*s))
"
./target/release/transcribe --model-dir models/cohere-transcribe-03-2026 /tmp/test.wav

# Full transcription test requires a real speech file and ≥ 8 GB RAM.
```

**Memory note:** the model weights are ~2.8 GB in BF16, expanded to F32 at load time (~5.6 GB).
A machine with at least 8 GB RAM is required. On systems with less RAM the process is killed
(exit code 137 / OOM). The Docker development environment on Apple Silicon (3.8 GiB, no swap)
is insufficient for a full inference run; build and `--help` work, but inference is killed by the OOM killer.

---

## Key Learnings

### 1. No Python at runtime — tch links directly against libtorch

The `tch` crate supports two modes:
- `LIBTORCH_USE_PYTORCH=1` — finds libtorch inside a `pip install torch` installation. **Avoid** for production; requires Python + PyTorch at runtime.
- `LIBTORCH=/path/to/libtorch` — links against a standalone C++ library downloaded from pytorch.org or second-state. **Preferred.** No Python needed at build or runtime.

### 2. tch version vs libtorch version compatibility

`tch 0.20` (torch 2.4 C++ API) is the sweet spot for use with libtorch 2.7.x:
- `LIBTORCH_BYPASS_VERSION_CHECK=1` suppresses the runtime version mismatch warning.
- tch 0.20's generated C++ wrapper (`torch_api_generated.cpp`) only references ops that exist in all CPU-only libtorch builds (no CUDA, no ROCm, no quantization-only ops).
- Higher versions (tch 0.22, 0.24) embed references to CUDA-specific ops (`_cudnn_attention_backward`, `_fused_rms_norm`, `_grouped_mm`, etc.) that are absent from CPU-only libtorch headers and cause compilation failures.
- This is identical to the approach in [qwen3_asr_rs](https://github.com/second-state/qwen3_asr_rs).

### 3. second-state libtorch for aarch64

PyTorch does not publish an official standalone libtorch C++ download for Linux aarch64.
[second-state/libtorch-releases](https://github.com/second-state/libtorch-releases) provides
pre-built aarch64 binaries. Key caveats:

- The aarch64 2.7.1 build is compiled with **SVE256** (ARM Scalable Vector Extension).
  It will crash with `SIGILL` (illegal instruction, exit 132) on systems without SVE — including
  Apple Silicon (`implementer 0x61`) running Linux in Docker, which only exposes NEON/ASIMD.
  SVE is available on AWS Graviton3, Ampere Altra, and similar server-class ARM CPUs.
- The `nm -D` tool reports no symbols (empty output) for the second-state `libtorch_cpu.so`
  because nm uses BFD which cannot parse the large ELF section string table in the file.
  This is a **tooling limitation**, not a corrupt file — `readelf -s` returns 193,000+ functions normally.

### 4. Docker volume mount and the linker

When the project lives on a macOS volume mount (`virtiofs`) inside Docker:

| Problem | Cause | Fix |
|---------|-------|-----|
| `SIGBUS` during `rustc` compilation | Compiler tries to `mmap` build artifacts through virtiofs | `CARGO_TARGET_DIR=/tmp/cohere_target` |
| `ELF section name out of range` at link time | `ld.bfd` / `ld.gold` cannot read large `.so` through virtiofs | Place libtorch on native Linux fs (e.g. `/opt`, `/tmp`) |

These issues are **only** present in the Docker-on-Mac development environment.
On a native Linux machine (CI, production server) neither workaround is needed.

### 5. BF16 weights loaded as F32

The safetensors file stores weights in BF16 to halve disk size (~2.8 GB).
`src/weights.rs` converts them to F32 on load with a simple bit-shift (`(x as u32) << 16`).
This doubles RAM usage at runtime but avoids requiring BF16 hardware support in libtorch.

### 6. Cross-attention K/V pre-computation

A key inference optimisation: the encoder runs once per utterance, producing hidden states
of shape `(1, T', 1024)`. Before the first decoder step, cross-attention K and V projections
are computed for all 8 decoder layers in one pass (`TransformerDecoder::precompute_cross_kv`)
and reused at every autoregressive step. This eliminates `8 × max_tokens` redundant matmuls.

### 7. vocab.json instead of sentencepiece C++ library

Linking the C++ sentencepiece library is complex (cmake, shared-lib path) and adds a large
dependency. The `tools/extract_vocab.py` script runs once to dump the full 16,384-token
vocabulary to `vocab.json`. At runtime the Rust code reads this JSON — no native sentencepiece
linkage required, and the Python script is never needed again after this one-time setup.

### 8. MLX backend — channels-last (NHWC) convolution layout

Apple MLX uses **channels-last** memory layout for convolutions, opposite to PyTorch's channels-first (NCHW):

| | Input | Weight |
|-|-------|--------|
| PyTorch Conv2d | (N, C, H, W) | (O, I/g, kH, kW) |
| MLX Conv2d | (N, H, W, C) | (O, kH, kW, I/g) |
| PyTorch Conv1d | (N, C, L) | (O, I/g, kW) |
| MLX Conv1d | (N, L, C) | (O, kW, I/g) |

Weights loaded from safetensors are in PyTorch layout. In `src/mlx/encoder.rs`, helper functions
`pt_conv2d_to_mlx` and `pt_conv1d_to_mlx` transpose them at load time using `ops::transpose`.

### 9. MLX lazy evaluation model

MLX uses **lazy evaluation**: array operations are not executed until `eval()` is called or data is
read. This allows the runtime to fuse and optimise compute graphs before dispatch to Metal.

In practice:
- Call `array.eval()` before pre-computing cross-attention K/V (after encoder forward).
- Call `array.to_vec_f32()` which calls `eval()` internally when reading logits.
- `mlx::stream::synchronize()` blocks until all pending GPU operations complete — call this
  when benchmarking or before clean process exit.

### 10. CI strategy

`.github/workflows/ci.yml` has three jobs, each building **both** binaries (`transcribe` CLI
and `transcribe-server` API server):

| Job | Runner | Backend | Notes |
|-----|--------|---------|-------|
| `linux-x86_64` | `ubuntu-latest` | tch-backend | libtorch from pytorch.org cached; all smoke tests run |
| `linux-aarch64` | `ubuntu-24.04-arm` | tch-backend | second-state libtorch; tests run only if SVE detected |
| `macos-mlx` | `macos-15` | mlx | mlx-c built from source against Homebrew MLX; cached |

Each job:
1. `cargo check` — fast compile gate (no linking)
2. `cargo build --release` — builds both binaries
3. `cargo test --release --lib` — unit tests
4. CLI and server smoke tests: `--help` and missing-model-dir clean error

All workflows are manual-dispatch only. Tests with real weights are in
`integration-test.yml` (#12).

### 11. API server architecture

`src/bin/server.rs` implements an OpenAI-compatible transcription endpoint using Axum.

**Design decisions:**

- **Single binary, two purposes**: the server uses the same library modules as the CLI. No code
  duplication — `src/lib.rs` exposes everything, both binaries import from the crate library.

- **Blocking inference via `Arc<Mutex<ModelState>>`**: tch `Tensor` is `Send` but not `Sync`.
  Wrapping the model in `Mutex` serialises inference (one request at a time). This is appropriate
  for a local transcription server where requests are infrequent and inference dominates latency.
  For high-throughput use, replace with a worker-thread channel pattern.

- **Audio via temp file**: the OpenAI API accepts raw audio bytes in multipart form. We write
  them to a `tempfile` so symphonia can read from a seekable file path (symphonia requires
  `Seek`). The temp file is deleted automatically on drop.

- **RPATH embedded**: the server binary also has libtorch/mlx-c paths baked in via `build.rs`,
  so it runs without `LD_LIBRARY_PATH` just like the CLI.

- **Response formats**: supports `json` (default), `text`, `verbose_json`, `srt`, `vtt`.
  SRT and VTT use duration-based timing (start=0, end=audio_duration) since the model
  does not output word-level timestamps in its current greedy decode mode.

### 12. Model weights in CI

The Transcribe 2.0 models are public, so `integration-test.yml` downloads them with plain
`curl` (no token, no Python packages) and keeps them in an Actions cache
(`model-<name>-v1`). The nano model (0.9 GB, ~4 GB RAM) fits every runner; the 2B model
needs ~13 GB and does not fit the ARM and macOS runners.

Each platform runs: unit tests, `sample2.wav` (exact transcript), word timestamps,
`--language auto` + `clean`, `tools/check_samples.py` against the model's own
`tests/samples.json`, and the server (json, text, verbose_json with words, 400 for words
without verbose_json). `check_samples.py` fails below 90 % exact matches rather than on
any difference: other BLAS libraries can flip a near-tie between two tokens.

### 13. MLX ConvSubsampling flatten order — NHWC vs NCHW

The most critical MLX bug was in `ConvSubsampling`. After the five Conv2d layers, the output
has shape `(1, T', F, C)` in MLX's NHWC layout. The PyTorch code flattens the last two dims
in NCHW order `(1, T', C, F)` before the linear projection. Naively flattening NHWC output
produces a different feature ordering, which garbles the encoder output and causes the decoder
to emit only a single token (EOS immediately).

**Fix:** transpose dims 2 and 3 before flatten:
```rust
let x = ops::transpose(&x, &[0, 1, 3, 2]);  // (1, T', F, C) → (1, T', C, F)
let x = ops::reshape(&x, &[1, t_prime, feat]);
```

**Lesson:** when porting PyTorch → MLX, any operation that depends on memory layout (flatten,
reshape, view) must account for the NHWC↔NCHW difference. Convolutions and matmuls handle
this internally, but flatten/reshape do not.

### 14. MLX `mlx_array_set` for O(1) weight cloning

The `shallow_clone()` method originally did a full CPU round-trip: `to_vec_f32()` →
`from_data_f32()`. For the ~2100 weight tensors loaded at startup, this added ~75 seconds
to encoder construction.

**Fix:** use `mlx_array_set(dst, src)` which shares underlying storage via reference counting:
```rust
pub fn shallow_clone(&self) -> Self {
    let mut new = Self::empty();
    unsafe { ffi::mlx_array_set(&mut new.ptr, self.ptr) };
    new
}
```
This is O(1) and preserves lazy evaluation — no data is copied or evaluated.

### 15. MLX batch norm — avoid CPU round-trips in the compute graph

The original `batch_norm_nlc` used helper functions that called `to_vec_f32()` to compute
`1/sqrt(var + eps)` on the CPU, then re-uploaded the result. This forced 96 GPU→CPU→GPU
round-trips per encoder forward pass (48 layers × 2 ops), breaking Metal kernel fusion.

**Fix:** use `mlx_rsqrt` (1/sqrt(x)) which is a single GPU-native op:
```rust
let inv_std = ops::rsqrt(&ops::add(&var, &eps_arr));
let x_norm = ops::mul(&ops::sub(x, &mean), &inv_std);
```

**General rule:** never call `to_vec_f32()` or `eval()` in the middle of a compute graph
unless you specifically need to read data on the CPU. Any CPU round-trip breaks lazy
evaluation and prevents Metal kernel fusion.

### 16. Tracing output must go to stderr

Both `src/main.rs` and `src/bin/server.rs` must configure `tracing_subscriber` with
`.with_writer(std::io::stderr)`. Without this, log output goes to stdout and contaminates
transcript output when captured via `result=$(./transcribe ...)` in shell scripts or CI.

### 17. Release CI — RPATH and bundled libraries

The release workflow (`release.yml`) bundles platform-specific runtime libraries in each
release zip so users need zero configuration:

- **Linux (tch):** the full `libtorch/` directory is included. `RUSTFLAGS` sets
  `-Wl,-rpath,$ORIGIN/libtorch/lib` so the binary finds libraries relative to itself.
- **macOS (MLX):** `mlx.metallib` (Metal shader library) is copied next to the binary.
  The MLX backend is statically linked, so no dylibs are needed.
- The packages contain no model files. (Up to v0.1.1 they included a `vocab.json` for the
  v1 model, generated in a separate job that needed an `HF_TOKEN` secret; 2.0 models need
  nothing beyond their own repository files.)
- There are no CUDA packages any more: the code never selects a CUDA device, so the old
  CUDA zips only added 0.2–0.8 GB of unused libraries.
- The workflow builds from the tag it is given (`ref: <tag>`), runs `--version` and
  `--help` on the result, and uploads with `--clobber` so it can be re-run.

### 18. MLX eval() placement and GPU-side argmax

MLX lazy evaluation builds a computation graph that should be evaluated at outer loop
boundaries, not per-layer. Our encoder correctly runs all 48 conformer layers as one lazy
graph with a single `eval()` after. The decoder runs 8 layers per step — also fine.

The decode loop originally called `to_vec_f32()` on the logits (shape: 16,384) at every
step to perform argmax on the CPU. This transferred 64 KB per token and broke the lazy graph.

**Fix:** use `Array::argmax_flat()` which calls `mlx_argmax_axis` on GPU and transfers a
single i32 to CPU. The full graph (8 decoder layers + layer norm + linear head + argmax) is
now evaluated as one fused Metal dispatch per step.

**Rule of thumb:**
- `eval()` after encoder forward (1 call)
- `argmax_flat()` after each decoder step (1 call per token, transfers 4 bytes not 64 KB)
- Never `eval()` or `to_vec_f32()` per-layer or mid-graph

### 19. MLX weight count differs from tch (2104 vs 2152)

The MLX weight loader skips `num_batches_tracked` tensors (I64 dtype, used only during
PyTorch training). This results in 2104 loaded tensors vs 2152 for the tch backend
(difference = 48 conformer layers × 1 `num_batches_tracked` tensor each). This is expected
and correct — batch norm in eval mode uses `running_mean` and `running_var` only.

### 20. `cohere_asr_v2` (coscribe) architecture

The `coscribe-*` checkpoints (`"model_type": "cohere_asr_v2"`) share the mel front end and
ConvSubsampling/ConformerConv layout with v1, but otherwise differ. The port was first
written without a reference implementation, from the tensor names/shapes and a PyTorch
prototype; it has since been checked against the reference (`modeling_cohere_asr_v2.py`
of the transformers branch), which confirmed every point below, including the two that
were guesses (Q/K norm before RoPE, and the Q/K norms using `rms_norm_eps`). See #30 for
what the comparison did turn up:

| Component | v1 | v2 |
|-----------|----|----|
| Norms | LayerNorm, extra `norm_out` per layer | bias-free RMSNorm, pre-norm, one `final_norm` |
| Subsampling activation | ReLU | SiLU |
| Encoder positions | relative-position attention (`linear_pos`, `pos_bias_u/v`) | RoPE ("rotate half" layout, θ = 10000) |
| Attention | plain scaled dot-product | RMSNorm on Q and K per head (norm first, then RoPE), scale 1/√head_dim |
| Feed-forward | Linear → act → Linear | gated: `down(silu(gate(x)) * up(x))` |
| Decoder positions | sinusoidal table + embedding LayerNorm | RoPE in self-attention only (cross-attention has none) |
| Decoder self-attn | 8 heads | 8 query heads sharing 4 K/V heads (GQA) |
| Encoder → decoder | `encoder_decoder_proj` (with bias) | `encoder_bridge` (no bias), applied after the encoder's `final_norm` |
| Output head | separate `log_softmax.mlp.layer0` | tied to the token embedding |
| Prompt | 9 fixed tokens | `prompt_template` in processor_config.json: `▁ <\|startofcontext\|> <\|startoftranscript\|> <\|pnc\|> <\|verbatim\|clean\|> <\|lang\|unklang\|>` |
| Tokenizer files | `tokenizer.model` → `vocab.json` | `tokenizer.json` read directly |

`rms_norm_eps` is 2.44e-10 (= 1e-6 / 64², see the `residual_stream_scale: 64` metadata in
the safetensors header); it is read from the config rather than hard-coded.
The `aux_ctc.*` tensors are the word timestamp heads (#31).

### 21. Mel front end must match the reference exactly

Three deviations from the reference feature extractor were fixed in `src/audio.rs`:
the filterbank used the HTK mel scale (the model uses the **Slaney** scale — compare with
`preprocessor.featurizer.fb` in the weights), the STFT window was shifted by
`(n_fft - win_length) / 2` samples, and normalisation statistics included the trailing
padding frame (the reference uses `n_samples / hop` frames and zeroes the rest).

### 22. Long audio is split, not overlapped

`overlap_chunk_second` is **not** an overlap: the reference cuts audio longer than
`max_audio_clip_s` into consecutive chunks, placing each cut at the quietest 100 ms window
within the last `overlap_chunk_second` of the chunk. Feeding genuinely overlapping chunks
and concatenating the transcripts repeats the words in the overlap.

### 23. libtorch grouped convolutions are slow without oneDNN

On macOS arm64 the CPU libtorch build runs a depthwise `conv1d` one group at a time —
about 30–45 ms per conformer layer regardless of input length, which dominated encoder
time. `src/encoder_v2.rs` computes the depthwise conv as `unfold` + weighted sum instead
(2–4× faster end to end). The v1 encoder still uses the grouped conv.

### 24. A failed MLX build leaves broken shader preambles behind

If the Metal compiler is missing (`xcode-select` pointing at CommandLineTools, or the
Metal Toolchain component not downloaded), MLX's `make_compiled_preamble.sh` writes
`jit/*.cpp` files containing the error text. A later successful build does not regenerate
them, and inference then fails at runtime with `Unable to build metal library from source`
(`unknown type name 'bfloat16_t'`). Delete `target/release/build/cohere-transcribe-rs-*`
and rebuild.

### 25. libtorch for Linux aarch64 without SVE — use the PyTorch wheel

The second-state aarch64 libtorch needs SVE (Key Learning #3), so it cannot run in Docker
on Apple Silicon. The official PyTorch CPU wheel for `manylinux_2_28_aarch64` has no such
requirement and contains a complete libtorch: unzip it and point `LIBTORCH` at its
`torch/` directory (no Python involved). Its `libtorch_cpu.so` depends on libraries in the
sibling `torch.libs/` directory (OpenBLAS, libgfortran, libgomp); they are found at
runtime through the libraries' own RPATH, but the linker needs
`RUSTFLAGS="-C link-arg=-Wl,-rpath-link,<wheel>/torch.libs"` or it fails with
`undefined reference to _gfortran_concat_string`.

### 26. Set OMP_NUM_THREADS for libtorch on Linux

libtorch on Linux starts one OpenMP thread per visible CPU. In a Docker Desktop VM on an
M4 Pro (12 vCPUs = 8 performance + 4 efficiency cores) the default of 12 threads was about
2× slower than `OMP_NUM_THREADS=8` (44.6 s clip, 0.5B model: 6.7 s vs 2.8 s). The macOS
libtorch build did not need this. Even at the best thread count the container was 2.5–3×
slower than libtorch on macOS; the cause was not isolated.

### 27. v2 performance work — what helped and what did not

Measured on an M4 Pro with the method described in #29. All changes keep every test
transcript byte-identical.

**Where the time goes.** A decode step multiplies one row vector per utterance by every
decoder weight matrix, so it is bound by *memory bandwidth*, not arithmetic: the 0.5B
decoder streams ~300 MB of F32 weights per token (~3.3 ms on a CPU core, ~2 ms on the GPU).
The encoder is compute-bound on long chunks; on short clips it too is dominated by one
pass over its weights plus per-op overhead.

What helped:

| Change | Effect |
|--------|--------|
| Decode all chunks of a recording as one batch (`decode_v2`, `DecodeState`), dropping rows as they emit EOS | 312 s clip: decode 2.4 s → 0.5 s (MLX 0.5B), 4.6 s → 1.7 s (libtorch 0.5B) |
| MLX: decoder projections in float16 (activations stay F32, cast around each product) | decode −20–25 % |
| libtorch: decoder weights stored transposed and applied as `x.matmul(w_t)` | needed for batching to pay off — see below |
| libtorch: no grouped conv ops (depthwise conv1d via unfold, depthwise conv2d as nine strided taps), pointwise conv1d as `linear`, BatchNorm folded into the depthwise conv | encode −10–20 % |
| libtorch: stack gate/up and q/k/v weights into single projections | encode −4–7 % |
| MLX: conformer conv module as linear + shifted-sum depthwise | encode −7 % |
| Mel features: chunks in parallel, frames/rows in parallel within a chunk | ~100 ms → ~15 ms wall on the 312 s clip |
| Loading: mmap + parallel BF16→F32 (libtorch) / GPU `astype` (MLX), layers built on threads | load 0.4 s → 0.13–0.18 s (0.5B), 1.8 s → 0.6 s (2B) |

Accelerate's `sgemm` is slow when the left operand has only a few rows: `F.linear` on a
(2..16, 1024) input against a (3072, 1024) weight is ~10× slower than on one row, and
~3× slower than `x.matmul(w_t)` with a pre-transposed contiguous weight. For the output
head with ≤ 3 rows, one `mv` per row is faster still (`LOGITS_MV_MAX_BATCH`).

What did not help (do not retry without new information):

- MLX encoder in float16 — no faster, GPU matmul is compute-bound in F32 already.
- libtorch encoder linears as `(W · xᵀ)ᵀ` — faster in isolation, slower end to end because
  the result is a transposed view.
- libtorch per-row products instead of small-batch `matmul` in the decoder — no gain.
- MLX `linear` with stacked gate/up and q/k/v weights — ~1 % for a slower load; reverted.
- libtorch F.linear instead of `x.matmul(w.tr())` (first round) — no change.

### 28. MLX buffer cache grows with every chunk

MLX keeps freed buffers in a cache and reuses one only for a request of similar size.
Audio chunks differ in length, so each chunk's encoder intermediates (~0.8 GB for a 35 s
chunk) miss the cache and are added to it: the footprint for a 312 s file reached 10.8 GB
with the 0.5B model (22 GB with 2B) even though active memory stayed at 1.6 GB.
`mlx::stream::trim_cache` clears the cache after an encode once it exceeds 1 GiB
(3.8 GB / 11.9 GB footprint). It costs ~5 % on long audio (buffers are re-allocated);
short requests stay under the limit and keep their cache. `/usr/bin/time -l` reports this
as "peak memory footprint" — "maximum resident set size" does not include GPU buffers and
badly understates MLX memory use.

### 29. Benchmarking method

Run the CLI with `-vv` and the same file several times in one process; `timing:` debug
lines give mel / encode / decode per chunk and `Transcribed in` the total. Take the
median of the later runs. Compare stdout against transcripts recorded from the previous
commit for every clip and option (languages, `auto`, `clean`) on both backends and both
models before accepting a change — several plausible optimisations change float
summation order, and the check is what shows they do not change the text. For CPU
hot spots, `sample <pid>` on a looping run and aggregate by `atg_*` symbol.

### 30. Cross-check against the reference implementation

With the reference transformers branch installed in a scratch venv
(`pip install -e <checkout> torchaudio`, model loaded from the local directory in
float32), the Rust output was compared clip by clip. Two real differences were found and
fixed; with both, all 16 test clips (4 languages, `auto`, `clean`, 5 s to 312 s) give the
reference's transcript exactly, for both models on both backends.

- **Dither.** The reference adds `1e-5 * torch.randn(n)` from a generator seeded with the
  sample count. The old LCG noise had the same level but a different sequence, which moved
  near-silent mel bins by up to 0.07 (normalised units; mean 0.003). `src/dither.rs`
  reproduces PyTorch's sampler; mel features now agree to ~1e-6.
- **The padding frame.** The STFT yields `n/hop + 1` frames; the reference zeroes the last
  one *and masks it everywhere in the encoder* (after each subsampling conv, in
  self-attention, in the conv module, in cross-attention). Feeding the zero frame
  unmasked lets it leak into the last real frames (and adds an encoder frame when
  `n/hop` is a multiple of 8). For a single utterance, dropping the frame is exactly
  equivalent to the mask — a zero frame and conv padding are the same thing — so
  `model.rs` truncates the mel to `n/hop` frames for v2 models. v1 models are untouched
  (untested here).

Either difference alone was enough to flip a comma in two of the clips. Lesson: transcripts
that "look right" do not validate a port; compare intermediate tensors (mel, a mid encoder
layer, the encoder output) against the reference as soon as one is available.

Also aligned with the reference: with `--language auto`, chunk transcripts are joined
without spaces when the text is mostly Chinese characters or kana.

### 31. Word timestamps (v2)

`TranscribeOptions::word_timestamps` + `Model::transcribe_detailed`; CLI
`--word-timestamps`; server `timestamp_granularities[]=word` with
`response_format=verbose_json` (the OpenAI shape: `words: [{word, start, end}]`).

Pipeline, following `CohereAsrV2Processor.align_word_timestamps`:

1. **CTC head** — `aux_ctc.heads.<L>.net.1` is a 1×1 conv (a linear layer) on the output
   of encoder block `word_timestamp_layer` (0-based, *before* the final norm). 14,965
   classes: `<unk>`, then every tokenizer piece normalised (NFKC, case-folded, punctuation
   and symbols dropped, `▁` prefix kept, byte pieces as is) and de-duplicated, in
   tokenizer order, special tokens skipped; the blank is last. Its logits are huge
   (hundreds) and one class (8834) wins the argmax at every frame — that is normal, and is
   why argmax decoding of this head is meaningless. Forced alignment only compares the
   transcript's labels against each other and the blank, and works.
2. **Labels** — the transcript is re-tokenized, pieces are grouped into words at `▁`
   (one piece per word for ja/zh), each word is normalised and tokenized again, and the
   pieces looked up in the CTC vocabulary. This needs a real BPE *encoder* (with
   SentencePiece's precompiled normaliser), hence the `tokenizers` crate
   (`default-features = false, features = ["fancy-regex"]` keeps it pure Rust).
3. **Forced alignment** — a port of `torchaudio.functional.forced_align` (same tie-breaks,
   f32), on 80 ms frames. The backend hands over the full logits; log-softmax runs on the
   CPU because float32 softmax underflows for every non-winning class.
4. **Boundary head** — `enc_proj` of encoder block `word_boundary_layer`, each frame
   repeated 8× plus a learned sub-frame embedding, plus a conv over the mel features;
   four residual blocks `x + pw(gelu(conv_dilated(GroupNorm1(x))))`; a 2-class output
   (word start, word end) per 10 ms frame. A dynamic program then places each start/end
   within ±48 frames of the CTC anchor, maximising log-sigmoid scores minus 0.05 per frame
   moved, words ≥ 6 frames, in order. Settings come from `processor_config.json`.

Against the reference in float32: 2,546 words over the 16 clips × 2 models, word lists
identical, times identical except one word start that differs by 10 ms (0.5B, a near-tie),
on both backends. One deliberate difference: with `--language auto` the reference times
Chinese/Japanese as a single "word" (a known limitation); here the script check used for
joining chunks also selects token-by-token timing, which gives the same result as passing
`zh`/`ja`.

The aligner (tokenizer + CTC vocabulary) is built on the first timestamp request, not at
load.

### 32. Released checkpoints (`cohere-transcribe-2.0`, `-2.0-nano`)

`CohereLabs/cohere-transcribe-2.0` (2B) and `-2.0-nano` (0.5B) have the same
`model.safetensors`, `tokenizer.json` and `processor_config.json` as the
`coscribe-*-v1.1-rc08` previews, byte for byte. Only `config.json` differs: the alignment
settings (`word_timestamp_layer`, `word_boundary_layer`, `word_boundary_dilations`) moved
into a nested `alignment_head_config`. `V2Config::load` accepts both layouts; without
that, word timestamps were silently reported as unsupported.

Each repository ships `tests/samples.json`: 28 clips × `verbatim`/`clean` with the
transformers float32 transcript and word times. Both models match on all 56 runs on
libtorch, and on MLX except one comma in one Japanese clip with the 2B model. That is
the float16 decoder projections (#27) flipping a near-tie — with float32 projections MLX
matches too, at a cost of 13–21 % on a 25 s clip. Float16 was kept deliberately.

### 33. The crates.io package

`cargo package` follows git submodules, so the published crate contains the `mlx-c`
sources unless they are excluded — and 0.1.1 excluded them, which made its `mlx` feature
unbuildable. They are included from 2.0.1 (the package is still under 300 KB; MLX itself
is fetched by CMake at build time, and a first MLX build takes 10–20 minutes).
docs.rs has no libtorch: `[package.metadata.docs.rs]` enables `tch/doc-only`, which skips
linking. Check a packaging change by unpacking `target/package/*.crate` and building a
small dependent crate against it, not only with `cargo package`.
