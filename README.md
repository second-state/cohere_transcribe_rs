# Cohere Transcribe in Rust

Rust implementation of the Cohere **coscribe** speech-to-text models
(`cohere_asr_v2`): `coscribe-0.5B-v1.1-rc08` and `coscribe-2B-v1.1-rc08`.
Includes a self-contained CLI and an OpenAI-compatible API server. No Python or
PyTorch is needed to build or run.

Supports Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean,
Dutch, Polish, Portuguese, Vietnamese, and Chinese, with optional language
auto-detection.

Two compute backends, selected at compile time. Both produce identical transcripts.

| Backend | Platform | Build flags | Runs on |
|---------|----------|-------------|---------|
| **MLX** | macOS Apple Silicon | `--no-default-features --features mlx` | Apple GPU (Metal) |
| **libtorch** (default) | Linux x86\_64 / aarch64, macOS Apple Silicon | *(none)* | CPU |

---

## Quick start (macOS Apple Silicon, MLX)

Needs Rust, CMake, and Xcode with the Metal toolchain — see [Build](#2-build) for the
one-time setup and for Linux.

```bash
# 1. Model
pip install huggingface_hub && huggingface-cli login
huggingface-cli download cotv2-preview-11-2026/coscribe-0.5B-v1.1-rc08 \
  --local-dir models/coscribe-0.5B-v1.1-rc08

# 2. Build
git submodule update --init --recursive
cargo build --release --no-default-features --features mlx

# 3. Run the CLI
./target/release/transcribe --model-dir models/coscribe-0.5B-v1.1-rc08 tests/fixtures/sample2.wav
# The quick brown fox jumps over the lazy dog.
```

The rest of this README covers each step in detail, plus the
[API server](#api-server) and [using the crate as a library](#use-as-a-library).

---

## 1. Get the model

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli download cotv2-preview-11-2026/coscribe-0.5B-v1.1-rc08 \
  --local-dir models/coscribe-0.5B-v1.1-rc08
# and/or the larger model:
huggingface-cli download cotv2-preview-11-2026/coscribe-2B-v1.1-rc08 \
  --local-dir models/coscribe-2B-v1.1-rc08
```

The binaries read four files from the model directory: `config.json`,
`processor_config.json`, `tokenizer.json`, and `model.safetensors`. There is no
vocabulary-extraction step.

| Model | Download | RAM needed at runtime |
|-------|----------|-----------------------|
| `coscribe-0.5B-v1.1-rc08` | 0.9 GB | ~3 GB |
| `coscribe-2B-v1.1-rc08` | 4.3 GB | ~13 GB |

---

## 2. Build

All platforms need **Rust** stable — install from [rustup.rs](https://rustup.rs).

### macOS Apple Silicon — MLX (GPU)

Requirements: macOS 14+, CMake, and full Xcode with the Metal toolchain (MLX compiles
its Metal shaders at build time).

```bash
brew install cmake
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
xcodebuild -downloadComponent MetalToolchain

git submodule update --init --recursive
cargo build --release --no-default-features --features mlx
```

If you would rather not change `xcode-select`, prefix the build with
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` instead.

Binaries: `target/release/transcribe` and `target/release/transcribe-server`.
`mlx.metallib` is copied next to them and must stay in the same directory.

### macOS Apple Silicon — libtorch (CPU)

```bash
curl -Lo libtorch.zip https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.7.0.zip
unzip libtorch.zip                      # → ./libtorch/ (git-ignored)
LIBTORCH=$PWD/libtorch CARGO_TARGET_DIR=target/tch cargo build --release
```

Binaries: `target/tch/release/transcribe` and `target/tch/release/transcribe-server`.
The separate `CARGO_TARGET_DIR` keeps this build from overwriting the MLX one.

### Linux — libtorch (CPU)

```bash
sudo apt-get install -y build-essential curl unzip pkg-config
```

Install libtorch for your CPU, then build:

**x86\_64**
```bash
curl -Lo libtorch.zip \
  'https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.0%2Bcpu.zip'
sudo unzip libtorch.zip -d /opt         # → /opt/libtorch/
LIBTORCH=/opt/libtorch cargo build --release
```

**aarch64 with SVE** (AWS Graviton3, Ampere Altra, …)
```bash
curl -Lo libtorch.tar.gz \
  'https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-aarch64-2.7.1.tar.gz'
sudo tar xzf libtorch.tar.gz -C /opt    # → /opt/libtorch/
LIBTORCH=/opt/libtorch cargo build --release
```

**aarch64 without SVE** (e.g. Docker on Apple Silicon) — the build above
crashes with `Illegal instruction` on these CPUs. Use the libtorch inside the official
PyTorch wheel instead; the wheel is only unpacked, Python is not used:
```bash
sudo mkdir -p /opt/torchwheel && cd /opt/torchwheel
sudo curl -Lo torch.whl \
  'https://download.pytorch.org/whl/cpu/torch-2.7.1%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl'
sudo unzip -q torch.whl && sudo rm torch.whl
cd -

LIBTORCH=/opt/torchwheel/torch \
RUSTFLAGS="-C link-arg=-Wl,-rpath-link,/opt/torchwheel/torch.libs" \
cargo build --release
```
Check for SVE with `grep -c sve /proc/cpuinfo` (0 means no SVE).

The libtorch path is baked into the binaries' RPATH, so no `LD_LIBRARY_PATH` is needed
at runtime.

Of the three Linux variants, only "aarch64 without SVE" has been run with the coscribe
models (in Docker, below). The other two use the same code with a different libtorch.

### Linux in Docker on a Mac

This is the setup the Docker numbers below were measured with (Ubuntu 24.04, aarch64).

```bash
docker run -d --name cohere-tch --memory 6g \
  -v "$PWD/models:/models:ro" \
  ubuntu:24.04 sleep infinity

# Copy the source into the container's own filesystem (see note below)
git ls-files -co --exclude-standard | grep -v '^mlx-c$' | COPYFILE_DISABLE=1 tar -cf - -T - \
  | docker exec -i cohere-tch sh -c 'mkdir -p /work/src && tar -xf - -C /work/src'

docker exec -it cohere-tch bash
# inside the container:
apt-get update && apt-get install -y build-essential curl ca-certificates unzip pkg-config
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal && . ~/.cargo/env
cd /work/src
# …then follow "aarch64 without SVE" above (drop the sudo)
```

- Keep the source, the Cargo target directory, and libtorch on the container's native
  filesystem. Building on a macOS volume mount fails with `SIGBUS` or
  `ELF section name out of range`. Mounting the **models** read-only is fine.
- Docker Desktop's memory limit (Settings → Resources) must exceed the model's RAM
  need. The 2B model does not fit in the default 8 GB.
- Set `OMP_NUM_THREADS` to the number of performance cores — see
  [Performance](#5-performance).

---

## 3. Run

Examples use `./target/release/transcribe`; for the macOS libtorch build substitute
`./target/tch/release/transcribe`.

```bash
# Transcribe a file (English is the default language)
./target/release/transcribe --model-dir models/coscribe-0.5B-v1.1-rc08 recording.wav

# Another language
./target/release/transcribe -m models/coscribe-0.5B-v1.1-rc08 --language fr speech.mp3

# Let the model detect the language
./target/release/transcribe -m models/coscribe-0.5B-v1.1-rc08 --language auto speech.mp3

# Drop fillers and repetitions ("um", "uh", "I I think")
./target/release/transcribe -m models/coscribe-0.5B-v1.1-rc08 --transcript-mode clean call.wav

# Several files — each transcript is preceded by [filename] on stderr
./target/release/transcribe -m models/coscribe-0.5B-v1.1-rc08 a.wav b.flac c.mp3

# Show load progress and per-file timing
./target/release/transcribe -m models/coscribe-0.5B-v1.1-rc08 -v recording.wav
```

Transcripts go to stdout, logs to stderr.

```
OPTIONS:
    -m, --model-dir         Path to the model directory
    -l, --language          Language code, or "auto" [default: en]
        --transcript-mode   "verbatim" (default) or "clean"
        --max-tokens        Max tokens to generate per audio chunk [default: 448]
    -v, --verbose           Info logging (-vv for debug)
    -h, --help              Print help
```

**Languages:** `ar` `de` `el` `en` `es` `fr` `it` `ja` `ko` `nl` `pl` `pt` `vi` `zh`,
or `auto`.

**Audio:** WAV, FLAC, MP3, AAC, OGG — anything
[symphonia](https://github.com/pdeljanov/Symphonia) decodes. Audio is converted to
16 kHz mono. Files longer than 35 s are cut into consecutive chunks at the quietest
point in the last 5 s of each chunk, and the chunk transcripts are joined.

**Not implemented:** word-level timestamps (the model's auxiliary CTC and
word-boundary heads are not used). Output is always punctuated.

### API server

`transcribe-server` is an OpenAI-compatible HTTP server; it loads the model once at
startup and serialises requests through it.

```bash
./target/release/transcribe-server --model-dir models/coscribe-0.5B-v1.1-rc08 --port 8080

curl -X POST http://localhost:8080/v1/audio/transcriptions \
  -F "file=@recording.wav" \
  -F "model=coscribe" \
  -F "language=en"
# {"text":"…"}
```

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/audio/transcriptions` | Transcribe audio — OpenAI compatible |
| `GET`  | `/health` | Liveness probe → `{"status":"ok"}` |

| Form field | Required | Default | Notes |
|------------|----------|---------|-------|
| `file` | yes | — | Audio bytes |
| `model` | yes | — | Any string; ignored |
| `language` | no | server's `--language` | Language code or `auto` |
| `response_format` | no | `json` | `json`, `text`, `verbose_json`, `srt`, `vtt` |
| `temperature`, `prompt` | no | — | Ignored; decoding is always greedy |

`srt` and `vtt` contain a single cue spanning the whole file. The server always uses
the `verbatim` transcript mode.

```
OPTIONS:
    -m, --model-dir     Model directory (required)
        --host          Bind address [default: 0.0.0.0]
    -p, --port          Port [default: 8080]
    -l, --language      Default language when the client sends none [default: en]
        --max-tokens    Max tokens per audio chunk [default: 448]
    -v, --verbose       Logging (-v info, -vv debug)
```

Any OpenAI client works by pointing `base_url` at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-used")
with open("recording.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="coscribe", file=f).text)
```

### Use as a library

The CLI and the server are thin wrappers around the `cohere_transcribe_rs` library in
this package. `Model` loads a checkpoint once; `Model::transcribe` takes 16 kHz mono
samples and handles chunking of long audio.

```rust
use anyhow::Result;
use cohere_transcribe_rs::audio;
use cohere_transcribe_rs::model::{Model, TranscribeOptions};

fn main() -> Result<()> {
    // Loading is the slow part — do it once and reuse the model.
    let model = Model::load("models/coscribe-0.5B-v1.1-rc08".as_ref())?;

    // Decode any supported format to 16 kHz mono f32 samples.
    let samples = audio::load_audio("recording.wav", model.mel_cfg.sample_rate)?;

    let text = model.transcribe(
        &samples,
        &TranscribeOptions {
            language: "en",        // or "auto"
            punctuation: true,     // ignored by coscribe models
            transcript_mode: None, // None = "verbatim"; Some("clean") drops fillers
            max_tokens: 448,       // per audio chunk
        },
    )?;

    println!("{text}");
    Ok(())
}
```

The same program is in `examples/transcribe_file.rs`:

```bash
cargo run --release --no-default-features --features mlx \
  --example transcribe_file -- models/coscribe-0.5B-v1.1-rc08 tests/fixtures/sample2.wav
```

To use it from your own crate, depend on a checkout of this repository (the coscribe
support is newer than the version published on crates.io) and pick one backend:

```toml
[dependencies]
anyhow = "1"

# MLX (macOS Apple Silicon)
cohere-transcribe-rs = { path = "../cohere_transcribe_rs", default-features = false, features = ["mlx"] }

# …or libtorch (the default feature)
# cohere-transcribe-rs = { path = "../cohere_transcribe_rs" }
```

Build your crate with the same prerequisites as this one. Two differences for the
libtorch backend, because this package's own build settings do not carry over to
dependents:

- set `LIBTORCH_BYPASS_VERSION_CHECK=1` alongside `LIBTORCH` when building;
- libtorch's path is not baked into *your* binary, so run it with
  `LD_LIBRARY_PATH=$LIBTORCH/lib` (Linux) or `DYLD_LIBRARY_PATH=$LIBTORCH/lib` (macOS),
  or add an rpath in your own `build.rs`.

With MLX nothing extra is needed: `mlx.metallib` is copied next to your binary.

Other useful items: `Model::validate_language`, `Model::validate_transcript_mode`, and
the `supported_languages` field. A `Model` is not safe to call from several threads at
once; the server wraps it in a mutex.

---

## 4. Test

**Unit tests** (mel filterbank, tokenizer decoding, chunk splitting). They link the
selected backend, so pass the same environment as for the build:

```bash
# macOS MLX
cargo test --release --lib --no-default-features --features mlx
# macOS libtorch
LIBTORCH=$PWD/libtorch CARGO_TARGET_DIR=target/tch cargo test --release --lib
# Linux
LIBTORCH=/opt/libtorch cargo test --release --lib
```

**End to end** with the bundled fixtures:

```bash
./target/release/transcribe -m models/coscribe-0.5B-v1.1-rc08 \
  tests/fixtures/sample1.wav tests/fixtures/sample2.wav
```

Expected output, identical for both models and both backends:

```
Thank you for your contribution to the most recent issue of Computer. We sincerely appreciate your work and we hope you enjoy the entire issue.
The quick brown fox jumps over the lazy dog.
```

**Server:**

```bash
./target/release/transcribe-server -m models/coscribe-0.5B-v1.1-rc08 --port 8080 &
curl -s http://localhost:8080/health
curl -s -X POST http://localhost:8080/v1/audio/transcriptions \
  -F "file=@tests/fixtures/sample2.wav" -F "model=coscribe"
# {"text":"The quick brown fox jumps over the lazy dog."}
```

---

## 5. Performance

Measured on one machine — a MacBook Pro **M4 Pro** (8 performance + 4 efficiency cores,
64 GB) — in three configurations:

- **macOS MLX** — Metal GPU
- **macOS libtorch** — CPU, libtorch 2.7.0
- **Docker Ubuntu** — Ubuntu 24.04 aarch64 container in Docker Desktop (12 virtual
  CPUs, 8 GB VM), CPU, libtorch from the PyTorch 2.7.1 wheel

Times are warm, in-process transcription times (mel features + encoder + greedy
decode) as printed by `-v`, taking the median of three runs in one process. Model
weights are stored as BF16 and expanded to F32 at load. "× real time" is audio
duration ÷ transcription time on the 312 s file.

| Model | Configuration | 4.2 s clip | 7.9 s clip | 44.6 s clip | 312 s clip | × real time | Model load | Peak RSS |
|-------|---------------|-----------|-----------|------------|-----------|-------------|------------|----------|
| 0.5B | macOS MLX (GPU) | 0.07 s | 0.12 s | 0.55 s | 3.75 s | **83×** | 0.4 s | 2.8 GB |
| 0.5B | macOS libtorch (CPU) | 0.18 s | 0.27 s | 1.11 s | 7.32 s | **43×** | 0.5 s | 3.2 GB |
| 0.5B | Docker Ubuntu (virtual CPU) | 0.32 s | 0.54 s | 2.86 s | 20.9 s | **15×** | 1.1 s | 2.8 GB |
| 2B | macOS MLX (GPU) | 0.25 s | 0.42 s | 1.44 s | 12.7 s | **25×** | 2.8 s | 12.3 GB |
| 2B | macOS libtorch (CPU) | 0.46 s | 0.70 s | 2.67 s | 17.8 s | **18×** | 2.0 s | 12.7 GB |
| 2B | Docker Ubuntu (virtual CPU) | not measured | | | | | | |

The Docker row was run with `OMP_NUM_THREADS=8`, the fastest setting (see below). The
2B model was not measured in Docker: it needs ~13 GB and the Docker Desktop VM had 8 GB.

### Fastest thread setting (Docker)

**`OMP_NUM_THREADS=8`** — the number of performance cores — was the fastest setting.
0.5B model, 44.6 s clip:

| `OMP_NUM_THREADS` | 1 | 2 | 4 | 6 | **8** | 9 | 10 | 11 | 12 (default) |
|-------------------|---|---|---|---|-------|---|----|----|--------------|
| Transcription time | 12.3 s | 7.0 s | 4.0 s | 3.2 s | **2.7–2.8 s** | 4.6 s | 4.8 s | 5.7 s | 5.8–7.4 s |

Time falls steadily up to 8 threads and jumps as soon as a ninth is added. By default
libtorch starts one thread per virtual CPU and splits each operation evenly between
them; the VM presents the four efficiency cores as ordinary CPUs, so beyond 8 threads
every operation waits on a slower core. `OMP_WAIT_POLICY=passive` did not help
(8.1 s at 12 threads).

### Notes

- **Docker is 2.5–3× slower than libtorch on macOS** even at the best thread count.
  The cause was not isolated; the Linux build uses OpenBLAS where the macOS build uses
  Apple's Accelerate, and it runs inside a VM.
- The test clips are synthetic or read speech. Short clips are the two fixtures in
  `tests/fixtures/`; the long ones are text-to-speech.

---

## Troubleshooting

**`xcrun: error: unable to find utility "metal"`** (macOS MLX build)
`xcode-select` points at the Command Line Tools, or the Metal toolchain is not
installed. Run the two commands under [macOS — MLX](#macos-apple-silicon--mlx-gpu).

**`Unable to build metal library from source`** at runtime (macOS MLX)
An earlier build ran without the Metal compiler and left broken generated shader
sources behind. Delete them and rebuild:
```bash
rm -rf target/release/build/cohere-transcribe-rs-*
cargo build --release --no-default-features --features mlx
```

**`undefined reference to _gfortran_…`** at link time (Linux, PyTorch-wheel libtorch)
Add `RUSTFLAGS="-C link-arg=-Wl,-rpath-link,/opt/torchwheel/torch.libs"`.

**`Illegal instruction` (exit 132)** (Linux aarch64)
The second-state libtorch build requires SVE. Use the PyTorch-wheel libtorch instead
(see "aarch64 without SVE").

**Process killed (exit 137)**
Out of memory. See the RAM column in [Get the model](#1-get-the-model); in Docker,
raise Docker Desktop's memory limit.

**`SIGBUS` while compiling, or `ELF section name out of range` while linking** (Docker on macOS)
The source, target directory, or libtorch is on a macOS volume mount. Move it to the
container's own filesystem.
