# Cohere Transcribe in Rust

Rust implementation of the Cohere Transcribe 2.0 speech-to-text models
(`cohere_asr_v2`):
[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B)
and
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (0.5B).
Includes a self-contained CLI and an OpenAI-compatible API server. No Python or
PyTorch is needed to build or run.

Supports Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean,
Dutch, Polish, Portuguese, Vietnamese, and Chinese, with optional language
auto-detection and optional [word timestamps](#word-timestamps).

Two compute backends, selected at compile time. Both produce the same transcripts as
the reference Python implementation (see [Test](#4-test)).

| Backend | Platform | Build flags | Runs on |
|---------|----------|-------------|---------|
| **MLX** | macOS Apple Silicon | `--no-default-features --features mlx` | Apple GPU (Metal) |
| **libtorch** (default) | Linux x86\_64 / aarch64, macOS Apple Silicon | *(none)* | CPU |

---

## Quick start

Download a pre-built release — no Rust toolchain needed.

```bash
# 1. Binaries (macOS Apple Silicon; see the table below for Linux)
curl -LO https://github.com/second-state/cohere_transcribe_rs/releases/latest/download/transcribe-macos-aarch64.zip
unzip transcribe-macos-aarch64.zip && cd transcribe-macos-aarch64

# 2. Model (public, no login needed)
pip install huggingface_hub
huggingface-cli download CohereLabs/cohere-transcribe-2.0-nano \
  --local-dir models/cohere-transcribe-2.0-nano

# 3. Run the CLI
curl -LO https://github.com/second-state/cohere_transcribe_rs/raw/main/tests/fixtures/sample2.wav
./transcribe --model-dir models/cohere-transcribe-2.0-nano sample2.wav
# The quick brown fox jumps over the lazy dog.

# 4. …or the OpenAI-compatible server
./transcribe-server --model-dir models/cohere-transcribe-2.0-nano --port 8080
```

| Platform | Package | Backend |
|----------|---------|---------|
| macOS Apple Silicon (macOS 14+) | `transcribe-macos-aarch64.zip` | MLX, Apple GPU |
| Linux x86\_64 | `transcribe-linux-x86_64.zip` | libtorch, CPU (bundled) |
| Linux aarch64 with SVE (Graviton3+, Ampere, …) | `transcribe-linux-aarch64.zip` | libtorch, CPU (bundled) |

Each package contains `transcribe`, `transcribe-server`, and the runtime libraries they
need; keep the files together. All packages are on the
[releases page](https://github.com/second-state/cohere_transcribe_rs/releases). On Linux,
set `OMP_NUM_THREADS` to the number of physical cores if the machine has
efficiency cores or hyper-threading. For Linux aarch64 without SVE, or macOS with
libtorch, build from source.

The rest of this README covers the models, [building from source](#2-build), the
[API server](#api-server) and [using the crate as a library](#use-as-a-library). Its
examples use `./target/release/transcribe`, the path of a source build; with a release
package that is `./transcribe`.

---

## 1. Get the model

```bash
pip install huggingface_hub
huggingface-cli download CohereLabs/cohere-transcribe-2.0-nano \
  --local-dir models/cohere-transcribe-2.0-nano
# and/or the larger model:
huggingface-cli download CohereLabs/cohere-transcribe-2.0 \
  --local-dir models/cohere-transcribe-2.0
```

The binaries read four files from the model directory: `config.json`,
`processor_config.json`, `tokenizer.json`, and `model.safetensors`. There is no
vocabulary-extraction step.

| Model | Download | RAM needed at runtime |
|-------|----------|-----------------------|
| [`cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (0.5B) | 0.9 GB | ~4 GB |
| [`cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) | 4.3 GB | ~13 GB |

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

Of the three Linux variants, only "aarch64 without SVE" has been run with the Transcribe 2.0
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
./target/release/transcribe --model-dir models/cohere-transcribe-2.0-nano recording.wav

# Another language
./target/release/transcribe -m models/cohere-transcribe-2.0-nano --language fr speech.mp3

# Let the model detect the language
./target/release/transcribe -m models/cohere-transcribe-2.0-nano --language auto speech.mp3

# Drop fillers and repetitions ("um", "uh", "I I think")
./target/release/transcribe -m models/cohere-transcribe-2.0-nano --transcript-mode clean call.wav

# Several files — each transcript is preceded by [filename] on stderr
./target/release/transcribe -m models/cohere-transcribe-2.0-nano a.wav b.flac c.mp3

# Time every word (see "Word timestamps" below)
./target/release/transcribe -m models/cohere-transcribe-2.0-nano --word-timestamps recording.wav

# Show load progress and per-file timing
./target/release/transcribe -m models/cohere-transcribe-2.0-nano -v recording.wav
```

Transcripts go to stdout, logs to stderr.

```
OPTIONS:
    -m, --model-dir         Path to the model directory
    -l, --language          Language code, or "auto" [default: en]
        --transcript-mode   "verbatim" (default) or "clean"
        --word-timestamps   Also print the start and end time of every word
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

Output is always punctuated.

### Word timestamps

Off by default. With `--word-timestamps` the transcript line is followed by one line
per word: start time, end time (seconds), word.

```
$ ./target/release/transcribe -m models/cohere-transcribe-2.0-nano --word-timestamps mr_quilter.wav
Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.
   0.54    0.78  Mr.
   0.79    1.26  Quilter
   1.26    1.43  is
   1.43    1.53  the
   …
```

Times come from the model's own timestamp heads, as in the reference implementation:
the transcript is force-aligned to the word timestamp (CTC) head on 80 ms frames, then
the word boundary head refines each start and end to 10 ms. Details:

- A word keeps its punctuation (`classes,`); a token that is only punctuation gets no
  entry.
- Chinese and Japanese are timed token by token (usually one or two characters), since
  they are written without spaces. This also works with `--language auto`.
- Long audio is timed chunk by chunk and the times are shifted to the whole file.
- The transcript is the same with or without the flag.

### API server

`transcribe-server` is an OpenAI-compatible HTTP server; it loads the model once at
startup and serialises requests through it.

```bash
./target/release/transcribe-server --model-dir models/cohere-transcribe-2.0-nano --port 8080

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
| `timestamp_granularities[]` | no | — | `word` adds word timestamps; requires `response_format=verbose_json` (as in the OpenAI API). `segment` is accepted and changes nothing |
| `temperature`, `prompt` | no | — | Ignored; decoding is always greedy |

`srt` and `vtt` contain a single cue spanning the whole file. The server always uses
the `verbatim` transcript mode.

Word timestamps use the OpenAI request and response shape:

```bash
curl -X POST http://localhost:8080/v1/audio/transcriptions \
  -F "file=@recording.wav" -F "model=coscribe" \
  -F "response_format=verbose_json" -F "timestamp_granularities[]=word"
# {"task":"transcribe","language":"en","duration":5.855,"text":"Mr. Quilter is …",
#  "segments":[…],
#  "words":[{"word":"Mr.","start":0.54,"end":0.78},{"word":"Quilter","start":0.79,"end":1.26},…]}
```

```
OPTIONS:
    -m, --model-dir     Model directory (required)
        --host          Bind address [default: 0.0.0.0]
    -p, --port          Port [default: 8080]
    -l, --language      Default language when the client sends none [default: en]
        --max-tokens    Max tokens per audio chunk [default: 448]
        --max-upload-mb Largest accepted upload, in MB [default: 256]
    -v, --verbose       Logging (-v info, -vv debug)
```

Any OpenAI client works by pointing `base_url` at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-used")
with open("recording.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="coscribe", file=f).text)

# With word timestamps
with open("recording.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        model="coscribe", file=f,
        response_format="verbose_json", timestamp_granularities=["word"],
    )
for w in result.words:
    print(w.start, w.end, w.word)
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
    let model = Model::load("models/cohere-transcribe-2.0-nano".as_ref())?;

    // Decode any supported format to 16 kHz mono f32 samples.
    let samples = audio::load_audio("recording.wav", model.mel_cfg.sample_rate)?;

    let text = model.transcribe(
        &samples,
        &TranscribeOptions {
            language: "en",        // or "auto"
            punctuation: true,     // ignored by Transcribe 2.0 models
            transcript_mode: None, // None = "verbatim"; Some("clean") drops fillers
            max_tokens: 448,       // per audio chunk
            word_timestamps: false, // true + transcribe_detailed() times every word
        },
    )?;

    println!("{text}");
    Ok(())
}
```

For word timestamps call `transcribe_detailed`, which returns the text plus a
`Vec<Word>` (`text`, `start`, `end` in seconds):

```rust
let result = model.transcribe_detailed(
    &samples,
    &TranscribeOptions { word_timestamps: true, ..Default::default() },
)?;
for word in result.words.unwrap_or_default() {
    println!("{:.2} {:.2} {}", word.start, word.end, word.text);
}
```

The same program is in `examples/transcribe_file.rs`:

```bash
cargo run --release --no-default-features --features mlx \
  --example transcribe_file -- models/cohere-transcribe-2.0-nano tests/fixtures/sample2.wav
```

To use it from your own crate, depend on a checkout of this repository (Transcribe 2.0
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

Other useful items: `Model::validate_language`, `Model::validate_transcript_mode`,
`Model::supports_word_timestamps`, and the `supported_languages` field. A `Model` is not safe to call from several threads at
once; the server wraps it in a mutex.

---

## 4. Test

**Unit tests** (mel filterbank, dither, tokenizer decoding, chunk splitting, word
alignment). They link the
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
./target/release/transcribe -m models/cohere-transcribe-2.0-nano \
  tests/fixtures/sample1.wav tests/fixtures/sample2.wav
```

Expected output, identical for both models and both backends:

```
Thank you for your contribution to the most recent issue of Computer. We sincerely appreciate your work and we hope you enjoy the entire issue.
The quick brown fox jumps over the lazy dog.
```

**Against the reference implementation.** The Rust output was compared with the
reference `transformers` implementation (float32) on 16 clips — English, Chinese,
French, Japanese, `auto`, `clean`, 4 s to 312 s — for both models:

| | Result |
|---|---|
| Transcripts | identical on all 16 clips, both models, MLX and libtorch (and Docker, 0.5B) |
| Word timestamps | 2,546 words compared; same words, same times, except one word start that differs by 10 ms (0.5B) |
| `--language auto` on Chinese | Rust times each token; the reference returns the whole text as one word (a known limitation there) |

**Against the official test samples.** Each model repository ships 28 FLEURS clips
(14 languages) with the transcripts and word times `transformers` gives in float32
(`tests/samples.json`). Every clip was run in `verbatim` and `clean` mode with
`--word-timestamps`:

| Model | Backend | Transcripts identical | Word timings identical |
|---|---|---|---|
| nano | macOS MLX | 56 / 56 | 56 / 56 (1,906 words) |
| nano | macOS libtorch | 56 / 56 | 56 / 56 (1,906 words) |
| 2B | macOS MLX | 55 / 56 | 56 / 56 (1,883 words) |
| 2B | macOS libtorch | 56 / 56 | 56 / 56 (1,883 words) |

The one difference is a comma in a Japanese clip (`ja_jp-1744__row_000641`, verbatim).
The MLX backend keeps the decoder weights in float16 for speed, which can flip a
near-tie between two tokens; with float32 weights MLX also matches 56 / 56.

The reference's own fixture for the LibriSpeech "Mr. Quilter" clip
(`Mr.` 0.54–0.78, `Quilter` 0.79–1.26, … `gospel.` 4.84–5.43 for 0.5B) is reproduced
exactly.

**Server:**

```bash
./target/release/transcribe-server -m models/cohere-transcribe-2.0-nano --port 8080 &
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
decode, plus alignment when word timestamps are on) as printed by `-v`, taking the
median of the later runs in one process. Model weights are stored as BF16 and expanded
to F32 at load. "× real time" is audio duration ÷ transcription time on the 312 s file.

**Plain transcription**

| Model | Configuration | 4.2 s clip | 8.0 s clip | 44.6 s clip | 312 s clip | × real time | Model load | Peak memory |
|-------|---------------|-----------|-----------|------------|-----------|-------------|------------|-------------|
| 0.5B | macOS MLX (GPU) | 0.05 s | 0.09 s | 0.42 s | 1.67 s | **187×** | 0.2 s | 3.9 GB |
| 0.5B | macOS libtorch (CPU) | 0.15 s | 0.24 s | 1.05 s | 3.98 s | **79×** | 0.2 s | 3.0 GB |
| 0.5B | Docker Ubuntu (virtual CPU) | 0.29 s | 0.51 s | 2.79 s | 13.0 s | **24×** | 0.3 s | 3.3 GB |
| 2B | macOS MLX (GPU) | 0.13 s | 0.22 s | 1.04 s | 5.27 s | **59×** | 0.6 s | 12.0 GB |
| 2B | macOS libtorch (CPU) | 0.40 s | 0.58 s | 2.52 s | 11.6 s | **27×** | 0.6 s | 13.2 GB |
| 2B | Docker Ubuntu (virtual CPU) | not measured | | | | | | |

**With word timestamps** (`--word-timestamps`) — 2–8 % slower

| Model | Configuration | 4.2 s clip | 8.0 s clip | 44.6 s clip | 312 s clip | × real time | Peak memory |
|-------|---------------|-----------|-----------|------------|-----------|-------------|-------------|
| 0.5B | macOS MLX (GPU) | 0.05 s | 0.09 s | 0.45 s | 1.81 s | **173×** | 4.1 GB |
| 0.5B | macOS libtorch (CPU) | 0.16 s | 0.24 s | 1.09 s | 4.18 s | **75×** | 3.1 GB |
| 0.5B | Docker Ubuntu (virtual CPU) | 0.30 s | 0.56 s | 3.01 s | 13.8 s | **23×** | 3.5 GB |
| 2B | macOS MLX (GPU) | 0.14 s | 0.23 s | 1.08 s | 5.43 s | **57×** | 12.2 GB |
| 2B | macOS libtorch (CPU) | 0.40 s | 0.60 s | 2.56 s | 11.8 s | **27×** | 13.2 GB |

The first timestamp request in a process also loads the tokenizer and builds the
timestamp vocabulary (about 20 ms, once).

The Docker rows were run with `OMP_NUM_THREADS=8`, the fastest setting (see below). The
2B model was not measured in Docker: it needs ~13 GB and the Docker Desktop VM had 8 GB.
Peak memory is the process's peak footprint (on macOS this includes GPU memory; in
Docker it is peak RSS). On the CPU backends the peak is reached while loading.

Long recordings run at a higher multiple of real time than short ones because their
35 s chunks are decoded together as one batch.

### Compared with the reference Python implementation

Same machine, same clips, the reference `transformers` implementation
(`CohereAsrV2ForConditionalGeneration`, PyTorch 2.10, float32, greedy decoding), timed
warm from `apply_transcription_request` through `decode` (and `align_word_timestamps`
for the timestamp rows).

Each cell is Python time → Rust time, with the speed-up in bold.

**Plain transcription**

| Model | Hardware | Python → Rust | 4.2 s clip | 8.0 s clip | 44.6 s clip | 312 s clip |
|-------|----------|---------------|-----------|-----------|------------|-----------|
| 0.5B | GPU | PyTorch MPS → MLX | 0.09 → 0.05 s **1.7×** | 0.17 → 0.09 s **1.9×** | 0.87 → 0.42 s **2.1×** | 2.25 → 1.67 s **1.3×** |
| 0.5B | CPU | PyTorch → libtorch | 0.75 → 0.15 s **4.9×** | 0.85 → 0.24 s **3.6×** | 3.7 → 1.05 s **3.5×** | 5.58 → 3.98 s **1.4×** |
| 2B | GPU | PyTorch MPS → MLX | 0.20 → 0.13 s **1.5×** | 0.36 → 0.22 s **1.6×** | 1.94 → 1.04 s **1.9×** | 6.82 → 5.27 s **1.3×** |
| 2B | CPU | PyTorch → libtorch | 2.30 → 0.40 s **5.8×** | 2.49 → 0.58 s **4.3×** | 9.9 → 2.52 s **3.9×** | 17.5 → 11.6 s **1.5×** |

**With word timestamps** (the reference cannot produce them on MPS, so its CPU time is
the only Python figure)

| Model | Python → Rust | 4.2 s clip | 8.0 s clip | 44.6 s clip | 312 s clip |
|-------|---------------|-----------|-----------|------------|-----------|
| 0.5B | PyTorch CPU → libtorch CPU | 1.11 → 0.16 s **7.1×** | 1.21 → 0.24 s **5.0×** | 3.1 → 1.09 s **2.8×** | 5.79 → 4.18 s **1.4×** |
| 0.5B | PyTorch CPU → MLX GPU | 1.11 → 0.05 s **21×** | 1.21 → 0.09 s **13×** | 3.1 → 0.45 s **6.8×** | 5.79 → 1.81 s **3.2×** |
| 2B | PyTorch CPU → libtorch CPU | 3.93 → 0.40 s **9.8×** | 4.14 → 0.60 s **6.9×** | 8.0 → 2.56 s **3.1×** | 18.1 → 11.8 s **1.5×** |
| 2B | PyTorch CPU → MLX GPU | 3.93 → 0.14 s **29×** | 4.14 → 0.23 s **18×** | 8.0 → 1.08 s **7.4×** | 18.1 → 5.43 s **3.3×** |

**Startup and peak memory.** Startup is wall-clock time from launching the process to
the model being ready to transcribe — for Python that includes starting the interpreter
and importing `torch` and `transformers`. Model files were already in the OS file cache.

| Model | Hardware | Python → Rust | Startup | Peak memory |
|-------|----------|---------------|---------|-------------|
| 0.5B | GPU | PyTorch MPS → MLX | 1.74 → 0.17 s **10×** | 6.0 → 3.9 GB (35 % less) |
| 0.5B | CPU | PyTorch → libtorch | 1.52 → 0.25 s **6.1×** | 5.7 → 3.0 GB (47 % less) |
| 2B | GPU | PyTorch MPS → MLX | 2.62 → 0.59 s **4.4×** | 13.0 → 12.0 GB (8 % less) |
| 2B | CPU | PyTorch → libtorch | 1.91 → 0.74 s **2.6×** | 11.9 → 13.2 GB (11 % more) |

- The outputs are the same: on 16 test clips both Rust backends produce the reference's
  transcript exactly, and the same word times (see [Test](#4-test)).
- The gap is largest on short clips and narrows on long recordings, where both
  implementations spend most of their time in the same large matrix products.
- The reference could not produce word timestamps on MPS: `generate(...,
  return_word_timestamp_logits=True)` fails there with
  `'EncoderDecoderCache' object has no attribute 'layers'`.
- Python's 44.6 s CPU times varied between runs (3.1–3.8 s and 7.8–9.9 s), which is why
  the timestamp rows are not slower than the plain ones for that clip.

### Fastest thread setting (Docker)

**`OMP_NUM_THREADS=8`** — the number of performance cores — was the fastest setting.
0.5B model, 44.6 s clip:

| `OMP_NUM_THREADS` | 1 | 2 | 4 | 6 | **8** | 9 | 10 | 11 | 12 (default) |
|-------------------|---|---|---|---|-------|---|----|----|--------------|
| Transcription time | 12.3 s | 7.0 s | 4.0 s | 3.2 s | **2.7–2.8 s** | 4.6 s | 4.8 s | 5.7 s | 5.8–7.4 s |

(Measured before the later optimisations; the 8-thread time for this clip is
unchanged.) Time falls steadily up to 8 threads and jumps as soon as a ninth is added. By default
libtorch starts one thread per virtual CPU and splits each operation evenly between
them; the VM presents the four efficiency cores as ordinary CPUs, so beyond 8 threads
every operation waits on a slower core. `OMP_WAIT_POLICY=passive` did not help
(8.1 s at 12 threads).

### Notes

- **Docker is 2–3.5× slower than libtorch on macOS** even at the best thread count.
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
