#!/usr/bin/env python3
"""Check a build against the test samples shipped with a Cohere Transcribe 2.0 model.

Each model repository has `tests/samples.json`: 28 clips with the transcript and word
times that the reference `transformers` implementation gives in float32, in `verbatim`
and `clean` mode. This runs the CLI on every clip with `--word-timestamps` and compares.

    python3 tools/check_samples.py target/release/transcribe models/cohere-transcribe-2.0-nano

On macOS (MLX and libtorch) the output is identical to the reference, bar one comma with
the 2B model on MLX. Other platforms use other math libraries, and a near-tie between two
tokens can go the other way, so the exit status only fails below `--min-match`.
Standard library only.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("binary", help="path to the transcribe binary")
parser.add_argument("model_dir", help="model directory containing tests/samples.json")
parser.add_argument("--min-match", type=float, default=0.9,
                    help="fail if a smaller share of runs matches exactly (default 0.9)")
args = parser.parse_args()

manifest = json.load(open(os.path.join(args.model_dir, "tests", "samples.json")))

runs = text_ok = words_ok = n_words = time_diffs = errors = 0
notes = []
for sample in manifest["samples"]:
    wav = os.path.join(args.model_dir, "tests", sample["audio"])
    if hashlib.sha256(open(wav, "rb").read()).hexdigest() != sample["audio_sha256"]:
        sys.exit(f"{wav}: checksum does not match samples.json")
    for mode, expected in sample["outputs"].items():
        runs += 1
        tag = f"{sample['sample_id']} {mode}"
        out = subprocess.run(
            [args.binary, "-m", args.model_dir, "--language", sample["language"],
             "--transcript-mode", mode, "--word-timestamps", wav],
            capture_output=True, text=True)
        if out.returncode != 0:
            errors += 1
            notes.append(f"{tag}: exit {out.returncode}: {out.stderr.strip()[-300:]}")
            continue
        lines = out.stdout.rstrip("\n").split("\n")
        words = []
        for line in lines[1:]:
            start, end, word = line.split(None, 2)
            words.append([word, float(start), float(end)])

        if lines[0] == expected["transcript"]:
            text_ok += 1
        else:
            notes.append(f"{tag}: transcript\n     got  {lines[0]}\n     want {expected['transcript']}")

        want = expected["words"]
        n_words += len(want)
        if [w[0] for w in words] != [w[0] for w in want]:
            notes.append(f"{tag}: word list differs ({len(words)} words, expected {len(want)})")
            continue
        moved = [(g, w) for g, w in zip(words, want)
                 if abs(g[1] - w[1]) > 0.005 or abs(g[2] - w[2]) > 0.005]
        time_diffs += len(moved)
        for g, w in moved:
            notes.append(f"{tag}: {g[0]!r} at ({g[1]}, {g[2]}), expected ({w[1]}, {w[2]})")
        if not moved:
            words_ok += 1

print(f"{manifest['model']}: {runs} runs")
print(f"  transcripts identical:  {text_ok}/{runs}")
print(f"  word timings identical: {words_ok}/{runs}  ({n_words} words, {time_diffs} times differ)")
for note in notes:
    print("  - " + note)

if errors or min(text_ok, words_ok) < args.min_match * runs:
    sys.exit(1)
