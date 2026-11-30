//! Word timestamps for cohere_asr_v2 models (backend-neutral, pure Rust).
//!
//! Follows `CohereAsrV2Processor.align_word_timestamps` of the reference:
//!
//!   1. Each word of the transcript is normalised (NFKC, case folding, no
//!      punctuation) and mapped to the word timestamp head's CTC vocabulary,
//!      which is derived from the tokenizer.
//!   2. The labels are force-aligned on the head's log-probabilities
//!      (one frame = `subsampling_factor` spectrogram frames = 80 ms).
//!   3. The word boundary head scores a word start and a word end at every
//!      spectrogram frame (10 ms); a dynamic program moves each boundary to
//!      where the head scores it highest, near the CTC alignment.
//!
//! The backend only provides the two heads' logits (`ChunkLogits`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

use crate::config::ProcessorConfig;

const SPM_WORD_START: char = '\u{2581}';
const CTC_UNKNOWN_PIECE: &str = "<unk>";

/// One word with its start and end time in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Timestamp head outputs for one audio chunk.
pub struct ChunkLogits {
    /// Word timestamp (CTC) head logits, row-major `(ctc_frames, classes)`.
    pub ctc: Vec<f32>,
    pub ctc_frames: usize,
    pub classes: usize,
    /// Word boundary head logits, row-major `(mel_frames, 2)`: word start and
    /// word end. `None` for checkpoints without a boundary head.
    pub boundary: Option<Vec<f32>>,
    /// Number of spectrogram frames of the chunk.
    pub mel_frames: usize,
}

/// Frame geometry and boundary placement settings.
pub struct AlignSettings {
    /// Spectrogram frames per CTC frame.
    pub subsampling_factor: usize,
    /// Seconds per spectrogram frame.
    pub hop_seconds: f64,
    pub window_frames: f64,
    pub penalty: f64,
    pub min_duration_frames: usize,
}

impl AlignSettings {
    pub fn from_processor(processor: &ProcessorConfig) -> Self {
        let fe = &processor.feature_extractor;
        Self {
            subsampling_factor: processor.subsampling_factor,
            hop_seconds: fe.hop_length as f64 / fe.sampling_rate as f64,
            window_frames: processor.word_boundary_window_frames as f64,
            penalty: processor.word_boundary_penalty,
            min_duration_frames: processor.word_boundary_min_duration_frames,
        }
    }
}

// ---------------------------------------------------------------------------
// Text normalisation
// ---------------------------------------------------------------------------

/// Python's `str.isspace`.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn is_digit(c: char) -> bool {
    get_general_category(c) == GeneralCategory::DecimalNumber
}

enum CharClass {
    /// Control, format, unassigned, ... — dropped.
    Other,
    /// Punctuation or symbol — dropped, except a decimal point.
    PunctuationOrSymbol,
    Kept,
}

fn char_class(c: char) -> CharClass {
    use GeneralCategory::*;
    match get_general_category(c) {
        Control | Format | Surrogate | PrivateUse | Unassigned => CharClass::Other,
        ConnectorPunctuation | DashPunctuation | OpenPunctuation | ClosePunctuation
        | InitialPunctuation | FinalPunctuation | OtherPunctuation | MathSymbol
        | CurrencySymbol | ModifierSymbol | OtherSymbol => CharClass::PunctuationOrSymbol,
        _ => CharClass::Kept,
    }
}

/// Normalise text for the CTC vocabulary: NFKC, case folding, no control
/// characters, punctuation or symbols except a decimal point between
/// digits, single spaces (none with `keep_spaces = false`).
pub(crate) fn normalize_ctc_text(text: &str, keep_spaces: bool) -> String {
    let chars: Vec<char> = text.nfkc().collect();
    let mut out = String::new();
    let mut last_was_space = false;
    for (index, &c) in chars.iter().enumerate() {
        if is_space(c) {
            if keep_spaces && !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
            continue;
        }
        last_was_space = false;
        match char_class(c) {
            CharClass::Other => {}
            CharClass::PunctuationOrSymbol => {
                let between_digits = index > 0
                    && index + 1 < chars.len()
                    && is_digit(chars[index - 1])
                    && is_digit(chars[index + 1]);
                // Without spaces (single pieces, Chinese and Japanese) there
                // is no digit context: the point is kept.
                if (c == '.' || c == '\u{66b}') && (between_digits || !keep_spaces) {
                    out.push('.');
                }
            }
            CharClass::Kept => {
                let mut buf = [0u8; 4];
                out.push_str(&caseless::default_case_fold_str(c.encode_utf8(&mut buf)));
            }
        }
    }
    let trimmed = out.trim_matches(is_space);
    if keep_spaces {
        trimmed.to_string()
    } else {
        trimmed.replace(' ', "")
    }
}

fn is_byte_fallback_piece(piece: &str) -> bool {
    let b = piece.as_bytes();
    b.len() == 6
        && piece.starts_with("<0x")
        && b[5] == b'>'
        && b[3].is_ascii_hexdigit()
        && b[4].is_ascii_hexdigit()
}

/// A tokenizer piece as a piece of the CTC vocabulary ("" if nothing is left).
pub(crate) fn normalize_ctc_piece(piece: &str) -> String {
    if is_byte_fallback_piece(piece) {
        return piece.to_string();
    }
    let (prefix, rest) = match piece.strip_prefix(SPM_WORD_START) {
        Some(rest) => (true, rest),
        None => (false, piece),
    };
    let body = normalize_ctc_text(rest, false);
    if body.is_empty() {
        String::new()
    } else if prefix {
        format!("{SPM_WORD_START}{body}")
    } else {
        body
    }
}

/// CJK ideographs and Japanese kana.
fn is_chinese_or_japanese_char(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F
        | 0x3040..=0x30FF
        | 0x31F0..=0x31FF
        | 0xFF66..=0xFF9F)
}

/// Whether most letters of `text` are Chinese characters or kana — the
/// reference's guess of a language written without spaces when the model
/// detected the language itself.
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let (mut letters, mut cjk) = (0usize, 0usize);
    for c in text.chars() {
        use GeneralCategory::*;
        if matches!(
            get_general_category(c),
            UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
        ) {
            letters += 1;
            cjk += is_chinese_or_japanese_char(c) as usize;
        }
    }
    2 * cjk > letters
}

// ---------------------------------------------------------------------------
// Forced alignment
// ---------------------------------------------------------------------------

/// Viterbi alignment of `labels` to CTC log-probabilities, as
/// `torchaudio.functional.forced_align`. `log_prob(t, label)` is the
/// log-probability of `label` at frame `t`. Returns the label (or `blank`)
/// of every frame. Needs `frames >= labels.len() + adjacent repeats`.
fn forced_align(
    log_prob: impl Fn(usize, u32) -> f32,
    frames: usize,
    labels: &[u32],
    blank: u32,
) -> Vec<u32> {
    let l = labels.len();
    let s = 2 * l + 1;
    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    let label_at = |i: usize| if i % 2 == 0 { blank } else { labels[i / 2] };

    let mut prev = vec![f32::NEG_INFINITY; s];
    let mut cur = vec![f32::NEG_INFINITY; s];
    let mut back = vec![0u8; frames * s];

    // States outside start..end cannot lie on a complete path.
    let mut start = if frames > l + repeats { 0 } else { 1 };
    let mut end = if s == 1 { 1 } else { 2 };
    for (i, alpha) in prev.iter_mut().enumerate().take(end).skip(start) {
        *alpha = log_prob(0, label_at(i));
    }

    for t in 1..frames {
        if frames - t <= l + repeats {
            if start % 2 == 1 && labels.get(start / 2) != labels.get(start / 2 + 1) {
                start += 1;
            }
            start += 1;
        }
        if t <= l + repeats {
            if end % 2 == 0 && end < 2 * l && labels[end / 2 - 1] != labels[end / 2] {
                end += 1;
            }
            end += 1;
        }

        cur.fill(f32::NEG_INFINITY);
        let mut first = start;
        if start == 0 {
            cur[0] = prev[0] + log_prob(t, blank);
            first = 1;
        }
        for i in first..end {
            let x0 = prev[i];
            let x1 = prev[i - 1];
            let x2 = if i % 2 != 0 && i != 1 && labels[i / 2] != labels[i / 2 - 1] {
                prev[i - 2]
            } else {
                f32::NEG_INFINITY
            };
            let (best, step) = if x2 > x1 && x2 > x0 {
                (x2, 2)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1)
            } else {
                (x0, 0)
            };
            cur[i] = best + log_prob(t, label_at(i));
            back[t * s + i] = step;
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let mut state = if prev[s - 1] > prev[s - 2] {
        s - 1
    } else {
        s - 2
    };
    let mut path = vec![blank; frames];
    for t in (0..frames).rev() {
        path[t] = label_at(state);
        state -= back[t * s + state] as usize;
    }
    path
}

/// `(start, end)` frames (end exclusive) of every run of one non-blank label
/// in an alignment path — one span per aligned label, in order.
fn merge_spans(path: &[u32], blank: u32) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut run_start = 0;
    for t in 1..=path.len() {
        if t == path.len() || path[t] != path[run_start] {
            if path[run_start] != blank {
                spans.push((run_start, t));
            }
            run_start = t;
        }
    }
    spans
}

// ---------------------------------------------------------------------------
// Word boundary placement
// ---------------------------------------------------------------------------

const UNREACHABLE: f64 = -1e18;

/// Dynamic program which places the start and end of every word,
/// `start_1 < end_1 <= start_2 < end_2 <= ...`, each word at least
/// `min_duration` frames long and each boundary within `window` frames of
/// its anchor, maximising the sum of the boundary scores minus `penalty` per
/// frame away from the anchors. Returns `None` if no placement exists.
fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let num_positions = start_scores.len() as i64;

    // Per boundary: window start, and for each position the best previous
    // position.
    let mut backpointers: Vec<(i64, Vec<usize>)> = Vec::with_capacity(2 * anchors.len());
    let mut prev_start = 0i64;
    let mut prev_values: Vec<f64> = Vec::new();
    // Running maximum of the previous values, and the latest position that
    // attains it.
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_index: Vec<usize> = Vec::new();

    for boundary in 0..2 * anchors.len() {
        let is_end = boundary % 2 == 1;
        let anchor = if is_end {
            anchors[boundary / 2].1
        } else {
            anchors[boundary / 2].0
        };
        let low = ((anchor - window).floor() as i64).max(0);
        let high = ((anchor + window).ceil() as i64).min(num_positions - 1);
        if low > high {
            return None;
        }
        let source = if is_end { end_scores } else { start_scores };
        let scores = (low..=high).map(|p| source[p as usize] - penalty * (p as f64 - anchor).abs());

        let mut pointers = Vec::new();
        let values: Vec<f64> = if boundary == 0 {
            scores.collect()
        } else {
            // An end comes at least `min_duration` frames after its start, a
            // start no earlier than the previous end.
            let gap = if is_end { min_duration as i64 } else { 0 };
            let last = prev_start + prev_values.len() as i64 - 1;
            scores
                .zip(low..=high)
                .map(|(score, position)| {
                    let latest = (position - gap).min(last) - prev_start;
                    if latest < 0 {
                        pointers.push(0);
                        return UNREACHABLE;
                    }
                    let latest = latest as usize;
                    pointers.push(prev_best_index[latest]);
                    let best = prev_best[latest];
                    if best > UNREACHABLE / 2.0 {
                        score + best
                    } else {
                        UNREACHABLE
                    }
                })
                .collect()
        };
        if values.iter().all(|&v| v < UNREACHABLE / 2.0) {
            return None;
        }

        prev_best = Vec::with_capacity(values.len());
        prev_best_index = Vec::with_capacity(values.len());
        let (mut best, mut best_index) = (f64::NEG_INFINITY, 0);
        for (i, &v) in values.iter().enumerate() {
            if v >= best {
                best = v;
                best_index = i;
            }
            prev_best.push(best);
            prev_best_index.push(best_index);
        }
        backpointers.push((prev_start, pointers));
        prev_start = low;
        prev_values = values;
    }

    // First position with the highest final value.
    let mut best = 0;
    for (i, &v) in prev_values.iter().enumerate() {
        if v > prev_values[best] {
            best = i;
        }
    }
    let mut position = prev_start + best as i64;
    let mut window_start = prev_start;
    let mut path = vec![position as usize];
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, pointers) = &backpointers[boundary];
        position = start + pointers[(position - window_start) as usize] as i64;
        window_start = *start;
        path.push(position as usize);
    }
    path.reverse();
    Some(path.chunks(2).map(|pair| (pair[0], pair[1])).collect())
}

fn log_sigmoid(x: f32) -> f32 {
    x.min(0.0) - (-x.abs()).exp().ln_1p()
}

fn round_to_centiseconds(seconds: f64) -> f64 {
    (seconds * 100.0).round() / 100.0
}

// ---------------------------------------------------------------------------
// Aligner
// ---------------------------------------------------------------------------

/// Maps transcripts to the word timestamp head's CTC vocabulary and aligns
/// them to the heads' logits.
pub struct Aligner {
    tokenizer: tokenizers::Tokenizer,
    /// Normalised piece → CTC label. The blank is `vocab.len()`.
    vocab: HashMap<String, u32>,
}

impl Aligner {
    /// Load `tokenizer.json` and build the CTC vocabulary from it: `<unk>`,
    /// then each normalised piece once, in tokenizer order, without the
    /// special tokens.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| anyhow::anyhow!("Cannot load {:?}: {}", path, e))?;

        let special: std::collections::HashSet<u32> = tokenizer
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| token.special)
            .map(|(&id, _)| id)
            .collect();

        let mut vocab: HashMap<String, u32> = HashMap::new();
        vocab.insert(CTC_UNKNOWN_PIECE.to_string(), 0);
        for id in 0..tokenizer.get_vocab_size(true) as u32 {
            if special.contains(&id) {
                continue;
            }
            let piece = tokenizer
                .id_to_token(id)
                .with_context(|| format!("Tokenizer has no piece for id {id}"))?;
            let piece = normalize_ctc_piece(&piece);
            if !piece.is_empty() && !vocab.contains_key(&piece) {
                let label = vocab.len() as u32;
                vocab.insert(piece, label);
            }
        }
        Ok(Self { tokenizer, vocab })
    }

    /// Number of classes the word timestamp head must have (pieces + blank).
    pub fn num_classes(&self) -> usize {
        self.vocab.len() + 1
    }

    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("Tokenizing {:?} failed: {}", text, e))?;
        Ok(encoding.get_tokens().to_vec())
    }

    fn pieces_to_string(&self, pieces: &[String]) -> Result<String> {
        use tokenizers::Decoder;
        match self.tokenizer.get_decoder() {
            Some(decoder) => decoder
                .decode(pieces.to_vec())
                .map_err(|e| anyhow::anyhow!("Decoding pieces failed: {}", e)),
            None => Ok(pieces.concat()),
        }
    }

    /// Each word of `text` with its CTC labels (none for punctuation only),
    /// and a message naming any pieces missing from the vocabulary.
    /// With `no_space` (Chinese, Japanese) every tokenizer piece is a word.
    fn map_to_ctc_labels(
        &self,
        text: &str,
        no_space: bool,
    ) -> Result<(Vec<(String, Vec<u32>)>, Option<String>)> {
        let mut groups: Vec<Vec<String>> = Vec::new();
        for piece in self.tokenize(text)? {
            match groups.last_mut() {
                Some(group) if !no_space && !piece.starts_with(SPM_WORD_START) => group.push(piece),
                _ => groups.push(vec![piece]),
            }
        }

        let mut words = Vec::with_capacity(groups.len());
        let mut missing: Vec<String> = Vec::new();
        for pieces in &groups {
            let word = self.pieces_to_string(pieces)?;
            let normalized = normalize_ctc_text(&word, !no_space);
            let mut labels = Vec::new();
            if !normalized.is_empty() {
                for piece in self.tokenize(&normalized)? {
                    // The tokenizer's unknown piece is the CTC vocabulary's too.
                    let piece = if piece == CTC_UNKNOWN_PIECE {
                        piece
                    } else {
                        normalize_ctc_piece(&piece)
                    };
                    match self.vocab.get(&piece) {
                        Some(&label) => labels.push(label),
                        None if !piece.is_empty() => missing.push(piece),
                        None => {}
                    }
                }
            }
            words.push((word, labels));
        }
        let error = (!missing.is_empty())
            .then(|| format!("Pieces outside the CTC vocabulary: {:?}.", missing));
        Ok((words, error))
    }

    /// Time the words of one chunk's transcript, in seconds from the start of
    /// the chunk. Words without a CTC label (punctuation only) are left out.
    /// On failure the word list is empty and the reason is returned.
    pub fn align_chunk(
        &self,
        text: &str,
        no_space: bool,
        logits: &ChunkLogits,
        settings: &AlignSettings,
    ) -> Result<(Vec<Word>, Option<String>)> {
        anyhow::ensure!(
            logits.classes == self.num_classes(),
            "The word timestamp head has {} classes, but the tokenizer gives a CTC vocabulary \
             of {} pieces and the blank.",
            logits.classes,
            self.vocab.len()
        );
        let blank = self.vocab.len() as u32;
        let frames = logits
            .mel_frames
            .div_ceil(settings.subsampling_factor)
            .min(logits.ctc_frames);

        let (words, error) = self.map_to_ctc_labels(text, no_space)?;
        if error.is_some() {
            return Ok((Vec::new(), error));
        }
        let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        if labels.is_empty() {
            return Ok((Vec::new(), None));
        }
        let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
        if frames < labels.len() + repeats {
            return Ok((
                Vec::new(),
                Some(format!(
                    "{} frames are too few for {} CTC labels with {} adjacent repeats.",
                    frames,
                    labels.len(),
                    repeats
                )),
            ));
        }

        // Log-softmax normaliser of every frame.
        let classes = logits.classes;
        let log_norm: Vec<f32> = logits.ctc[..frames * classes]
            .chunks_exact(classes)
            .map(|row| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                max + row.iter().map(|&x| (x - max).exp()).sum::<f32>().ln()
            })
            .collect();
        let log_prob =
            |t: usize, label: u32| logits.ctc[t * classes + label as usize] - log_norm[t];

        let path = forced_align(log_prob, frames, &labels, blank);
        let mut spans = merge_spans(&path, blank).into_iter();

        // Each word's span on the CTC frames: its first label's start to its
        // last label's end.
        let mut word_spans: Vec<(&str, usize, usize)> = Vec::new();
        for (word, word_labels) in &words {
            let label_spans: Vec<(usize, usize)> = spans.by_ref().take(word_labels.len()).collect();
            anyhow::ensure!(
                label_spans.len() == word_labels.len(),
                "Forced alignment returned fewer spans than labels"
            );
            if let (Some(first), Some(last)) = (label_spans.first(), label_spans.last()) {
                word_spans.push((word, first.0, last.1));
            }
        }

        let hop = settings.hop_seconds;
        let factor = settings.subsampling_factor;
        let Some(boundary) = &logits.boundary else {
            // CTC times only; the last frame can reach past the end of the audio.
            let duration = logits.mel_frames as f64 * hop;
            let frame_seconds = factor as f64 * hop;
            return Ok((
                word_spans
                    .iter()
                    .map(|&(word, start, end)| Word {
                        text: word.to_string(),
                        start: round_to_centiseconds(start as f64 * frame_seconds),
                        end: round_to_centiseconds((end as f64 * frame_seconds).min(duration)),
                    })
                    .collect(),
                None,
            ));
        };

        // Log-sigmoid scores of a word starting and ending at each
        // spectrogram frame, plus a position past the last frame (repeating
        // its scores) where the last word can end.
        let n = logits.mel_frames;
        let mut start_scores: Vec<f64> = Vec::with_capacity(n + 1);
        let mut end_scores: Vec<f64> = Vec::with_capacity(n + 1);
        for pair in boundary[..2 * n].chunks_exact(2) {
            start_scores.push(log_sigmoid(pair[0]) as f64);
            end_scores.push(log_sigmoid(pair[1]) as f64);
        }
        start_scores.push(start_scores[n - 1]);
        end_scores.push(end_scores[n - 1]);

        let anchors: Vec<(f64, f64)> = word_spans
            .iter()
            .map(|&(_, start, end)| ((start * factor) as f64, (end * factor) as f64))
            .collect();
        let Some(boundaries) = place_word_boundaries(
            &start_scores,
            &end_scores,
            &anchors,
            settings.window_frames,
            settings.penalty,
            settings.min_duration_frames,
        ) else {
            return Ok((
                Vec::new(),
                Some(format!(
                    "Infeasible word boundary placement: {} words in {} spectrogram frames.",
                    word_spans.len(),
                    n
                )),
            ));
        };

        Ok((
            word_spans
                .iter()
                .zip(boundaries)
                .map(|(&(word, _, _), (start, end))| Word {
                    text: word.to_string(),
                    start: start as f64 * hop,
                    end: end as f64 * hop,
                })
                .collect(),
            None,
        ))
    }
}

/// Shift chunk-relative word times by the chunk's start and round to 10 ms.
pub fn offset_words(words: Vec<Word>, offset_seconds: f64) -> impl Iterator<Item = Word> {
    words.into_iter().map(move |w| Word {
        text: w.text,
        start: round_to_centiseconds(offset_seconds + w.start),
        end: round_to_centiseconds(offset_seconds + w.end),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_folds_case_and_drops_punctuation() {
        assert_eq!(
            normalize_ctc_text("Mr. Quilter's  gospel!", true),
            "mr quilters gospel"
        );
        assert_eq!(normalize_ctc_text("Straße", true), "strasse");
        // A decimal point survives only between digits.
        assert_eq!(normalize_ctc_text("3.5 km.", true), "3.5 km");
        // Without spaces there is no digit context: every point is kept.
        assert_eq!(normalize_ctc_text("你好, 世界.", false), "你好世界.");
        // NFKC: full-width forms become ASCII.
        assert_eq!(normalize_ctc_text("ＡＢＣ１", true), "abc1");
    }

    #[test]
    fn pieces_keep_their_word_start_marker() {
        assert_eq!(normalize_ctc_piece("▁The"), "▁the");
        assert_eq!(normalize_ctc_piece("▁,"), "");
        assert_eq!(normalize_ctc_piece(","), "");
        assert_eq!(normalize_ctc_piece("<0xE3>"), "<0xE3>");
    }

    #[test]
    fn script_detection_counts_letters_only() {
        assert!(is_chinese_or_japanese_script("今天天气很好, OK."));
        assert!(is_chinese_or_japanese_script("こんにちは"));
        assert!(!is_chinese_or_japanese_script("Hello 世界"));
        assert!(!is_chinese_or_japanese_script("안녕하세요"));
    }

    /// Log-probabilities over {0, 1, blank = 2} for a hand-made lattice.
    fn table(rows: &[[f32; 3]]) -> impl Fn(usize, u32) -> f32 + '_ {
        move |t, label| rows[t][label as usize].ln()
    }

    #[test]
    fn forced_alignment_follows_the_most_likely_path() {
        let rows = [
            [0.1, 0.1, 0.8],
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.1, 0.8],
            [0.1, 0.8, 0.1],
        ];
        let path = forced_align(table(&rows), rows.len(), &[0, 1], 2);
        assert_eq!(path, vec![2, 0, 0, 2, 1]);
        assert_eq!(merge_spans(&path, 2), vec![(1, 3), (4, 5)]);
    }

    #[test]
    fn forced_alignment_separates_repeated_labels_with_a_blank() {
        let rows = [[0.9, 0.05, 0.05]; 3];
        let path = forced_align(table(&rows), rows.len(), &[0, 0], 2);
        assert_eq!(path, vec![0, 2, 0]);
        assert_eq!(merge_spans(&path, 2), vec![(0, 1), (2, 3)]);
    }

    #[test]
    fn boundaries_move_to_the_highest_scores_within_the_constraints() {
        let mut start = vec![-5.0; 41];
        let mut end = vec![-5.0; 41];
        start[3] = 0.0; // word 1 starts at 3 (anchor 0)
        end[14] = 0.0; // and ends at 14 (anchor 16)
        start[18] = 0.0; // word 2 starts at 18 (anchor 16)
        end[38] = 0.0; // and ends at 38 (anchor 40)
        let anchors = [(0.0, 16.0), (16.0, 40.0)];
        let placed = place_word_boundaries(&start, &end, &anchors, 48.0, 0.05, 6).unwrap();
        assert_eq!(placed, vec![(3, 14), (18, 38)]);
    }

    #[test]
    fn boundaries_respect_the_minimum_duration() {
        let mut start = vec![-5.0; 21];
        let mut end = vec![-5.0; 21];
        start[10] = 0.0;
        end[12] = 0.0; // only 2 frames after the start: not allowed
        let placed = place_word_boundaries(&start, &end, &[(10.0, 12.0)], 48.0, 0.05, 6).unwrap();
        assert!(placed[0].1 - placed[0].0 >= 6);
        // Too few positions for one word of 6 frames.
        assert!(
            place_word_boundaries(&start[..4], &end[..4], &[(0.0, 2.0)], 48.0, 0.05, 6).is_none()
        );
    }
}
