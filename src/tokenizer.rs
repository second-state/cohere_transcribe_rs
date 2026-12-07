use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Special token IDs (static constants derived from the model's tokenizer config).
pub struct SpecialTokens {
    pub unk: i64,
    pub nospeech: i64,
    pub pad: i64,
    pub eos: i64,
    pub startoftranscript: i64,
    pub pnc: i64,
    pub nopnc: i64,
    pub startofcontext: i64,
    pub noitn: i64,
    pub notimestamp: i64,
    pub nodiarize: i64,
    pub emo_undefined: i64,
    pub lang_ids: HashMap<String, i64>,
    pub special_ids: HashSet<i64>,
}

impl SpecialTokens {
    pub fn from_tokenizer_config(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer_config.json");
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read tokenizer_config.json at {:?}", path))?;

        #[derive(Deserialize)]
        struct TokenEntry {
            content: String,
            special: Option<bool>,
        }
        #[derive(Deserialize)]
        struct TokenizerConfig {
            added_tokens_decoder: HashMap<String, TokenEntry>,
        }

        let cfg: TokenizerConfig =
            serde_json::from_str(&content).context("Failed to parse tokenizer_config.json")?;

        let mut token_to_id: HashMap<String, i64> = HashMap::new();
        let mut special_ids = HashSet::new();

        for (id_str, entry) in &cfg.added_tokens_decoder {
            let id: i64 = id_str.parse().context("Invalid token ID")?;
            token_to_id.insert(entry.content.clone(), id);
            if entry.special.unwrap_or(false) {
                special_ids.insert(id);
            }
        }

        Self::from_added_tokens(token_to_id, special_ids)
    }

    /// Read the special tokens from the `added_tokens` list of a HuggingFace
    /// `tokenizer.json` (used by cohere_asr_v2 models, whose
    /// `tokenizer_config.json` has no `added_tokens_decoder`).
    pub fn from_tokenizer_json(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read tokenizer.json at {:?}", path))?;

        #[derive(Deserialize)]
        struct AddedToken {
            id: i64,
            content: String,
            special: Option<bool>,
        }
        #[derive(Deserialize)]
        struct TokenizerJson {
            added_tokens: Vec<AddedToken>,
        }

        let tj: TokenizerJson =
            serde_json::from_str(&content).context("Failed to parse tokenizer.json")?;

        let mut token_to_id: HashMap<String, i64> = HashMap::new();
        let mut special_ids = HashSet::new();
        for t in tj.added_tokens {
            if t.special.unwrap_or(false) {
                special_ids.insert(t.id);
            }
            token_to_id.insert(t.content, t.id);
        }

        Self::from_added_tokens(token_to_id, special_ids)
    }

    fn from_added_tokens(
        token_to_id: HashMap<String, i64>,
        mut special_ids: HashSet<i64>,
    ) -> Result<Self> {
        let get = |name: &str| -> Result<i64> {
            token_to_id
                .get(name)
                .copied()
                .with_context(|| format!("Special token '{}' not found", name))
        };

        let lang_codes = [
            "en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko",
        ];
        let mut lang_ids = HashMap::new();
        for code in &lang_codes {
            let token = format!("<|{}|>", code);
            if let Ok(id) = get(&token) {
                lang_ids.insert(code.to_string(), id);
                special_ids.insert(id);
            }
        }

        Ok(Self {
            unk: get("<unk>").unwrap_or(0),
            nospeech: get("<|nospeech|>").unwrap_or(1),
            pad: token_to_id.get("<pad>").copied().unwrap_or(2),
            eos: get("<|endoftext|>").unwrap_or(3),
            startoftranscript: get("<|startoftranscript|>").unwrap_or(4),
            pnc: get("<|pnc|>").unwrap_or(5),
            nopnc: get("<|nopnc|>").unwrap_or(6),
            startofcontext: get("<|startofcontext|>").unwrap_or(7),
            noitn: get("<|noitn|>").unwrap_or(9),
            notimestamp: get("<|notimestamp|>").unwrap_or(11),
            nodiarize: get("<|nodiarize|>").unwrap_or(13),
            emo_undefined: get("<|emo:undefined|>").unwrap_or(16),
            lang_ids,
            special_ids,
        })
    }

    /// Build the decoder prompt token IDs for the given language and punctuation setting.
    ///
    /// Prompt format:
    ///   <|startofcontext|> <|startoftranscript|> <|emo:undefined|>
    ///   <|{lang}|> <|{lang}|> <|pnc|or|nopnc|> <|noitn|> <|notimestamp|> <|nodiarize|>
    pub fn build_prompt(&self, language: &str, punctuation: bool) -> Result<Vec<i64>> {
        let lang_id = self
            .lang_ids
            .get(language)
            .copied()
            .with_context(|| format!("Unsupported language: '{}'", language))?;
        let pnc_id = if punctuation { self.pnc } else { self.nopnc };
        Ok(vec![
            self.startofcontext,
            self.startoftranscript,
            self.emo_undefined,
            lang_id,
            lang_id,
            pnc_id,
            self.noitn,
            self.notimestamp,
            self.nodiarize,
        ])
    }
}

/// Vocabulary loaded from `vocab.json` produced by `tools/extract_vocab.py`.
/// Maps token ID → piece string.
pub struct Vocab {
    pub id_to_piece: HashMap<i64, String>,
}

impl Vocab {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("vocab.json");
        if !path.exists() && model_dir.as_ref().join("tokenizer.json").exists() {
            return Self::load_tokenizer_json(model_dir);
        }
        let content = std::fs::read_to_string(&path).with_context(|| {
            format!(
                "Cannot read vocab.json at {:?}. \
                 Please run `python tools/extract_vocab.py --model_dir <path>` first.",
                path
            )
        })?;
        let raw: HashMap<String, String> =
            serde_json::from_str(&content).context("Failed to parse vocab.json")?;
        let id_to_piece = raw
            .into_iter()
            .map(|(k, v)| -> Result<(i64, String)> { Ok((k.parse()?, v)) })
            .collect::<Result<HashMap<_, _>>>()?;
        Ok(Self { id_to_piece })
    }

    /// Read the piece table straight from a HuggingFace `tokenizer.json`
    /// (`model.vocab` maps piece → id), so no Python step is needed.
    fn load_tokenizer_json(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read tokenizer.json at {:?}", path))?;

        #[derive(Deserialize)]
        struct Model {
            vocab: HashMap<String, i64>,
        }
        #[derive(Deserialize)]
        struct TokenizerJson {
            model: Model,
        }

        let tj: TokenizerJson =
            serde_json::from_str(&content).context("Failed to parse tokenizer.json")?;
        let id_to_piece = tj.model.vocab.into_iter().map(|(p, id)| (id, p)).collect();
        Ok(Self { id_to_piece })
    }
}

pub struct Tokenizer {
    vocab: Vocab,
    pub special: SpecialTokens,
}

impl Tokenizer {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let vocab = Vocab::load(model_dir.as_ref())?;
        let special = if model_dir.as_ref().join("vocab.json").exists() {
            SpecialTokens::from_tokenizer_config(model_dir.as_ref())?
        } else {
            SpecialTokens::from_tokenizer_json(model_dir.as_ref())?
        };
        Ok(Self { vocab, special })
    }

    /// Look up the ID of an exact vocabulary piece (e.g. `▁` or `<|en|>`).
    pub fn piece_to_id(&self, piece: &str) -> Option<i64> {
        self.vocab
            .id_to_piece
            .iter()
            .find(|(_, p)| p.as_str() == piece)
            .map(|(&id, _)| id)
    }

    /// Build the decoder prompt for a cohere_asr_v2 model from the
    /// `prompt_template` in processor_config.json, e.g.
    ///   ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|{transcript_mode}|> <|{language}|>
    pub fn build_prompt_v2(
        &self,
        template: &[String],
        language: &str,
        transcript_mode: &str,
    ) -> Result<Vec<i64>> {
        template
            .iter()
            .map(|t| {
                let piece = t
                    .replace("{language}", language)
                    .replace("{transcript_mode}", transcript_mode);
                self.piece_to_id(&piece)
                    .with_context(|| format!("Prompt token '{}' not found in vocabulary", piece))
            })
            .collect()
    }

    /// Decode a list of token IDs to a string, skipping all special tokens.
    /// Handles SentencePiece ▁ (U+2581) word-boundary markers and <0xXX> byte tokens.
    pub fn decode(&self, ids: &[i64]) -> String {
        let skip = &self.special.special_ids;

        // Byte-fallback tokens carry one UTF-8 byte each, so the text is
        // assembled as bytes and decoded once at the end.
        let mut result: Vec<u8> = Vec::new();
        for &id in ids {
            if skip.contains(&id) {
                continue;
            }
            let piece = match self.vocab.id_to_piece.get(&id) {
                Some(p) => p.as_str(),
                None => continue,
            };

            if piece.starts_with("<0x") && piece.ends_with('>') {
                // Raw byte token (e.g. <0xE3>)
                if let Ok(byte) = u8::from_str_radix(&piece[3..piece.len() - 1], 16) {
                    result.push(byte);
                }
            } else if piece == "<unk>" || piece == "<s>" || piece == "</s>" {
                // Skip sentence-piece meta tokens
            } else {
                // ▁ marks a word boundary — replace with space
                result.extend_from_slice(piece.replace('\u{2581}', " ").as_bytes());
            }
        }
        String::from_utf8_lossy(&result).trim_start().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer(pieces: &[&str]) -> Tokenizer {
        let id_to_piece = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (i as i64, p.to_string()))
            .collect();
        let special = SpecialTokens::from_added_tokens(HashMap::new(), HashSet::from([0])).unwrap();
        Tokenizer {
            vocab: Vocab { id_to_piece },
            special,
        }
    }

    #[test]
    fn decode_joins_word_pieces_and_skips_specials() {
        let t = tokenizer(&["<|endoftext|>", "▁", "▁The", "▁quick", "er", "."]);
        assert_eq!(t.decode(&[1, 2, 3, 4, 5, 0]), "The quicker.");
    }

    #[test]
    fn decode_assembles_multibyte_characters_from_byte_tokens() {
        // "é" is 0xC3 0xA9 in UTF-8
        let t = tokenizer(&["<|endoftext|>", "▁caf", "<0xC3>", "<0xA9>"]);
        assert_eq!(t.decode(&[1, 2, 3]), "café");
    }

    #[test]
    fn build_prompt_v2_fills_template_slots() {
        let t = tokenizer(&["<|endoftext|>", "▁", "<|pnc|>", "<|verbatim|>", "<|en|>"]);
        let template: Vec<String> = ["▁", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            t.build_prompt_v2(&template, "en", "verbatim").unwrap(),
            vec![1, 2, 3, 4]
        );
        assert!(t.build_prompt_v2(&template, "xx", "verbatim").is_err());
    }
}
