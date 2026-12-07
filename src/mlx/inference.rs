//! MLX greedy decoding loop — mirrors src/inference.rs using Array.

use anyhow::Result;

use super::array::Array;
use super::decoder::TransformerDecoder;
use super::decoder_v2::TransformerDecoderV2;
use super::encoder::ConformerEncoder;
use super::encoder_v2::ConformerEncoderV2;
use super::timestamps_v2::TimestampHeads;
use crate::align::ChunkLogits;
use crate::tokenizer::Tokenizer;

/// Run a full transcription: encode → greedy decode → detokenize.
pub fn transcribe(
    mel: &Array,
    encoder: &ConformerEncoder,
    decoder: &TransformerDecoder,
    tokenizer: &Tokenizer,
    language: &str,
    punctuation: bool,
    max_new_tokens: usize,
) -> Result<String> {
    // 1. Encode
    tracing::debug!("Running MLX encoder...");
    let encoder_hs = encoder.forward(mel); // (1, T', dec_hidden)
    tracing::debug!("Encoder output shape: {:?}", encoder_hs.shape());

    // Force evaluation before cross-attention pre-computation
    encoder_hs.eval();

    // 2. Pre-compute cross-attention K/V — reused every decoder step
    let cross_kv = decoder.precompute_cross_kv(&encoder_hs);

    // 3. Build prompt token IDs
    let prompt = tokenizer.special.build_prompt(language, punctuation)?;
    let n_prompt = prompt.len();
    tracing::debug!("Prompt IDs: {:?}", prompt);

    // 4. Initialize self-attention KV cache (empty)
    let mut self_kv_cache: Vec<(Option<Array>, Option<Array>)> =
        (0..decoder.layers.len()).map(|_| (None, None)).collect();

    // 5. Prime decoder with prompt tokens
    let mut next_token = 0i32;
    for (i, &token_id) in prompt.iter().enumerate() {
        let (token, new_kv) = decoder.step(token_id as i32, i as i32, &self_kv_cache, &cross_kv);
        self_kv_cache = new_kv;
        next_token = token;
    }

    // 6. Greedy decode until EOS or max_new_tokens
    //    Argmax is computed on GPU inside decoder.step() — only a single i32
    //    is transferred per step instead of the full 16,384-element logits vector.
    let eos_id = tokenizer.special.eos as i32;
    let nospeech_id = tokenizer.special.nospeech as i32;
    let mut generated: Vec<i64> = Vec::new();
    let mut position = n_prompt as i32;

    while generated.len() < max_new_tokens {
        if next_token == eos_id || next_token == nospeech_id {
            break;
        }
        generated.push(next_token as i64);

        let (token, new_kv) = decoder.step(next_token, position, &self_kv_cache, &cross_kv);
        self_kv_cache = new_kv;
        next_token = token;
        position += 1;
    }

    tracing::debug!("Generated token IDs: {:?}", generated);

    // 7. Decode tokens to text
    Ok(tokenizer.decode(&generated))
}

/// Buffer-cache size above which the cache is released after an encode.
const CACHE_LIMIT_BYTES: usize = 1 << 30;

/// Encode one utterance for a cohere_asr_v2 model: mel → (1, T', enc_hidden).
/// The result is evaluated before returning. With `heads`, the word
/// timestamp heads' logits are computed from the same encoder pass.
pub fn encode_v2(
    mel: &Array,
    encoder: &ConformerEncoderV2,
    heads: Option<&TimestampHeads>,
) -> (Array, Option<ChunkLogits>) {
    tracing::debug!("Running MLX encoder...");
    let started = std::time::Instant::now();
    let tap_layers = heads.map(TimestampHeads::tap_layers).unwrap_or_default();
    let (encoder_hs, taps) = encoder.forward_with_taps(mel, &tap_layers);
    encoder_hs.eval();
    tracing::debug!("Encoder output shape: {:?}", encoder_hs.shape());
    tracing::debug!(
        "timing: encode {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    let started = std::time::Instant::now();
    let logits = heads.map(|h| h.logits(&taps, mel));
    if logits.is_some() {
        tracing::debug!(
            "timing: timestamp heads {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
    }
    drop(taps);
    super::stream::trim_cache(CACHE_LIMIT_BYTES);
    (encoder_hs, logits)
}

/// Greedy decoding for cohere_asr_v2 models, batched over utterances.
///
/// All utterances are decoded in lock-step from the same prompt, so each
/// step is one pass over the decoder weights however many utterances there
/// are. Returns one transcript per entry of `encoder_hs`.
pub fn decode_v2(
    encoder_hs: &[Array],
    decoder: &TransformerDecoderV2,
    tokenizer: &Tokenizer,
    prompt: &[i64],
    eos_id: i64,
    max_new_tokens: usize,
) -> Result<Vec<String>> {
    let started = std::time::Instant::now();
    let batch = encoder_hs.len();
    let eos_id = eos_id as i32;
    let mut state = decoder.start(encoder_hs);
    tracing::debug!("Prompt IDs: {:?}", prompt);

    // Prime decoder with prompt tokens
    let mut next_tokens = vec![eos_id; batch];
    for (i, &token_id) in prompt.iter().enumerate() {
        next_tokens = decoder.step(&mut state, &vec![token_id as i32; batch], i as i32);
    }

    let mut generated: Vec<Vec<i64>> = vec![Vec::new(); batch];
    // Utterance index of each row still being decoded.
    let mut active: Vec<usize> = (0..batch).collect();
    let mut position = prompt.len() as i32;

    for _ in 0..max_new_tokens {
        // Record this step's tokens; rows that produced EOS are finished.
        let mut keep: Vec<i32> = Vec::with_capacity(active.len());
        for (row, &utt) in active.iter().enumerate() {
            if next_tokens[row] != eos_id {
                generated[utt].push(next_tokens[row] as i64);
                keep.push(row as i32);
            }
        }
        if keep.is_empty() {
            break;
        }
        if keep.len() < active.len() {
            // Drop finished rows so the remaining steps do not pay for them.
            state.retain(&keep);
            active = keep.iter().map(|&r| active[r as usize]).collect();
            next_tokens = keep.iter().map(|&r| next_tokens[r as usize]).collect();
        }

        next_tokens = decoder.step(&mut state, &next_tokens, position);
        position += 1;
    }

    tracing::debug!(
        "timing: decode {:.1} ms, {} tokens",
        started.elapsed().as_secs_f64() * 1e3,
        generated.iter().map(Vec::len).sum::<usize>()
    );
    tracing::debug!("Generated token IDs: {:?}", generated);

    Ok(generated.iter().map(|g| tokenizer.decode(g)).collect())
}
