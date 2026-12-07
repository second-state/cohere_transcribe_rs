/// Greedy decoding loop for CohereTranscribe ASR.
use anyhow::Result;
use tch::Tensor;

use crate::align::ChunkLogits;
use crate::decoder::TransformerDecoder;
use crate::decoder_v2::TransformerDecoderV2;
use crate::encoder::ConformerEncoder;
use crate::encoder_v2::ConformerEncoderV2;
use crate::timestamps_v2::TimestampHeads;
use crate::tokenizer::Tokenizer;

/// Run a full transcription: encode → greedy decode → detokenize.
pub fn transcribe(
    mel: &Tensor,
    encoder: &ConformerEncoder,
    decoder: &TransformerDecoder,
    tokenizer: &Tokenizer,
    language: &str,
    punctuation: bool,
    max_new_tokens: usize,
) -> Result<String> {
    // 1. Encode
    tracing::debug!("Running encoder...");
    let encoder_hs = encoder.forward(mel); // (1, T', dec_hidden)
    tracing::debug!("Encoder output shape: {:?}", encoder_hs.size());

    // 2. Pre-compute cross-attention K/V (encoder side) — reused every decoder step
    let cross_kv = decoder.precompute_cross_kv(&encoder_hs);

    // 3. Build prompt token IDs
    let prompt = tokenizer.special.build_prompt(language, punctuation)?;
    let n_prompt = prompt.len();
    tracing::debug!("Prompt IDs: {:?}", prompt);

    // 4. Initialize self-attention KV cache (empty at start)
    let mut self_kv_cache: Vec<(Option<Tensor>, Option<Tensor>)> =
        (0..decoder.layers.len()).map(|_| (None, None)).collect();

    // 5. Prime the decoder by feeding all prompt tokens, updating KV cache
    //    We run each prompt token through the decoder to build the cache.
    let mut last_logits: Vec<f32> = Vec::new();

    for (i, &token_id) in prompt.iter().enumerate() {
        let position = i as i64;
        let (logits, new_kv) = decoder.step(token_id, position, &self_kv_cache, &cross_kv);
        self_kv_cache = new_kv;
        last_logits = logits;
    }

    // 6. Greedy decode until EOS or max_new_tokens
    let eos_id = tokenizer.special.eos;
    let nospeech_id = tokenizer.special.nospeech;
    let mut generated: Vec<i64> = Vec::new();

    let mut next_token = argmax(&last_logits);
    let mut position = n_prompt as i64;

    while generated.len() < max_new_tokens {
        if next_token == eos_id || next_token == nospeech_id {
            break;
        }
        generated.push(next_token);

        let (logits, new_kv) = decoder.step(next_token, position, &self_kv_cache, &cross_kv);
        self_kv_cache = new_kv;
        last_logits = logits;
        position += 1;
        next_token = argmax(&last_logits);
    }

    tracing::debug!("Generated token IDs: {:?}", generated);

    // 7. Decode tokens to text
    let text = tokenizer.decode(&generated);
    Ok(text)
}

/// Encode one utterance for a cohere_asr_v2 model: mel → (1, T', enc_hidden).
/// With `heads`, the word timestamp heads' logits are computed from the same
/// encoder pass.
pub fn encode_v2(
    mel: &Tensor,
    encoder: &ConformerEncoderV2,
    heads: Option<&TimestampHeads>,
) -> (Tensor, Option<ChunkLogits>) {
    tracing::debug!("Running encoder...");
    let started = std::time::Instant::now();
    let tap_layers = heads.map(TimestampHeads::tap_layers).unwrap_or_default();
    let (encoder_hs, taps) = encoder.forward_with_taps(mel, &tap_layers);
    tracing::debug!("Encoder output shape: {:?}", encoder_hs.size());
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
    (encoder_hs, logits)
}

/// Greedy decoding for cohere_asr_v2 models, batched over utterances.
///
/// All utterances are decoded in lock-step from the same prompt, so each
/// step is one pass over the decoder weights however many utterances there
/// are. Returns one transcript per entry of `encoder_hs`.
pub fn decode_v2(
    encoder_hs: &[Tensor],
    decoder: &TransformerDecoderV2,
    tokenizer: &Tokenizer,
    prompt: &[i64],
    eos_id: i64,
    max_new_tokens: usize,
) -> Result<Vec<String>> {
    let started = std::time::Instant::now();
    let batch = encoder_hs.len();
    let mut state = decoder.start(encoder_hs);
    tracing::debug!("Prompt IDs: {:?}", prompt);

    // Prime the decoder with the prompt tokens
    let mut next_tokens = vec![eos_id; batch];
    for (i, &token_id) in prompt.iter().enumerate() {
        next_tokens = decoder.step(&mut state, &vec![token_id; batch], i as i64);
    }

    let mut generated: Vec<Vec<i64>> = vec![Vec::new(); batch];
    // Utterance index of each row still being decoded.
    let mut active: Vec<usize> = (0..batch).collect();
    let mut position = prompt.len() as i64;

    for _ in 0..max_new_tokens {
        // Record this step's tokens; rows that produced EOS are finished.
        let mut keep: Vec<i64> = Vec::with_capacity(active.len());
        for (row, &utt) in active.iter().enumerate() {
            if next_tokens[row] != eos_id {
                generated[utt].push(next_tokens[row]);
                keep.push(row as i64);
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

fn argmax(logits: &[f32]) -> i64 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as i64)
        .unwrap_or(0)
}
