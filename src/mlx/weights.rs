//! MLX weight loader — reads SafeTensors and materialises weights as MLX arrays.
//!
//! The file is memory-mapped and each tensor's raw bytes are handed to MLX in
//! their stored dtype (BF16 for the published checkpoints); the conversion to
//! F32 is an MLX `astype`, so it runs on the GPU rather than in a CPU loop.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use safetensors::SafeTensors;

use super::array::{eval_all, Array};
use super::ffi::mlx_dtype;
use super::ops;

/// Tensors converted per `eval` while loading. Each evaluated batch releases
/// its stored-dtype source copies, which bounds the extra memory held at once.
const EVAL_BATCH: usize = 64;

pub struct MlxWeights {
    tensors: HashMap<String, Array>,
}

impl MlxWeights {
    /// Load `model.safetensors`, converting every tensor to F32 on the
    /// default MLX stream (GPU).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_lazy(path, |_| false)
    }

    /// Like `load`, but tensors whose name satisfies `lazy` are left as
    /// unevaluated F32 views of the stored data. Use this for tensors the
    /// model immediately converts to another dtype, so the F32 version is
    /// never materialised.
    pub fn load_with_lazy(path: impl AsRef<Path>, lazy: impl Fn(&str) -> bool) -> Result<Self> {
        tracing::info!("Loading MLX weights from {:?}", path.as_ref());
        let file = std::fs::File::open(path.as_ref())
            .with_context(|| format!("Cannot read safetensors at {:?}", path.as_ref()))?;
        // Safety: the mapping is read-only and dropped before this function
        // returns; MLX copies every tensor out of it.
        let data = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("Cannot map safetensors at {:?}", path.as_ref()))?;

        let st = SafeTensors::deserialize(&data)?;
        let mut tensors = HashMap::new();
        let mut pending: Vec<String> = Vec::new();

        for (name, view) in st.tensors() {
            let shape: Vec<i32> = view.shape().iter().map(|&d| d as i32).collect();
            let stored = match view.dtype() {
                safetensors::Dtype::BF16 => mlx_dtype::MLX_BFLOAT16,
                safetensors::Dtype::F16 => mlx_dtype::MLX_FLOAT16,
                safetensors::Dtype::F32 => mlx_dtype::MLX_FLOAT32,
                _ => continue, // skip unsupported dtypes (e.g. i64 scalars)
            };
            let array = ops::to_f32(&Array::from_bytes(view.data(), &shape, stored));

            if !lazy(&name) {
                pending.push(name.clone());
            }
            tensors.insert(name, array);

            if pending.len() == EVAL_BATCH {
                eval_named(&tensors, &pending);
                pending.clear();
            }
        }
        eval_named(&tensors, &pending);

        tracing::info!("Loaded {} MLX tensors", tensors.len());
        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str) -> Result<&Array> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing weight: '{}'", name))
    }
}

fn eval_named(tensors: &HashMap<String, Array>, names: &[String]) {
    let arrays: Vec<&Array> = names.iter().map(|n| &tensors[n]).collect();
    eval_all(&arrays);
}
