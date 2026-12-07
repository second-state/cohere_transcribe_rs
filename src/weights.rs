use anyhow::{Context, Result};
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use tch::Tensor;

/// Convert a BFloat16 u16 bit pattern to f32.
fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

pub struct Weights {
    tensors: HashMap<String, Tensor>,
}

// Safety: after `load` the tensors are never mutated — the model builders
// only read them (shallow clones, `cat`, `contiguous`, …), and libtorch allows
// concurrent reads of a tensor. This lets layers be built on several threads.
unsafe impl Sync for Weights {}

/// Run `build(i)` for `i in 0..n` on scoped threads and collect the results
/// in order. Used to construct model layers in parallel: building a layer
/// copies weight matrices (stacking, transposing), which dominates what is
/// left of model load time.
pub fn build_parallel<T: Send>(
    n: usize,
    build: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let workers = std::thread::available_parallelism()
        .map(|w| w.get())
        .unwrap_or(1)
        .min(n.max(1));
    let build = &build;
    let mut slots: Vec<Option<Result<T>>> = (0..n).map(|_| None).collect();
    std::thread::scope(|scope| {
        let per_worker = n.div_ceil(workers).max(1);
        for (w, chunk) in slots.chunks_mut(per_worker).enumerate() {
            scope.spawn(move || {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(build(w * per_worker + j));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.expect("layer was not built"))
        .collect()
}

/// Decode one safetensors tensor to an F32 (or I64) `Tensor`.
/// Returns `None` for dtypes the models do not use.
fn decode_tensor(view: &safetensors::tensor::TensorView) -> Option<Tensor> {
    let shape: Vec<i64> = view.shape().iter().map(|&d| d as i64).collect();
    let raw = view.data();

    let tensor = match view.dtype() {
        safetensors::Dtype::BF16 => {
            let f32_vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect();
            Tensor::from_slice(&f32_vals).reshape(&shape)
        }
        safetensors::Dtype::F32 => {
            let f32_vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Tensor::from_slice(&f32_vals).reshape(&shape)
        }
        safetensors::Dtype::F16 => {
            let f32_vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect();
            Tensor::from_slice(&f32_vals).reshape(&shape)
        }
        safetensors::Dtype::I64 => {
            let i64_vals: Vec<i64> = raw
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                .collect();
            Tensor::from_slice(&i64_vals).reshape(&shape)
        }
        // Skip unsupported types
        _ => return None,
    };
    Some(tensor)
}

impl Weights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        tracing::info!("Loading weights from {:?}", path.as_ref());
        let file = std::fs::File::open(path.as_ref())
            .with_context(|| format!("Cannot read safetensors at {:?}", path.as_ref()))?;
        // Safety: the mapping is read-only and dropped before this function
        // returns; every tensor is copied out of it.
        let data = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("Cannot map safetensors at {:?}", path.as_ref()))?;

        let st = SafeTensors::deserialize(&data)?;

        // Converting BF16 → F32 is the bulk of model load time, so spread the
        // tensors over worker threads, balanced by size (largest first).
        let mut views = st.tensors();
        views.sort_by_key(|(_, view)| std::cmp::Reverse(view.data().len()));
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(views.len().max(1));
        let mut buckets: Vec<(usize, Vec<&(String, safetensors::tensor::TensorView)>)> =
            (0..n_workers).map(|_| (0, Vec::new())).collect();
        for entry in &views {
            let lightest = buckets.iter_mut().min_by_key(|(bytes, _)| *bytes).unwrap();
            lightest.0 += entry.1.data().len();
            lightest.1.push(entry);
        }

        let tensors: HashMap<String, Tensor> = std::thread::scope(|scope| {
            let handles: Vec<_> = buckets
                .into_iter()
                .map(|(_, bucket)| {
                    scope.spawn(move || {
                        bucket
                            .into_iter()
                            .filter_map(|(name, view)| Some((name.clone(), decode_tensor(view)?)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("weight loading thread panicked"))
                .collect()
        });

        tracing::info!("Loaded {} tensors", tensors.len());
        Ok(Weights { tensors })
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing weight: '{}'", name))
    }

    pub fn get_opt(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }
}

fn half_to_f32(half: u16) -> f32 {
    let sign = ((half >> 15) as u32) << 31;
    let exp = ((half >> 10) & 0x1F) as u32;
    let mant = (half & 0x3FF) as u32;
    if exp == 0 && mant == 0 {
        return f32::from_bits(sign);
    }
    if exp == 31 {
        return if mant == 0 {
            f32::from_bits(sign | 0x7F800000)
        } else {
            f32::NAN
        };
    }
    let exp_f32 = exp + (127 - 15);
    f32::from_bits(sign | (exp_f32 << 23) | (mant << 13))
}
