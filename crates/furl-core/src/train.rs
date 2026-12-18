use std::num::NonZeroU32;

use crate::encode::CodecError;
use crate::model::{EOF, MAX_SUPPORTED_ORDER, ModelVersion};
use crate::storage::{FstModel, StorageError};

/// Default per-context frequency sum cap (`total + distinct <= 33024 < 2^16`).
pub const DEFAULT_MAX_TOTAL: u16 = 32_768;

const SPARSE_CAP: usize = 16;

/// Compact `u8 -> NonZero u32` map for trie nodes (`Empty -> One -> Sparse -> Dense`).
#[derive(Default)]
enum ByteMap {
    #[default]
    Empty,
    One(u8, NonZeroU32),
    Sparse(Vec<(u8, NonZeroU32)>),
    Dense(Box<[Option<NonZeroU32>; 256]>),
}

impl ByteMap {
    #[inline]
    fn get(&self, key: u8) -> Option<NonZeroU32> {
        match self {
            Self::Empty => None,
            Self::One(k, v) => (*k == key).then_some(*v),
            Self::Sparse(entries) => entries.iter().find_map(|&(k, v)| (k == key).then_some(v)),
            Self::Dense(table) => table[key as usize],
        }
    }

    /// If `key` exists, apply `on_existing` to its value; otherwise insert `default`.
    #[inline]
    fn upsert(&mut self, key: u8, default: NonZeroU32, on_existing: impl FnOnce(&mut NonZeroU32)) {
        match self {
            Self::Empty => *self = Self::One(key, default),
            Self::One(k, v) if *k == key => on_existing(v),
            Self::One(k, v) => *self = Self::Sparse(vec![(*k, *v), (key, default)]),
            Self::Sparse(entries) => {
                if let Some((_, v)) = entries.iter_mut().find(|(k, _)| *k == key) {
                    on_existing(v);
                } else if entries.len() < SPARSE_CAP {
                    entries.push((key, default));
                } else {
                    let mut table = Box::new([None; 256]);
                    for &(k, v) in entries.iter() {
                        table[k as usize] = Some(v);
                    }
                    table[key as usize] = Some(default);
                    *self = Self::Dense(table);
                }
            }
            Self::Dense(table) => match &mut table[key as usize] {
                Some(v) => on_existing(v),
                slot @ None => *slot = Some(default),
            },
        }
    }

    #[inline]
    fn inc(&mut self, key: u8) {
        self.upsert(key, NonZeroU32::MIN, |v| *v = v.saturating_add(1));
    }

    #[inline]
    fn insert(&mut self, key: u8, val: NonZeroU32) {
        self.upsert(key, val, |v| *v = val);
    }

    fn to_sorted_vec(&self) -> Vec<(u8, u32)> {
        match self {
            Self::Empty => Vec::new(),
            Self::One(k, v) => vec![(*k, v.get())],
            Self::Sparse(entries) => {
                let mut out: Vec<(u8, u32)> = entries.iter().map(|&(k, v)| (k, v.get())).collect();
                out.sort_unstable_by_key(|&(k, _)| k);
                out
            }
            Self::Dense(table) => table
                .iter()
                .enumerate()
                .filter_map(|(k, &v)| v.map(|v| (k as u8, v.get())))
                .collect(),
        }
    }
}

#[derive(Default)]
struct TrainNode {
    counts: ByteMap,
    children: ByteMap,
    total: u64,
}

impl TrainNode {
    #[inline]
    fn with_sym(sym: u8) -> Self {
        Self {
            counts: ByteMap::One(sym, NonZeroU32::MIN),
            children: ByteMap::Empty,
            total: 1,
        }
    }

    #[inline]
    fn inc(&mut self, sym: u8) {
        self.total += 1;
        self.counts.inc(sym);
    }
}

/// Incrementally builds a reversed-context frequency trie from training URLs
/// and streams pruned, `u16`-quantized models directly into `.furl` FST bytes.
pub struct Trainer {
    max_order: usize,
    nodes: Vec<TrainNode>,
}

impl Trainer {
    pub fn new(max_order: usize) -> Result<Self, CodecError> {
        if max_order > MAX_SUPPORTED_ORDER {
            return Err(CodecError::OrderTooLarge(max_order));
        }
        Ok(Self {
            max_order,
            nodes: vec![TrainNode::default()],
        })
    }

    pub fn max_order(&self) -> usize {
        self.max_order
    }

    pub fn raw_context_count(&self) -> usize {
        self.nodes.len()
    }

    /// Observe a single URL (must not contain NUL bytes).
    pub fn observe_url(&mut self, url: &[u8]) -> Result<(), CodecError> {
        if let Some(pos) = url.iter().position(|&b| b == EOF) {
            return Err(CodecError::ContainsNul(pos));
        }

        for (i, sym) in url.iter().copied().chain(std::iter::once(EOF)).enumerate() {
            let mut node_idx = 0usize;
            self.nodes[0].inc(sym);

            let rev_ctx = url[..i]
                .iter()
                .rev()
                .copied()
                .chain(std::iter::once(EOF))
                .take(self.max_order);

            for prev_byte in rev_ctx {
                if let Some(existing) = self.nodes[node_idx].children.get(prev_byte) {
                    node_idx = existing.get() as usize;
                    self.nodes[node_idx].inc(sym);
                } else {
                    let new_idx =
                        NonZeroU32::new(self.nodes.len() as u32).expect("root occupies index 0");
                    self.nodes[node_idx].children.insert(prev_byte, new_idx);
                    self.nodes.push(TrainNode::with_sym(sym));
                    node_idx = new_idx.get() as usize;
                }
            }
        }

        Ok(())
    }

    /// Prune contexts below `min_count`, quantize to `u16` (`sum <= max_total`),
    /// and serialize directly to `.furl` FST bytes.
    pub fn to_fst_bytes(
        &self,
        min_count: u32,
        max_total: u16,
        model_version: ModelVersion,
    ) -> Result<Vec<u8>, StorageError> {
        FstModel::serialize_from_trainer(self, min_count.max(1) as u64, max_total, model_version)
    }

    /// Convenience helper returning an in-memory [`FstModel`] directly.
    pub fn build_model(
        &self,
        min_count: u32,
        max_total: u16,
        model_version: ModelVersion,
    ) -> Result<FstModel, StorageError> {
        FstModel::from_bytes(self.to_fst_bytes(min_count, max_total, model_version)?)
    }

    /// Visit pruned contexts in strict lexicographical order of reversed context keys.
    pub(crate) fn visit_pruned_dfs(
        &self,
        min_count: u64,
        max_total: u16,
        mut f: impl FnMut(&[u8], &[(u8, u16)]) -> Result<(), StorageError>,
    ) -> Result<(), StorageError> {
        let mut key_buf = Vec::with_capacity(self.max_order);
        self.dfs_node(0, true, min_count, max_total, &mut key_buf, &mut f)
    }

    fn dfs_node(
        &self,
        idx: usize,
        is_root: bool,
        min_count: u64,
        max_total: u16,
        key_buf: &mut Vec<u8>,
        f: &mut impl FnMut(&[u8], &[(u8, u16)]) -> Result<(), StorageError>,
    ) -> Result<(), StorageError> {
        let node = &self.nodes[idx];
        let raw_counts = if is_root {
            let mut dense = [1u32; 256];
            for (b, c) in node.counts.to_sorted_vec() {
                dense[b as usize] = dense[b as usize].saturating_add(c);
            }
            (0..=255).map(|b| (b, dense[b as usize])).collect()
        } else {
            node.counts.to_sorted_vec()
        };

        let quantized = quantize_u16(&raw_counts, max_total);
        f(key_buf, &quantized)?;

        for (byte, child_idx) in node.children.to_sorted_vec() {
            if self.nodes[child_idx as usize].total >= min_count {
                key_buf.push(byte);
                self.dfs_node(child_idx as usize, false, min_count, max_total, key_buf, f)?;
                key_buf.pop();
            }
        }
        Ok(())
    }
}

/// Rescale sorted `(sym, count)` pairs to `u16` with `sum <= max_total` and every count `>= 1`.
pub fn quantize_u16(entries: &[(u8, u32)], max_total: u16) -> Vec<(u8, u16)> {
    debug_assert!(!entries.is_empty());
    let target = (max_total as u64).max(entries.len() as u64);
    let sum: u64 = entries.iter().map(|&(_, c)| c as u64).sum();
    if sum <= target {
        return entries.iter().map(|&(s, c)| (s, c as u16)).collect();
    }

    let mut scaled: Vec<(u8, u16)> = entries
        .iter()
        .map(|&(s, c)| (s, ((c as u64 * target + sum / 2) / sum).max(1) as u16))
        .collect();

    let mut new_sum: u64 = scaled.iter().map(|&(_, c)| c as u64).sum();
    if new_sum > target {
        let mut order: Vec<usize> = (0..scaled.len()).collect();
        order.sort_by(|&a, &b| scaled[b].1.cmp(&scaled[a].1).then_with(|| a.cmp(&b)));
        while new_sum > target {
            let mut changed = false;
            for &idx in &order {
                if new_sum == target {
                    break;
                }
                if scaled[idx].1 > 1 {
                    scaled[idx].1 -= 1;
                    new_sum -= 1;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    scaled
}
