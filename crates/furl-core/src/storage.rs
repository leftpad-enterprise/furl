use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use fst::raw::{Fst, Output};
use memmap2::Mmap;
use thiserror::Error;

use crate::model::{ContextModel, MAX_SUPPORTED_ORDER, ModelVersion};
use crate::train::Trainer;

pub const MAGIC: [u8; 4] = *b"FURL";
pub const FORMAT_VERSION: u8 = 1;
const HEADER_LEN: usize = 24;
const BYTES_PER_ENTRY: usize = 3; // (sym: u8, count: u16 LE)

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("FST error: {0}")]
    Fst(#[from] fst::Error),
    #[error("invalid or corrupt model file: {0}")]
    Invalid(&'static str),
}

/// Fixed 24-byte header for `.furl` FST model files (`u16` counts).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModelHeader {
    pub format_version: u8,
    pub model_version: ModelVersion,
    pub max_order: u8,
    pub num_contexts: u32,
    pub num_entries: u32,
    pub fst_len: u64,
}

impl ModelHeader {
    fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&MAGIC);
        out.push(self.format_version);
        out.push(self.model_version.as_u8());
        out.push(self.max_order);
        out.push(0); // reserved
        out.extend_from_slice(&self.num_contexts.to_le_bytes());
        out.extend_from_slice(&self.num_entries.to_le_bytes());
        out.extend_from_slice(&self.fst_len.to_le_bytes());
    }

    fn parse(bytes: &[u8]) -> Result<Self, StorageError> {
        if bytes.len() < HEADER_LEN {
            return Err(StorageError::Invalid("truncated header"));
        }
        if bytes[0..4] != MAGIC {
            return Err(StorageError::Invalid("bad magic bytes"));
        }
        let format_version = bytes[4];
        if format_version != FORMAT_VERSION {
            return Err(StorageError::Invalid("unsupported format version"));
        }
        let model_version =
            ModelVersion::new(bytes[5]).ok_or(StorageError::Invalid("model version > 63"))?;
        let max_order = bytes[6];
        if max_order as usize > MAX_SUPPORTED_ORDER {
            return Err(StorageError::Invalid("max_order exceeds limit"));
        }
        Ok(Self {
            format_version,
            model_version,
            max_order,
            num_contexts: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            num_entries: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            fst_len: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        })
    }
}

/// Contiguous slice of `(sym: u8, count: u16)` entries inside the distribution blob.
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
pub struct DistSpan {
    pub offset: u32,
    pub len: u16,
}

#[derive(Clone)]
enum Backing {
    Owned(Arc<[u8]>),
    Mmap(Arc<Mmap>),
}

impl AsRef<[u8]> for Backing {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Owned(b) => b,
            Self::Mmap(m) => m,
        }
    }
}

#[derive(Clone)]
struct FstSlice {
    buf: Backing,
    start: usize,
    end: usize,
}

impl AsRef<[u8]> for FstSlice {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.buf.as_ref()[self.start..self.end]
    }
}

/// Zero-copy, `mmap`-friendly FST + flat `u16` distribution blob model.
///
/// Layout: `ModelHeader (24 B) | fst_bytes (fst_len B) | dist_blob (num_entries * 3 B)`
pub struct FstModel {
    buf: Backing,
    fst: Fst<FstSlice>,
    header: ModelHeader,
    dist_blob_pos: usize,
}

impl FstModel {
    pub(crate) fn serialize_from_trainer(
        trainer: &Trainer,
        min_count: u64,
        max_total: u16,
        model_version: ModelVersion,
    ) -> Result<Vec<u8>, StorageError> {
        let mut fst_builder = fst::MapBuilder::memory();
        let mut dist_blob = Vec::new();
        let mut num_contexts: u32 = 0;
        let mut num_entries: u32 = 0;

        trainer.visit_pruned_dfs(min_count, max_total, |rev_key, entries| {
            let len = u16::try_from(entries.len())
                .map_err(|_| StorageError::Invalid("distribution len overflow"))?;
            let packed = ((num_entries as u64) << 16) | (len as u64);
            fst_builder.insert(rev_key, packed)?;

            for &(sym, count) in entries {
                dist_blob.push(sym);
                dist_blob.extend_from_slice(&count.to_le_bytes());
            }

            num_contexts = num_contexts
                .checked_add(1)
                .ok_or(StorageError::Invalid("context count overflow"))?;
            num_entries = num_entries
                .checked_add(len as u32)
                .ok_or(StorageError::Invalid("entry count overflow"))?;
            Ok(())
        })?;

        let fst_bytes = fst_builder.into_inner()?;
        let header = ModelHeader {
            format_version: FORMAT_VERSION,
            model_version,
            max_order: trainer.max_order() as u8,
            num_contexts,
            num_entries,
            fst_len: fst_bytes.len() as u64,
        };

        let mut out = Vec::with_capacity(HEADER_LEN + fst_bytes.len() + dist_blob.len());
        header.write_to(&mut out);
        out.extend_from_slice(&fst_bytes);
        out.extend_from_slice(&dist_blob);
        Ok(out)
    }

    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>) -> Result<Self, StorageError> {
        Self::from_backing(Backing::Owned(bytes.into()))
    }

    pub fn open_mmap(path: &Path) -> Result<Self, StorageError> {
        let file = File::open(path)?;
        // SAFETY: Model files are immutable artifacts; callers ensure the file is not truncated while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(Backing::Mmap(Arc::new(mmap)))
    }

    fn from_backing(buf: Backing) -> Result<Self, StorageError> {
        let bytes = buf.as_ref();
        let header = ModelHeader::parse(bytes)?;
        let fst_len = header.fst_len as usize;
        let dist_blob_pos = HEADER_LEN
            .checked_add(fst_len)
            .ok_or(StorageError::Invalid("fst_len overflow"))?;
        let expected_len = (header.num_entries as usize)
            .checked_mul(BYTES_PER_ENTRY)
            .and_then(|n| dist_blob_pos.checked_add(n))
            .ok_or(StorageError::Invalid("file size overflow"))?;

        if bytes.len() < expected_len {
            return Err(StorageError::Invalid("truncated model payload"));
        }

        let fst = Fst::new(FstSlice {
            buf: buf.clone(),
            start: HEADER_LEN,
            end: dist_blob_pos,
        })?;

        Ok(Self {
            buf,
            fst,
            header,
            dist_blob_pos,
        })
    }

    pub fn header(&self) -> ModelHeader {
        self.header
    }
}

impl ContextModel for FstModel {
    type DistRef = DistSpan;

    fn max_order(&self) -> usize {
        self.header.max_order as usize
    }

    fn model_version(&self) -> ModelVersion {
        self.header.model_version
    }

    fn match_contexts(&self, context: &[u8], chain: &mut [Option<Self::DistRef>]) -> usize {
        if chain.is_empty() {
            return 0;
        }

        let unpack = |val: u64| DistSpan {
            offset: (val >> 16) as u32,
            len: (val & 0xFFFF) as u16,
        };

        let mut node = self.fst.root();
        let mut output = Output::zero();
        let mut matched = 0usize;

        if node.is_final() {
            chain[0] = Some(unpack(output.cat(node.final_output()).value()));
            matched = 1;
        }

        let limit = (self.header.max_order as usize)
            .min(context.len())
            .min(chain.len().saturating_sub(1));

        for (step, &key) in context.iter().rev().take(limit).enumerate() {
            let Some(ti) = node.find_input(key) else {
                break;
            };
            let trans = node.transition(ti);
            output = output.cat(trans.out);
            node = self.fst.node(trans.addr);
            if node.is_final() {
                chain[step + 1] = Some(unpack(output.cat(node.final_output()).value()));
                matched = step + 2;
            }
        }

        matched
    }

    fn for_each_entry(&self, dist: Self::DistRef, mut f: impl FnMut(u8, u32)) {
        let start = self.dist_blob_pos + dist.offset as usize * BYTES_PER_ENTRY;
        let end = start + dist.len as usize * BYTES_PER_ENTRY;
        for chunk in self.buf.as_ref()[start..end].as_chunks::<3>().0 {
            f(chunk[0], u16::from_le_bytes([chunk[1], chunk[2]]) as u32);
        }
    }
}
