use thiserror::Error;
use url::Url;

/// End-of-string / start-of-string sentinel byte.
pub const EOF: u8 = 0;

/// Maximum context order supported without heap allocation in the coding hot path.
pub const MAX_SUPPORTED_ORDER: usize = 63;

/// Errors returned by [`normalize_url`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum UrlError {
    #[error("invalid URL: {0}")]
    Parse(#[from] url::ParseError),
    #[error("unsupported URL scheme {0:?} (expected http or https)")]
    UnsupportedScheme(String),
    #[error("URL contains ASCII control characters")]
    ControlChar,
    #[error("URL is missing a host")]
    MissingHost,
}

/// Parse and canonically normalize an `http://` or `https://` URL via the WHATWG URL standard.
///
/// Lowercases scheme and host, strips default ports (`:80` / `:443`), adds a trailing `/` on
/// bare origins, resolves dot segments, and percent-encodes spaces / non-ASCII bytes.
pub fn normalize_url(input: &str) -> Result<Url, UrlError> {
    let trimmed = input.trim();
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(UrlError::ControlChar);
    }
    let url = Url::parse(trimmed)?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(UrlError::UnsupportedScheme(url.scheme().to_owned()));
    }
    if url.host_str().is_none() {
        return Err(UrlError::MissingHost);
    }
    Ok(url)
}

/// A 6-bit model version identifier (`0..=63`).
#[derive(Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ModelVersion(u8);

impl ModelVersion {
    pub const BITS: u32 = 6;
    pub const MAX: u8 = (1 << Self::BITS) - 1;

    pub const fn new(version: u8) -> Option<Self> {
        if version <= Self::MAX {
            Some(Self(version))
        } else {
            None
        }
    }

    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Drop-in query interface for a static PPM context model.
///
/// Implementations match reversed suffixes of `context` (most recent byte first)
/// so a single lookup produces the backoff chain from longest match down to order 0.
pub trait ContextModel {
    type DistRef: Copy + Default;

    fn max_order(&self) -> usize;
    fn model_version(&self) -> ModelVersion;

    /// Populate `chain[0..matched]` with distribution handles for orders `0..matched`.
    /// `chain[0]` must always be `Some(...)` (the smoothed order-0 distribution).
    fn match_contexts(&self, context: &[u8], chain: &mut [Option<Self::DistRef>]) -> usize;

    /// Visit every `(sym, count)` pair in `dist`, ordered by `sym` ascending (`count >= 1`).
    fn for_each_entry(&self, dist: Self::DistRef, f: impl FnMut(u8, u32));
}
