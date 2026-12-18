use thiserror::Error;

use crate::model::{ContextModel, EOF, MAX_SUPPORTED_ORDER};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CodecError {
    #[error("input URL contains a NUL byte at index {0}")]
    ContainsNul(usize),
    #[error("model order {0} exceeds maximum supported order {MAX_SUPPORTED_ORDER}")]
    OrderTooLarge(usize),
    #[error("model did not provide a complete order-0 distribution for symbol 0x{0:02x}")]
    IncompleteOrder0(u8),
    #[error("unexpected end of event stream while decoding")]
    UnexpectedEof,
    #[error("decoded target {target} out of range for total {total}")]
    TargetOutOfRange { target: u32, total: u32 },
}

/// A single arithmetic coding event `(cum, freq, total)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub cum: u32,
    pub freq: u32,
    pub total: u32,
}

impl Event {
    pub fn entropy(&self) -> f64 {
        -((self.freq as f64) / (self.total as f64)).log2()
    }
}

/// Drop-in sink for coded symbol/escape events (e.g. entropy estimator or arithmetic encoder).
pub trait EventSink {
    fn emit(&mut self, event: Event);
}

impl EventSink for Vec<Event> {
    fn emit(&mut self, event: Event) {
        self.push(event);
    }
}

/// Accumulates theoretical bit counts without allocating.
#[derive(Debug, Default, Clone)]
pub struct EntropyStats {
    pub bits: f64,
    pub events: u64,
    pub symbols: u64,
    pub escapes: u64,
    pub raw_bytes: u64,
}

impl EntropyStats {
    pub fn bits_per_byte(&self) -> f64 {
        if self.raw_bytes == 0 {
            0.0
        } else {
            self.bits / self.raw_bytes as f64
        }
    }

    pub fn ratio_pct(&self) -> f64 {
        if self.raw_bytes == 0 {
            0.0
        } else {
            self.bits / (self.raw_bytes as f64 * 8.0) * 100.0
        }
    }
}

impl EventSink for EntropyStats {
    fn emit(&mut self, event: Event) {
        self.bits += event.entropy();
        self.events += 1;
    }
}

/// Drop-in source of cumulative targets for decoding (e.g. arithmetic decoder or event replay).
pub trait EventSource {
    /// Return the next cumulative frequency target in `0..denom`.
    fn peek_target(&mut self, denom: u32) -> Result<u32, CodecError>;

    /// Advance the decoder state after resolving an event `(cum, freq, total)`.
    fn consume(&mut self, event: Event) -> Result<(), CodecError>;
}

/// Replay-based [`EventSource`] over a recorded slice of [`Event`]s.
pub struct SliceEventSource<'a> {
    events: &'a [Event],
    pos: usize,
}

impl<'a> SliceEventSource<'a> {
    pub fn new(events: &'a [Event]) -> Self {
        Self { events, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.events.len().saturating_sub(self.pos)
    }
}

impl EventSource for SliceEventSource<'_> {
    fn peek_target(&mut self, denom: u32) -> Result<u32, CodecError> {
        let ev = self.events.get(self.pos).ok_or(CodecError::UnexpectedEof)?;
        if ev.total != denom {
            return Err(CodecError::TargetOutOfRange {
                target: ev.cum,
                total: denom,
            });
        }
        Ok(ev.cum)
    }

    fn consume(&mut self, event: Event) -> Result<(), CodecError> {
        let ev = self.events.get(self.pos).ok_or(CodecError::UnexpectedEof)?;
        if *ev != event {
            return Err(CodecError::TargetOutOfRange {
                target: event.cum,
                total: event.total,
            });
        }
        self.pos += 1;
        Ok(())
    }
}

/// Encode a single byte using PPM-C with full exclusion. Returns `(matched_order, escape_count)`.
pub fn encode_symbol<M: ContextModel, S: EventSink>(
    model: &M,
    context: &[u8],
    sym: u8,
    sink: &mut S,
) -> Result<(usize, u32), CodecError> {
    let max_order = model.max_order();
    debug_assert!(max_order <= MAX_SUPPORTED_ORDER);

    let mut chain = [None; MAX_SUPPORTED_ORDER + 1];
    let matched = model.match_contexts(context, &mut chain[..=max_order]);

    let mut excluded = [false; 256];
    let mut remaining = 256;
    let mut escapes = 0;

    for (order, dist) in chain[..matched].iter().enumerate().rev() {
        let Some(dist) = *dist else { continue };

        let (mut total, mut distinct, mut cum) = (0, 0, 0);
        let mut found_freq = None;

        // Mark active symbols excluded in the same pass; discarded on hit, ready for backoff on escape.
        model.for_each_entry(dist, |b, count| {
            if excluded[b as usize] {
                return;
            }
            excluded[b as usize] = true;
            if b < sym {
                cum += count;
            } else if b == sym {
                found_freq = Some(count);
            }
            total += count;
            distinct += 1;
        });

        if distinct == 0 {
            continue;
        }

        let can_escape = order > 0 && distinct < remaining;
        let denom = if can_escape { total + distinct } else { total };

        if let Some(freq) = found_freq {
            sink.emit(Event {
                cum,
                freq,
                total: denom,
            });
            return Ok((order, escapes));
        }
        if !can_escape {
            return Err(CodecError::IncompleteOrder0(sym));
        }

        sink.emit(Event {
            cum: total,
            freq: distinct,
            total: denom,
        });
        escapes += 1;
        remaining -= distinct;
    }

    Err(CodecError::IncompleteOrder0(sym))
}

/// Decode a single byte using PPM-C with full exclusion.
pub fn decode_symbol<M: ContextModel, S: EventSource>(
    model: &M,
    context: &[u8],
    source: &mut S,
) -> Result<u8, CodecError> {
    let max_order = model.max_order();
    debug_assert!(max_order <= MAX_SUPPORTED_ORDER);

    let mut chain = [None; MAX_SUPPORTED_ORDER + 1];
    let matched = model.match_contexts(context, &mut chain[..=max_order]);

    let mut excluded = [false; 256];
    let mut remaining = 256;

    for (order, dist) in chain[..matched].iter().enumerate().rev() {
        let Some(dist) = *dist else { continue };

        let (mut total, mut distinct) = (0, 0);
        model.for_each_entry(dist, |b, count| {
            if !excluded[b as usize] {
                total += count;
                distinct += 1;
            }
        });

        if distinct == 0 {
            continue;
        }

        let can_escape = order > 0 && distinct < remaining;
        let denom = if can_escape { total + distinct } else { total };
        let target = source.peek_target(denom)?;
        if target >= denom {
            return Err(CodecError::TargetOutOfRange {
                target,
                total: denom,
            });
        }

        if can_escape && target >= total {
            source.consume(Event {
                cum: total,
                freq: distinct,
                total: denom,
            })?;
            model.for_each_entry(dist, |b, _| excluded[b as usize] = true);
            remaining -= distinct;
            continue;
        }

        let mut cum = 0;
        let mut decoded = None;
        model.for_each_entry(dist, |b, count| {
            if decoded.is_some() || excluded[b as usize] {
                return;
            }
            if target < cum + count {
                decoded = Some((b, cum, count));
            } else {
                cum += count;
            }
        });

        let (sym, sym_cum, freq) = decoded.ok_or(CodecError::TargetOutOfRange {
            target,
            total: denom,
        })?;
        source.consume(Event {
            cum: sym_cum,
            freq,
            total: denom,
        })?;
        return Ok(sym);
    }

    Err(CodecError::IncompleteOrder0(EOF))
}

/// Walk each `(context, sym)` pair of a URL (with implicit leading `\0` and trailing EOF `\0`).
fn visit_url_symbols(
    url: &[u8],
    max_order: usize,
    mut f: impl FnMut(&[u8], u8) -> Result<(), CodecError>,
) -> Result<(), CodecError> {
    if let Some(pos) = url.iter().position(|&b| b == EOF) {
        return Err(CodecError::ContainsNul(pos));
    }
    if max_order > MAX_SUPPORTED_ORDER {
        return Err(CodecError::OrderTooLarge(max_order));
    }

    let mut lead_buf = [0; MAX_SUPPORTED_ORDER + 1];
    for (i, sym) in url.iter().copied().chain(std::iter::once(EOF)).enumerate() {
        let ctx = if max_order == 0 {
            &[]
        } else if i < max_order {
            if i > 0 {
                lead_buf[i] = url[i - 1];
            }
            &lead_buf[..=i]
        } else {
            &url[i - max_order..i]
        };
        f(ctx, sym)?;
    }

    Ok(())
}

/// Encode a complete URL (implicit leading `\0` context and trailing `\0` EOF).
pub fn encode_url<M: ContextModel, S: EventSink>(
    model: &M,
    url: &[u8],
    sink: &mut S,
) -> Result<(), CodecError> {
    visit_url_symbols(url, model.max_order(), |ctx, sym| {
        encode_symbol(model, ctx, sym, sink)?;
        Ok(())
    })
}

/// Encode a URL and accumulate theoretical bit stats.
pub fn measure_url<M: ContextModel>(
    model: &M,
    url: &[u8],
    stats: &mut EntropyStats,
) -> Result<(), CodecError> {
    visit_url_symbols(url, model.max_order(), |ctx, sym| {
        let (_, escapes) = encode_symbol(model, ctx, sym, stats)?;
        stats.symbols += 1;
        stats.escapes += escapes as u64;
        Ok(())
    })?;
    stats.raw_bytes += url.len() as u64;
    Ok(())
}

/// Decode a complete URL from an [`EventSource`] until [`EOF`].
pub fn decode_url<M: ContextModel, S: EventSource>(
    model: &M,
    source: &mut S,
) -> Result<Vec<u8>, CodecError> {
    let max_order = model.max_order();
    if max_order > MAX_SUPPORTED_ORDER {
        return Err(CodecError::OrderTooLarge(max_order));
    }

    let mut out = vec![EOF];
    loop {
        let start = out.len().saturating_sub(max_order);
        let sym = decode_symbol(model, &out[start..], source)?;
        if sym == EOF {
            break;
        }
        out.push(sym);
    }
    out.remove(0);
    Ok(out)
}
