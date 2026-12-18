pub mod encode;
pub mod model;
pub mod storage;
pub mod train;

pub use encode::{
    CodecError, EntropyStats, Event, EventSink, EventSource, SliceEventSource, decode_symbol,
    decode_url, encode_symbol, encode_url, measure_url,
};
pub use model::{ContextModel, EOF, MAX_SUPPORTED_ORDER, ModelVersion, UrlError, normalize_url};
pub use storage::{DistSpan, FstModel, ModelHeader, StorageError};
pub use train::{DEFAULT_MAX_TOTAL, Trainer, quantize_u16};
pub use url::Url;

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_URLS: &[&str] = &[
        "https://search.nixos.org/options?channel=26.05&query=miniflux&type=options",
        "https://diataxis.fr/",
        "https://wiki.archlinux.org/title/Domain_name_resolution#DNS_servers",
        "https://docs.rs/radix_trie/latest/radix_trie/trait.TrieCommon.html",
        "https://en.wikipedia.org/wiki/Asymmetric_numeral_systems",
        "https://www.linuxserver.io/blog/2017-11-25-how-to-monitor-your-server-using-grafana-influxdb-and-telegraf",
        "https://dictionary.cambridge.org/dictionary/english/please",
        "https://example.com/unseen-path/with-weird-chars_123?foo=bar&baz=qux#frag",
        "http://a.b/",
        "x",
    ];

    fn train_sample(max_order: usize, min_count: u32) -> FstModel {
        let mut trainer = Trainer::new(max_order).unwrap();
        for url in &SAMPLE_URLS[..7] {
            trainer.observe_url(url.as_bytes()).unwrap();
        }
        trainer
            .build_model(min_count, DEFAULT_MAX_TOTAL, ModelVersion::new(7).unwrap())
            .unwrap()
    }

    #[test]
    fn model_version_is_six_bits() {
        assert_eq!(ModelVersion::BITS, 6);
        assert_eq!(ModelVersion::MAX, 63);
        assert_eq!(ModelVersion::new(0).unwrap().as_u8(), 0);
        assert_eq!(ModelVersion::new(63).unwrap().as_u8(), 63);
        assert!(ModelVersion::new(64).is_none());
    }

    #[test]
    fn order0_has_256_distinct_and_no_wasted_escape_mass() {
        let model = train_sample(0, 1);
        let mut chain = [None; 1];
        assert_eq!(model.match_contexts(b"", &mut chain), 1);

        let (mut count, mut sum) = (0usize, 0);
        model.for_each_entry(chain[0].unwrap(), |_, c| {
            count += 1;
            sum += c;
        });
        assert_eq!(count, 256);

        let mut events = Vec::new();
        encode_symbol(&model, b"", b'h', &mut events).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].total, sum);
    }

    #[test]
    fn rejects_nul_bytes_in_input() {
        let model = train_sample(4, 1);
        let mut events = Vec::new();
        assert_eq!(
            encode_url(&model, b"https://foo\0bar", &mut events).unwrap_err(),
            CodecError::ContainsNul(11)
        );
        let mut trainer = Trainer::new(4).unwrap();
        assert_eq!(
            trainer.observe_url(b"bad\0url").unwrap_err(),
            CodecError::ContainsNul(3)
        );
    }

    #[test]
    fn normalizes_and_validates_urls() {
        assert_eq!(
            normalize_url("  HTTPS://GitHub.COM:443  ")
                .unwrap()
                .as_str(),
            "https://github.com/"
        );
        assert_eq!(
            normalize_url("http://Example.ORG:80/a/b/../c?q=1#Top")
                .unwrap()
                .as_str(),
            "http://example.org/a/c?q=1#Top"
        );
        assert_eq!(
            normalize_url("https://example.com/hello world?x=café")
                .unwrap()
                .as_str(),
            "https://example.com/hello%20world?x=caf%C3%A9"
        );
        assert_eq!(
            normalize_url("javascript:alert(1)").unwrap_err(),
            UrlError::UnsupportedScheme("javascript".to_owned())
        );
        assert_eq!(
            normalize_url("https://example.com/a\0b").unwrap_err(),
            UrlError::ControlChar
        );
        assert_eq!(
            normalize_url("https://example.com/a\nb").unwrap_err(),
            UrlError::ControlChar
        );
        assert!(matches!(
            normalize_url("not a url"),
            Err(UrlError::Parse(_))
        ));
    }

    #[test]
    fn roundtrips_urls_across_pruning_and_orders() {
        for (order, min_count) in [(0, 1), (5, 1), (5, 2), (5, 4)] {
            let model = train_sample(order, min_count);
            assert_eq!(model.model_version().as_u8(), 7);

            for url in SAMPLE_URLS {
                let mut events = Vec::new();
                encode_url(&model, url.as_bytes(), &mut events).unwrap();

                let mut src = SliceEventSource::new(&events);
                let decoded = decode_url(&model, &mut src).unwrap();
                assert_eq!(decoded, url.as_bytes(), "mismatch at order={order}");
                assert_eq!(src.remaining(), 0);
            }
        }
    }
}
