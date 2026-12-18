use std::fs;
use std::hint::black_box;
use std::path::Path;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use furl_core::{
    DEFAULT_MAX_TOTAL, Event, EventSink, FstModel, ModelVersion, SliceEventSource, Trainer,
    decode_url, encode_url, normalize_url,
};

struct NullSink;
impl EventSink for NullSink {
    #[inline]
    fn emit(&mut self, event: Event) {
        black_box(event);
    }
}

fn load_fixture() -> (FstModel, Vec<Vec<u8>>) {
    let corpus_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../urls-10000.txt");
    let raw = fs::read_to_string(&corpus_path)
        .unwrap_or_else(|_| include_str!("../../../ood-urls.txt").to_owned());
    let lines: Vec<_> = raw
        .lines()
        .filter_map(|l| normalize_url(l).ok())
        .map(|u| u.as_str().as_bytes().to_vec())
        .collect();

    let split = (lines.len() * 9 / 10).max(1);
    let mut trainer = Trainer::new(6).unwrap();
    for u in &lines[..split] {
        trainer.observe_url(u).unwrap();
    }
    let model = trainer
        .build_model(4, DEFAULT_MAX_TOTAL, ModelVersion::new(0).unwrap())
        .unwrap();

    let eval_urls = if split < lines.len() {
        lines[split..].to_vec()
    } else {
        lines
    };
    (model, eval_urls)
}

fn bench_codec(c: &mut Criterion) {
    let (model, urls) = load_fixture();
    let recorded: Vec<Vec<Event>> = urls
        .iter()
        .map(|u| {
            let mut ev = Vec::new();
            encode_url(&model, u, &mut ev).unwrap();
            ev
        })
        .collect();

    let mut group = c.benchmark_group("ppm_fst");
    group.throughput(Throughput::Bytes(
        urls.iter().map(Vec::len).sum::<usize>() as u64
    ));

    group.bench_function("encode_url", |b| {
        b.iter(|| {
            let mut sink = NullSink;
            for u in &urls {
                encode_url(&model, black_box(u), &mut sink).unwrap();
            }
        });
    });

    group.bench_function("decode_url", |b| {
        b.iter(|| {
            for ev in &recorded {
                let mut src = SliceEventSource::new(black_box(ev));
                black_box(decode_url(&model, &mut src).unwrap());
            }
        });
    });

    group.finish();
}

criterion_group!(benches, bench_codec);
criterion_main!(benches);
