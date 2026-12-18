use std::fs::{self, File};
use std::io::{BufRead, BufReader};

use anyhow::{Context, Result};
use camino::{Utf8Path, Utf8PathBuf};
use clap::{Parser, Subcommand};
use furl_core::{
    DEFAULT_MAX_TOTAL, EntropyStats, FstModel, ModelVersion, Trainer, Url, measure_url,
    normalize_url,
};

#[derive(Parser)]
#[command(name = "furl", about = "Stateless URL compressor")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train an FST model from a newline-delimited URL corpus and write it to a `.furl` file.
    Train {
        #[arg(short = 'o', long, default_value_t = 6)]
        max_order: usize,
        #[arg(long, default_value_t = 16)]
        min_count: u32,
        #[arg(long, default_value_t = DEFAULT_MAX_TOTAL)]
        max_total: u16,
        #[arg(long, default_value_t = 0)]
        model_version: u8,
        #[arg(long)]
        max_urls: Option<usize>,
        corpus: Utf8PathBuf,
        output: Utf8PathBuf,
    },

    /// Measure theoretical compression of one URL (or a file of URLs) against a `.furl` model.
    Eval {
        model: Utf8PathBuf,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        url_file: Option<Utf8PathBuf>,
    },
}

fn load_urls(path: &Utf8Path, limit: Option<usize>) -> Result<Vec<Url>> {
    let file = File::open(path).with_context(|| format!("failed to open {path}"))?;
    BufReader::new(file)
        .lines()
        .filter_map(|res| match res {
            Ok(line) => normalize_url(&line).ok().map(Ok),
            Err(err) => Some(Err(err.into())),
        })
        .take(limit.unwrap_or(usize::MAX))
        .collect()
}

fn fmt_mib(bytes: usize) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Command::Train {
            max_order,
            min_count,
            max_total,
            model_version,
            max_urls,
            corpus,
            output,
        } => {
            let version = ModelVersion::new(model_version)
                .with_context(|| format!("model_version must be 0..={}", ModelVersion::MAX))?;

            let mut trainer = Trainer::new(max_order)?;
            for u in load_urls(&corpus, max_urls)? {
                trainer.observe_url(u.as_str().as_bytes())?;
            }
            let bytes = trainer.to_fst_bytes(min_count, max_total, version)?;
            fs::write(&output, &bytes)?;

            let hdr = FstModel::from_bytes(bytes)?.header();
            println!(
                "wrote {output} ({}, {} contexts, {} entries, v{})",
                fmt_mib(fs::metadata(&output)?.len() as usize),
                hdr.num_contexts,
                hdr.num_entries,
                hdr.model_version.as_u8()
            );
        }
        Command::Eval {
            model,
            url,
            url_file,
        } => {
            let fst = FstModel::open_mmap(model.as_std_path())?;
            let hdr = fst.header();
            println!(
                "Loaded {model}: v{}, max_order={}, contexts={}, fst={}",
                hdr.model_version.as_u8(),
                hdr.max_order,
                hdr.num_contexts,
                fmt_mib(hdr.fst_len as usize),
            );

            let urls = if let Some(u) = url {
                vec![normalize_url(&u)?]
            } else if let Some(path) = url_file {
                load_urls(&path, None)?
            } else {
                vec![normalize_url(
                    "https://dictionary.cambridge.org/dictionary/english/please",
                )?]
            };

            let mut stats = EntropyStats::default();
            for u in &urls {
                measure_url(&fst, u.as_str().as_bytes(), &mut stats)?;
            }
            println!(
                "URLs: {} | raw bytes: {} | est. bits: {:.2} ({:.2} B) | {:.4} bits/B ({:.2}% of original)",
                urls.len(),
                stats.raw_bytes,
                stats.bits,
                stats.bits / 8.0,
                stats.bits_per_byte(),
                stats.ratio_pct()
            );
        }
    }

    Ok(())
}
