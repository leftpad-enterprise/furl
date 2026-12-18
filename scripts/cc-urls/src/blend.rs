use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;
use flate2::read::GzDecoder;
use furl_core::{Url, normalize_url};
use polars::prelude::*;
use rand::prelude::*;
use rand::rngs::StdRng;
use reqwest_middleware::ClientWithMiddleware;
use serde::Deserialize;
use tokio::io::AsyncWriteExt;

const HN_URL: &str = "https://huggingface.co/datasets/typedef-ai/hacker-news-dataset/resolve/main/data/2025_stories.parquet";
const REDDIT_TREE: &str =
    "https://huggingface.co/api/datasets/HuggingFaceGECLM/REDDIT_submissions/tree/main/data";
const REDDIT_BASE: &str =
    "https://huggingface.co/datasets/HuggingFaceGECLM/REDDIT_submissions/resolve/main/";
const WIKI_URL: &str =
    "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-externallinks.sql.gz";

const REDDIT_SUBS: &[&str] = &[
    "technology",
    "programming",
    "todayilearned",
    "Documentaries",
    "gadgets",
    "podcasts",
    "UpliftingNews",
];

#[derive(Args)]
pub(crate) struct BlendArgs {
    #[arg(long, default_value = "/tmp/furl-corpus-cache")]
    cache_dir: PathBuf,
    #[arg(long, default_value_t = 160_000)]
    hn: usize,
    #[arg(long, default_value_t = 260_000)]
    reddit: usize,
    #[arg(long, default_value_t = 180_000)]
    wiki: usize,
    #[arg(long, default_value = "urls.txt")]
    cc_file: PathBuf,
    #[arg(long, default_value_t = 100_000)]
    cc: usize,
    #[arg(long, default_value_t = 15_000)]
    max_per_host: usize,
    #[arg(long, default_value = "ood-urls.txt")]
    exclude_file: PathBuf,
    #[arg(short, long, default_value = "corpus-blended.txt")]
    output: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(Deserialize)]
struct HfTreeItem {
    path: String,
}

fn parse_corpus_url(raw: &str, excluded: &HashSet<String>) -> Option<Url> {
    let url = normalize_url(raw).ok()?;
    let s = url.as_str();
    (s.len() <= 512 && !excluded.contains(s)).then_some(url)
}

async fn download_cached(client: &ClientWithMiddleware, url: &str, dest: &Path) -> Result<PathBuf> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    if fs::metadata(dest).is_ok_and(|m| m.len() > 10_000) {
        return Ok(dest.to_path_buf());
    }

    let tmp = dest.with_extension("part");
    eprintln!("downloading {} ...", dest.display());
    let mut resp = client.get(url).send().await?.error_for_status()?;
    let mut out = tokio::io::BufWriter::new(tokio::fs::File::create(&tmp).await?);
    while let Some(chunk) = resp.chunk().await? {
        out.write_all(&chunk).await?;
    }
    out.flush().await?;
    drop(out);
    fs::rename(&tmp, dest)?;
    Ok(dest.to_path_buf())
}

fn scan_parquet_sample(path: &Path, cols: &[&str], limit: usize, seed: u64) -> Result<DataFrame> {
    let exprs: Vec<_> = cols.iter().map(|&c| col(c)).collect();
    let mut df = LazyFrame::scan_parquet(
        path.to_str().context("non-utf8 path")?.into(),
        Default::default(),
    )?
    .select(exprs)
    .filter(col("url").is_not_null().and(col("url").neq(lit(""))))
    .collect()?;
    if df.height() > limit {
        df = df.sample_n_literal(limit, false, None, Some(seed))?;
    }
    Ok(df)
}

async fn fetch_hn(
    client: &ClientWithMiddleware,
    cache_dir: &Path,
    limit: usize,
    seed: u64,
    excluded: &HashSet<String>,
) -> Result<Vec<Url>> {
    let local = download_cached(client, HN_URL, &cache_dir.join("hn_2025_stories.parquet")).await?;
    let df = scan_parquet_sample(&local, &["url", "id"], limit, seed)?;

    let mut urls: Vec<Url> = df
        .column("url")?
        .str()?
        .iter()
        .flatten()
        .filter_map(|u| parse_corpus_url(u, excluded))
        .collect();

    let item_cap = (urls.len() / 30).max(1);
    urls.extend(
        df.column("id")?
            .i64()?
            .iter()
            .flatten()
            .take(item_cap)
            .filter_map(|id| {
                parse_corpus_url(
                    &format!("https://news.ycombinator.com/item?id={id}"),
                    excluded,
                )
            }),
    );
    Ok(urls)
}

async fn fetch_reddit(
    client: &ClientWithMiddleware,
    cache_dir: &Path,
    total_limit: usize,
    seed: u64,
    excluded: &HashSet<String>,
) -> Result<Vec<Url>> {
    let tree_cache = cache_dir.join("reddit_tree.json");
    let tree_json = if tree_cache.exists() {
        fs::read_to_string(&tree_cache)?
    } else {
        fs::create_dir_all(cache_dir)?;
        let text = client
            .get(REDDIT_TREE)
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        fs::write(&tree_cache, &text)?;
        text
    };

    let mut by_sub: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in serde_json::from_str::<Vec<HfTreeItem>>(&tree_json)? {
        if let Some(sub) = item
            .path
            .strip_prefix("data/")
            .and_then(|r| r.split('-').next())
            && REDDIT_SUBS.contains(&sub)
        {
            by_sub.entry(sub.to_owned()).or_default().push(item.path);
        }
    }

    let per_sub = (total_limit / by_sub.len().max(1)).max(1);
    let mut urls = Vec::new();

    for (idx, &sub) in REDDIT_SUBS.iter().enumerate() {
        let Some(shards) = by_sub.get_mut(sub) else {
            continue;
        };
        shards.sort();
        let Some(shard) = shards.last() else {
            continue;
        };

        let local = cache_dir.join(format!("reddit_{sub}.parquet"));
        if !local.exists() && idx > 0 {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        if let Err(err) = download_cached(client, &format!("{REDDIT_BASE}{shard}"), &local).await {
            eprintln!("skipping reddit/{sub}: {err}");
            continue;
        }

        let df = scan_parquet_sample(&local, &["url", "permalink"], per_sub, seed)?;
        let (mut ext, mut perms) = (Vec::new(), Vec::new());
        for (u_opt, p_opt) in df
            .column("url")?
            .str()?
            .iter()
            .zip(df.column("permalink")?.str()?.iter())
        {
            if let Some(url) = u_opt.and_then(|u| parse_corpus_url(u, excluded)) {
                let host = url.host_str().unwrap_or("");
                if host.ends_with("reddit.com") || host.ends_with("redd.it") {
                    perms.push(url);
                } else {
                    ext.push(url);
                }
            } else if let Some(p) = p_opt
                && p.starts_with("/r/")
                && let Some(url) = parse_corpus_url(&format!("https://www.reddit.com{p}"), excluded)
            {
                perms.push(url);
            }
        }
        let perm_cap = (ext.len() / 6).max(50);
        urls.extend(ext);
        urls.extend(perms.into_iter().take(perm_cap));
    }
    Ok(urls)
}

fn parse_sql_str(s: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                let (_, esc) = chars.next()?;
                if !matches!(esc, '\'' | '"' | '\\') {
                    out.push('\\');
                }
                out.push(esc);
            }
            '\'' => return Some((out, &s[i + 1..])),
            _ => out.push(c),
        }
    }
    None
}

fn parse_wiki_url(line: &str, excluded: &HashSet<String>) -> Option<Url> {
    let rest = line
        .strip_prefix('(')?
        .splitn(3, ',')
        .nth(2)?
        .strip_prefix('\'')?;
    let (domain_idx, after) = parse_sql_str(rest)?;
    let (path, _) = parse_sql_str(after.strip_prefix(",'")?)?;

    let (scheme, host_rev) = domain_idx.split_once("://")?;
    let (host_part, port) = match host_rev.trim_end_matches('.').split_once(':') {
        Some((h, p)) => (h.trim_end_matches('.'), Some(p)),
        None => (host_rev.trim_end_matches('.'), None),
    };
    let host = host_part
        .split('.')
        .filter(|s| !s.is_empty())
        .rev()
        .collect::<Vec<_>>()
        .join(".");
    let raw = match port {
        Some(p) => format!("{scheme}://{host}:{p}{path}"),
        None => format!("{scheme}://{host}{path}"),
    };
    parse_corpus_url(&raw, excluded)
}

async fn fetch_wiki(
    client: &ClientWithMiddleware,
    cache_dir: &Path,
    limit: usize,
    seed: u64,
    excluded: &HashSet<String>,
) -> Result<Vec<Url>> {
    let local = download_cached(
        client,
        WIKI_URL,
        &cache_dir.join("simplewiki-externallinks.sql.gz"),
    )
    .await?;
    let mut reader = BufReader::with_capacity(256 * 1024, GzDecoder::new(File::open(&local)?));
    let mut rng = StdRng::seed_from_u64(seed);
    let mut reservoir = Vec::with_capacity(limit);
    let mut host_counts: HashMap<String, usize> = HashMap::new();
    let mut seen = 0usize;
    let mut buf = Vec::with_capacity(512);

    while reader.read_until(b'\n', &mut buf)? > 0 {
        if buf.starts_with(b"(")
            && let Ok(line) = std::str::from_utf8(&buf)
            && let Some(url) = parse_wiki_url(line, excluded)
        {
            let cnt = host_counts
                .entry(url.host_str().unwrap().to_owned())
                .or_insert(0);
            if *cnt < 1_500 {
                *cnt += 1;
                seen += 1;
                if reservoir.len() < limit {
                    reservoir.push(url);
                } else {
                    let j = rng.random_range(0..seen);
                    if j < limit {
                        reservoir[j] = url;
                    }
                }
            }
        }
        buf.clear();
    }
    Ok(reservoir)
}

fn load_local_cc(path: &Path, limit: usize, excluded: &HashSet<String>) -> Result<Vec<Url>> {
    if !path.exists() || limit == 0 {
        return Ok(Vec::new());
    }
    let mut host_counts: HashMap<String, usize> = HashMap::new();
    Ok(BufReader::new(File::open(path)?)
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| {
            let url = parse_corpus_url(&line, excluded)?;
            let cnt = host_counts
                .entry(url.host_str().unwrap().to_owned())
                .or_insert(0);
            (*cnt < 20).then(|| {
                *cnt += 1;
                url
            })
        })
        .take(limit)
        .collect())
}

pub(crate) async fn run_blend(args: BlendArgs) -> Result<()> {
    let excluded: HashSet<String> = fs::read_to_string(&args.exclude_file)
        .map(|s| {
            s.lines()
                .filter_map(|l| normalize_url(l).ok())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let client = crate::download::new_client()?;
    let pools = [
        (
            "hn",
            fetch_hn(&client, &args.cache_dir, args.hn, args.seed, &excluded).await?,
        ),
        (
            "reddit",
            fetch_reddit(&client, &args.cache_dir, args.reddit, args.seed, &excluded).await?,
        ),
        (
            "wiki",
            fetch_wiki(&client, &args.cache_dir, args.wiki, args.seed, &excluded).await?,
        ),
        ("cc", load_local_cc(&args.cc_file, args.cc, &excluded)?),
    ];

    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut seen: HashSet<String> = HashSet::new();
    let mut host_counts: HashMap<String, usize> = HashMap::new();
    let mut final_urls: Vec<String> = Vec::new();
    let mut by_src: BTreeMap<&str, usize> = BTreeMap::new();

    for (src, mut pool) in pools {
        pool.shuffle(&mut rng);
        for url in pool {
            if seen.contains(url.as_str()) {
                continue;
            }
            let cnt = host_counts
                .entry(url.host_str().unwrap().to_owned())
                .or_insert(0);
            if *cnt >= args.max_per_host {
                continue;
            }
            *cnt += 1;
            let s = String::from(url);
            seen.insert(s.clone());
            final_urls.push(s);
            *by_src.entry(src).or_insert(0) += 1;
        }
    }
    final_urls.shuffle(&mut rng);

    let mut writer = BufWriter::new(File::create(&args.output)?);
    for url in &final_urls {
        writeln!(writer, "{url}")?;
    }
    writer.flush()?;

    println!(
        "wrote {} unique normalized URLs across {} hosts to {} ({by_src:?})",
        final_urls.len(),
        host_counts.len(),
        args.output.display()
    );
    Ok(())
}
