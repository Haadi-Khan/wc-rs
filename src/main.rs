use clap::Parser;
use rayon::prelude::*;
use regex::bytes::Regex;
use rustc_hash::FxHashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use walkdir::WalkDir;

#[derive(Parser, Clone)]
#[command(name = "wc-rs")]
#[command(about = "A fast word counter in Rust")]
struct Args {
    /// Number of worker threads (default: all CPU cores)
    #[arg(short = 'n')]
    threads: Option<usize>,

    /// Block size multiplier (blocks = multiplier * 1024) - ignored for compatibility
    #[arg(short = 'b', default_value = "16")]
    _blocks: usize,

    /// Enable parallel merge - ignored for compatibility
    #[arg(short = 'p')]
    _parallel_merge: bool,

    /// Silent mode (no output except final results)
    #[arg(short = 's')]
    silent: bool,

    /// Directory to scan
    directory: String,
}

type WordCount = FxHashMap<String, usize>;

static WORD_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"[a-zA-Z_][0-9a-zA-Z_]*").unwrap()
});

fn find_files(directory: &str) -> Vec<PathBuf> {
    WalkDir::new(directory)
        .into_iter()
        .par_bridge() // Parallelize directory traversal
        .filter_map(|e| e.ok())
        .filter(|entry| entry.file_type().is_file())
        .filter_map(|entry| {
            entry.path().extension().and_then(|ext| {
                if ext == "c" || ext == "h" {
                    Some(entry.path().to_path_buf())
                } else {
                    None
                }
            })
        })
        .collect()
}

fn count_words_in_file(path: &PathBuf) -> WordCount {
    match fs::read(path) {
        Ok(content) => {
            let mut counts = FxHashMap::with_capacity_and_hasher(1024, Default::default());
            
            if content.len() <= 64 * 1024 { // 64KB threshold
                for mat in WORD_REGEX.find_iter(&content) {
                    let word = String::from_utf8_lossy(mat.as_bytes()).to_string();
                    *counts.entry(word).or_insert(0) += 1;
                }
                return counts;
            }
            
            const CHUNK_SIZE: usize = 32 * 1024; // 32KB chunks
            let chunk_counts: Vec<WordCount> = content
                .par_chunks(CHUNK_SIZE)
                .enumerate()
                .map(|(chunk_idx, chunk)| {
                    let mut local_counts = FxHashMap::with_capacity_and_hasher(256, Default::default());
                    
                    let start_offset = if chunk_idx == 0 {
                        0
                    } else {
                        chunk.iter().position(|&b| !is_word_char(b)).unwrap_or(0)
                    };
                    
                    let chunk_slice = &chunk[start_offset..];
                    
                    let mut current_word = Vec::with_capacity(32);
                    
                    for &byte in chunk_slice {
                        if is_word_char(byte) {
                            current_word.push(byte);
                        } else if !current_word.is_empty() {
                            if let Ok(word) = std::str::from_utf8(&current_word) {
                                if !word.is_empty() {
                                    *local_counts.entry(word.to_string()).or_insert(0) += 1;
                                }
                            }
                            current_word.clear();
                        }
                    }
                    
                    if !current_word.is_empty() {
                        if let Ok(word) = std::str::from_utf8(&current_word) {
                            if !word.is_empty() {
                                *local_counts.entry(word.to_string()).or_insert(0) += 1;
                            }
                        }
                    }
                    
                    local_counts
                })
                .collect();
            
            for chunk_count in chunk_counts {
                for (word, count) in chunk_count {
                    *counts.entry(word).or_insert(0) += count;
                }
            }
            
            counts
        }
        Err(_) => FxHashMap::default(),
    }
}

#[inline(always)]
fn is_word_char(byte: u8) -> bool {
    static WORD_CHAR_TABLE: [bool; 256] = {
        let mut table = [false; 256];
        let mut i = 0;
        while i < 256 {
            table[i] = matches!(i as u8, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_');
            i += 1;
        }
        table
    };
    WORD_CHAR_TABLE[byte as usize]
}

fn merge_word_counts(mut acc: WordCount, counts: WordCount) -> WordCount {
    if acc.capacity() < acc.len() + counts.len() {
        acc.reserve(counts.len());
    }
    
    for (word, count) in counts {
        *acc.entry(word).or_insert(0) += count;
    }
    acc
}

fn run_word_counter(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let start_time = Instant::now();
    
    let num_threads = args.threads.unwrap_or_else(|| {
        let cpu_cores = num_cpus::get();
        std::cmp::min(cpu_cores * 2, 64)
    });
    
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .unwrap();
    
    if !args.silent {
        println!("wc-rs with {} threads (CPU cores: {})", num_threads, num_cpus::get());
    }
    
    let files = find_files(&args.directory);
    
    if files.is_empty() {
        if !args.silent {
            println!("No .c or .h files found in directory");
        }
        return Ok(());
    }
    
    if !args.silent {
        println!("In {} found {} files to scan", args.directory, files.len());
    }
    
    let total_counts = files
        .par_iter()
        .map(count_words_in_file)
        .reduce(|| FxHashMap::default(), merge_word_counts);
    
    let mut sorted_words: Vec<(String, usize)> = total_counts.into_iter().collect();
    
    sorted_words.par_sort_unstable_by(|a, b| {
        b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    
    let processing_time = start_time.elapsed();
    
    if !args.silent {
        println!("Processing time: {:.2?}", processing_time);
        println!("Total unique words: {}", sorted_words.len());
        println!();
        
        for (word, count) in sorted_words {
            println!("{}: {}", word, count);
        }
    }
    
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    
    let num_threads = args.threads.unwrap_or_else(num_cpus::get);
    
    if num_threads == 0 || num_threads > 128 {
        eprintln!("Number of threads must be between 1 and 128");
        std::process::exit(1);
    }

    run_word_counter(args)
}
