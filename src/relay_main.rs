//! `vllm-router-relay` (lingjing 0018): decompresses router request bodies inside the
//! inference network and forwards them to the engine. See src/lingjing_body_relay/server.rs.
use clap::Parser;
use std::process::ExitCode;
use std::time::Duration;
use vllm_router_rs::lingjing_body_relay::server::{run, Cidr, Config};

#[derive(Parser, Debug)]
#[command(
    name = "vllm-router-relay",
    about = "zstd body relay between vllm-router and its engines"
)]
struct Args {
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, default_value_t = 29001)]
    metrics_port: u16,
    /// IPv4 CIDR an engine target may be in; repeat for several.
    #[arg(long = "allowed-target-cidr", value_name = "CIDR", required = true)]
    allowed_target_cidr: Vec<String>,
    #[arg(long, default_value_t = 8000)]
    allowed_target_port: u16,
    /// Largest compressed body accepted.
    #[arg(long, default_value_t = 32 << 20)]
    max_compressed_bytes: usize,
    /// Largest body after decompression; keep it at least the router's MAX_BYTES.
    #[arg(long, default_value_t = 32 << 20)]
    max_decompressed_bytes: usize,
    /// Largest zstd window (log2) a frame may declare.
    #[arg(long, default_value_t = 25)]
    max_window_log: u32,
    /// Requests decompressing or uploading at once; memory is about this times
    /// (max-compressed-bytes + max-decompressed-bytes). Streams after the engine answered
    /// do not count.
    #[arg(long, default_value_t = 8)]
    max_concurrency: usize,
    /// Relay -> engine request budget; not shorter than the router's.
    #[arg(long, default_value_t = 3600)]
    request_timeout_secs: u64,
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = Args::parse();
    let cidrs: Result<Vec<Cidr>, String> = args
        .allowed_target_cidr
        .iter()
        .map(|c| Cidr::parse(c))
        .collect();
    let cidrs = match cidrs {
        Ok(cidrs) => cidrs,
        Err(error) => {
            eprintln!("--allowed-target-cidr {error}");
            return ExitCode::from(2);
        }
    };
    if !(10..=31).contains(&args.max_window_log)
        || args.max_concurrency == 0
        || args.max_decompressed_bytes == 0
    {
        eprintln!("--max-window-log must be 10..=31, --max-concurrency and --max-decompressed-bytes above 0");
        return ExitCode::from(2);
    }
    let cfg = Config {
        host: args.host,
        port: args.port,
        metrics_port: args.metrics_port,
        allowed_target_cidrs: cidrs,
        allowed_target_port: args.allowed_target_port,
        max_compressed_bytes: args.max_compressed_bytes,
        max_decompressed_bytes: args.max_decompressed_bytes,
        max_window_log: args.max_window_log,
        max_concurrency: args.max_concurrency,
        request_timeout: Duration::from_secs(args.request_timeout_secs),
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("tokio runtime: {error}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(cfg)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("vllm-router-relay: {error}");
            ExitCode::FAILURE
        }
    }
}
