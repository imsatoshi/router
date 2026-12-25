//! `vllm-router-relay` (lingjing 0018): a minimal server in the inference network that takes a
//! zstd body from the router, decompresses it completely, checks it, and only then forwards
//! it to the engine named in `x-lingjing-relay-target`. The response streams back unbuffered.
//!
//! Deliberately not the router's server: no response compression (it would buffer SSE), no
//! 512 MiB body limit, no WASM or other middleware. One handler, fixed method and path.
//!
//! Marker rules (router side in `client.rs`):
//! - `x-lingjing-relay-origin: engine` only on responses whose status and headers came from
//!   the engine; any such header from the engine or the router is removed first.
//! - `x-lingjing-relay-error: pre-forward;reason=..` only when no byte reached the engine,
//!   and only after the whole request body has been read (otherwise the router may see a
//!   write error first and lose the marker).
//! - `x-lingjing-relay-error: post-forward;reason=upstream_error` when the engine connection
//!   failed after it was established.
//! - Anything else (axum 404/405, a panic) carries no marker, which the router treats as
//!   unknown and never replays.

use super::{
    decompress, is_hop_by_hop, is_ours, Limits, PreForward, ERROR_HEADER, ORIGIN_HEADER,
    TARGET_HEADER,
};
use crate::lingjing_forward::Forward;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::StreamExt;
use std::net::{Ipv4Addr, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tracing::{info, warn};

/// Relay -> engine, aligned with 0014: keepalive 30 s, `TCP_USER_TIMEOUT` 200 s.
const ENGINE_KEEPALIVE: Duration = Duration::from_secs(30);
#[cfg(target_os = "linux")]
const ENGINE_USER_TIMEOUT: Duration = Duration::from_secs(200);
/// Engines are in the same network; a connect slower than this is a dead target.
const ENGINE_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Router -> relay connections: notice a router node that disappeared, so the engine side
/// is closed (cancellation) instead of generating into the void.
const INBOUND_KEEPALIVE_IDLE: Duration = Duration::from_secs(10);
const INBOUND_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);
#[cfg(target_os = "linux")]
const INBOUND_USER_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cidr {
    network: u32,
    mask: u32,
}

impl Cidr {
    pub fn parse(text: &str) -> Result<Self, String> {
        let (ip, len) = text
            .trim()
            .split_once('/')
            .ok_or_else(|| format!("{text}: not a.b.c.d/n"))?;
        let ip: Ipv4Addr = ip
            .parse()
            .map_err(|_| format!("{text}: not an IPv4 address"))?;
        let len: u32 = len
            .parse()
            .map_err(|_| format!("{text}: bad prefix length"))?;
        if len > 32 {
            return Err(format!("{text}: prefix length over 32"));
        }
        let mask = if len == 0 { 0 } else { u32::MAX << (32 - len) };
        Ok(Self {
            network: u32::from(ip) & mask,
            mask,
        })
    }

    pub fn contains(&self, ip: Ipv4Addr) -> bool {
        u32::from(ip) & self.mask == self.network
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub metrics_port: u16,
    pub allowed_target_cidrs: Vec<Cidr>,
    pub allowed_target_port: u16,
    pub max_compressed_bytes: usize,
    pub max_decompressed_bytes: usize,
    pub max_window_log: u32,
    pub max_concurrency: usize,
    pub request_timeout: Duration,
}

pub struct Relay {
    cfg: Config,
    client: reqwest::Client,
    permits: Arc<Semaphore>,
    shutting_down: AtomicBool,
}

impl Relay {
    pub fn new(cfg: Config) -> Result<Arc<Self>, reqwest::Error> {
        let builder = reqwest::Client::builder()
            .no_proxy()
            .http1_only()
            // A fresh connection per request: a connect failure then proves no byte reached
            // the engine; a pooled connection could fail after part of a body was written.
            .pool_max_idle_per_host(0)
            .connect_timeout(ENGINE_CONNECT_TIMEOUT)
            .timeout(cfg.request_timeout)
            .tcp_nodelay(true)
            .tcp_keepalive(Some(ENGINE_KEEPALIVE))
            .tcp_keepalive_interval(ENGINE_KEEPALIVE)
            .tcp_keepalive_retries(6u32);
        #[cfg(target_os = "linux")]
        let builder = builder.tcp_user_timeout(Some(ENGINE_USER_TIMEOUT));
        let client = crate::lingjing_forward::observe_client(builder)
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Arc::new(Self {
            permits: Arc::new(Semaphore::new(cfg.max_concurrency.max(1))),
            cfg,
            client,
            shutting_down: AtomicBool::new(false),
        }))
    }

    pub fn begin_shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        metrics::gauge!("lingjing_body_relay_shutting_down").set(1.0);
    }

    fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }

    fn target(&self, headers: &HeaderMap) -> Option<SocketAddr> {
        let mut values = headers.get_all(TARGET_HEADER).iter();
        let (Some(value), None) = (values.next(), values.next()) else {
            return None;
        };
        // IPv4 literal and port only: `SocketAddrV4` rejects names, IPv6 and anything extra.
        let addr: std::net::SocketAddrV4 = value.to_str().ok()?.parse().ok()?;
        (addr.port() == self.cfg.allowed_target_port
            && self
                .cfg
                .allowed_target_cidrs
                .iter()
                .any(|cidr| cidr.contains(*addr.ip())))
        .then_some(SocketAddr::V4(addr))
    }
}

pub fn app(relay: Arc<Relay>) -> axum::Router {
    axum::Router::new()
        .route("/v1/chat/completions", post(relay_chat))
        .route("/healthz", get(healthz))
        .with_state(relay)
}

async fn healthz(State(relay): State<Arc<Relay>>) -> Response {
    if relay.is_shutting_down() {
        (StatusCode::SERVICE_UNAVAILABLE, "shutting down").into_response()
    } else {
        (StatusCode::OK, "ok").into_response()
    }
}

fn pre_forward(reason: PreForward) -> Response {
    metrics::counter!("lingjing_body_relay_requests_total", "result" => "rejected").increment(1);
    metrics::counter!("lingjing_body_relay_rejected_total", "reason" => reason.as_str())
        .increment(1);
    let status = match reason {
        PreForward::Overloaded | PreForward::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
        PreForward::EngineUnreachable => StatusCode::BAD_GATEWAY,
        PreForward::Decompress => StatusCode::BAD_REQUEST,
        PreForward::TargetRejected => StatusCode::FORBIDDEN,
    };
    let mut response = (status, reason.as_str()).into_response();
    response.headers_mut().insert(
        ERROR_HEADER,
        HeaderValue::from_str(&format!("pre-forward;reason={}", reason.as_str())).expect("ascii"),
    );
    response
}

fn upstream_error(phase: &'static str) {
    metrics::counter!("lingjing_body_relay_upstream_errors_total", "phase" => phase).increment(1);
}

enum Read {
    Body(Vec<u8>),
    /// The router went away mid-upload; nobody is left to answer.
    Gone,
    TooLarge,
}

/// Read the whole request body, keeping it only when `keep`. Bounded by `limit` either way.
async fn read_body(body: Body, limit: usize, keep: bool) -> Read {
    let mut stream = body.into_data_stream();
    let mut kept = Vec::new();
    let mut total = 0usize;
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else { return Read::Gone };
        total = total.saturating_add(chunk.len());
        if total > limit {
            return Read::TooLarge;
        }
        if keep {
            kept.extend_from_slice(&chunk);
        }
    }
    Read::Body(kept)
}

fn is_zstd(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(header::CONTENT_ENCODING).iter();
    matches!((values.next(), values.next()), (Some(v), None) if v.as_bytes().eq_ignore_ascii_case(b"zstd"))
}

/// Counts a request whose handler was dropped before it answered: the router went away
/// (hyper drops the handler when the connection dies mid-upload or mid-wait).
struct Unanswered(bool);

impl Drop for Unanswered {
    fn drop(&mut self) {
        if self.0 {
            metrics::counter!("lingjing_body_relay_requests_total", "result" => "client_gone")
                .increment(1);
        }
    }
}

async fn relay_chat(state: State<Arc<Relay>>, request: Request) -> Response {
    let mut unanswered = Unanswered(true);
    let response = handle_chat(state, request).await;
    unanswered.0 = false;
    response
}

async fn handle_chat(State(relay): State<Arc<Relay>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let declared = parts
        .headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|n| n > relay.cfg.max_compressed_bytes as u64) {
        // Never sent by the router (it relays at most MAX_BYTES * 0.9). Do not read it.
        let mut response = pre_forward(PreForward::Decompress);
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
        return response;
    }

    // Decide without buffering; answer only after the body has been read in full.
    let mut reject = None;
    if relay.is_shutting_down() {
        reject = Some(PreForward::ShuttingDown);
    }
    let target = relay.target(&parts.headers);
    if target.is_none() {
        reject.get_or_insert(PreForward::TargetRejected);
    }
    if !is_zstd(&parts.headers) {
        reject.get_or_insert(PreForward::Decompress);
    }
    let permit = match reject {
        Some(_) => None,
        None => match relay.permits.clone().try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                reject = Some(PreForward::Overloaded);
                None
            }
        },
    };
    let compressed = match read_body(body, relay.cfg.max_compressed_bytes, reject.is_none()).await {
        Read::Body(bytes) => bytes,
        Read::Gone => {
            metrics::counter!("lingjing_body_relay_requests_total", "result" => "client_gone")
                .increment(1);
            return StatusCode::BAD_REQUEST.into_response();
        }
        Read::TooLarge => {
            let mut response = pre_forward(PreForward::Decompress);
            response
                .headers_mut()
                .insert(header::CONNECTION, HeaderValue::from_static("close"));
            return response;
        }
    };
    if let Some(reason) = reject {
        if reason == PreForward::TargetRejected {
            warn!("body relay refused a target outside the allowlist");
        }
        return pre_forward(reason);
    }
    let (Some(target), Some(permit)) = (target, permit) else {
        return pre_forward(PreForward::TargetRejected);
    };

    let limits = Limits {
        max_decompressed: relay.cfg.max_decompressed_bytes as u64,
        max_window_log: relay.cfg.max_window_log,
    };
    let started = Instant::now();
    let plain = match tokio::task::spawn_blocking(move || decompress(&compressed, limits)).await {
        Ok(Ok(plain)) => plain,
        Ok(Err(error)) => {
            // The error names the check, never body content.
            warn!(?error, "body relay could not decompress a request");
            return pre_forward(PreForward::Decompress);
        }
        Err(_) => return pre_forward(PreForward::Decompress),
    };
    metrics::histogram!("lingjing_body_relay_decompress_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    metrics::histogram!("lingjing_body_relay_decompressed_bytes").record(plain.len() as f64);

    let url = format!("http://{target}/v1/chat/completions");
    let mut builder = relay.client.post(&url).body(plain);
    for (name, value) in &parts.headers {
        let lower = name.as_str();
        if is_hop_by_hop(lower)
            || is_ours(lower)
            || *name == header::CONTENT_LENGTH
            || *name == header::CONTENT_ENCODING
            || *name == header::EXPECT
        {
            continue;
        }
        builder = builder.header(name, value);
    }
    let target_name = target.to_string();
    let mut forward = Forward::new(Some(&parts.headers), &target_name, 0, false).via_relay();
    let result = forward.send(builder.send()).await;
    // The body has been handed to the engine connection (or dropped): free the memory slot.
    drop(permit);
    let upstream = match result {
        Ok(upstream) => upstream,
        Err(error) if forward.is_pre_send(&error) => {
            forward.log("connect", 0, Some(&error));
            upstream_error("connect");
            return pre_forward(PreForward::EngineUnreachable);
        }
        Err(error) => {
            forward.log("send_or_wait_headers", 0, Some(&error));
            upstream_error("send_or_wait_headers");
            metrics::counter!("lingjing_body_relay_requests_total", "result" => "upstream_error")
                .increment(1);
            let mut response =
                (StatusCode::BAD_GATEWAY, "engine connection failed").into_response();
            response.headers_mut().insert(
                ERROR_HEADER,
                HeaderValue::from_static("post-forward;reason=upstream_error"),
            );
            return response;
        }
    };
    metrics::counter!("lingjing_body_relay_requests_total", "result" => "forwarded").increment(1);

    let status = upstream.status();
    let mut headers = HeaderMap::new();
    for (name, value) in upstream.headers() {
        if !is_hop_by_hop(name.as_str()) && !is_ours(name.as_str()) {
            headers.append(name.clone(), value.clone());
        }
    }
    headers.insert(ORIGIN_HEADER, HeaderValue::from_static("engine"));
    let stream = Streaming {
        inner: Box::pin(upstream.bytes_stream()),
        forward: Some(forward),
        status: status.as_u16(),
        failed: false,
        first: true,
    };
    metrics::gauge!("lingjing_body_relay_active_streams").increment(1.0);
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

/// The engine body, chunk by chunk. Dropping it (router gone, at any point) drops the engine
/// connection, which is how cancellation reaches the engine.
struct Streaming {
    inner: Pin<Box<dyn futures_util::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>,
    forward: Option<Forward>,
    status: u16,
    failed: bool,
    first: bool,
}

impl futures_util::Stream for Streaming {
    type Item = reqwest::Result<bytes::Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = self.inner.as_mut().poll_next(cx);
        match &item {
            Poll::Ready(Some(Ok(_))) if self.first => {
                self.first = false;
                if let Some(forward) = self.forward.as_mut() {
                    forward.first_stream_chunk();
                }
            }
            Poll::Ready(Some(Err(error))) => {
                self.failed = true;
                upstream_error("response_body");
                if let Some(forward) = self.forward.take() {
                    forward.log("response_body", self.status, Some(error));
                }
            }
            Poll::Ready(None) => {
                if let Some(forward) = self.forward.take() {
                    forward.log("complete", self.status, None);
                }
            }
            _ => {}
        }
        item
    }
}

impl Drop for Streaming {
    fn drop(&mut self) {
        metrics::gauge!("lingjing_body_relay_active_streams").decrement(1.0);
        if let Some(forward) = self.forward.take() {
            if !self.failed {
                forward.log("downstream_closed", self.status, None);
            }
        }
    }
}

fn tune_inbound(stream: &tokio::net::TcpStream) {
    let _ = stream.set_nodelay(true);
    let socket = socket2::SockRef::from(stream);
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(INBOUND_KEEPALIVE_IDLE)
        .with_interval(INBOUND_KEEPALIVE_INTERVAL)
        .with_retries(3);
    if let Err(error) = socket.set_tcp_keepalive(&keepalive) {
        warn!(%error, "body relay could not set inbound keepalive");
    }
    #[cfg(target_os = "linux")]
    if let Err(error) = socket.set_tcp_user_timeout(Some(INBOUND_USER_TIMEOUT)) {
        warn!(%error, "body relay could not set inbound TCP_USER_TIMEOUT");
    }
}

/// Serve until `shutdown` resolves, then: refuse new connections, close idle keep-alive
/// connections, answer requests still arriving with `shutting_down`, and let in-flight
/// streams finish (Kubernetes bounds this with the termination grace period).
pub async fn serve(
    relay: Arc<Relay>,
    listener: tokio::net::TcpListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    use axum::serve::ListenerExt;
    let on_shutdown = relay.clone();
    let listener = listener.tap_io(|stream: &mut tokio::net::TcpStream| tune_inbound(stream));
    axum::serve(listener, app(relay))
        .with_graceful_shutdown(async move {
            shutdown.await;
            on_shutdown.begin_shutdown();
            info!("body relay shutting down: no new connections, in-flight requests continue");
        })
        .await
}

async fn termination() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
    tokio::select! {
        _ = term.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
}

/// Entry point of `vllm-router-relay`.
pub async fn run(cfg: Config) -> std::io::Result<()> {
    let metrics_addr = SocketAddr::new(
        cfg.host
            .parse()
            .unwrap_or(std::net::IpAddr::V4(Ipv4Addr::UNSPECIFIED)),
        cfg.metrics_port,
    );
    super::prometheus_buckets(
        metrics_exporter_prometheus::PrometheusBuilder::new().with_http_listener(metrics_addr),
    )
    .install()
    .map_err(std::io::Error::other)?;
    metrics::gauge!("lingjing_body_relay_shutting_down").set(0.0);
    metrics::gauge!("lingjing_body_relay_active_streams").set(0.0);
    let relay = Relay::new(cfg.clone()).map_err(std::io::Error::other)?;
    let listener = tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port)).await?;
    info!(
        port = cfg.port,
        metrics_port = cfg.metrics_port,
        allowed_target_port = cfg.allowed_target_port,
        cidrs = cfg.allowed_target_cidrs.len(),
        max_compressed_bytes = cfg.max_compressed_bytes,
        max_decompressed_bytes = cfg.max_decompressed_bytes,
        max_window_log = cfg.max_window_log,
        max_concurrency = cfg.max_concurrency,
        "body relay listening"
    );
    serve(relay, listener, termination()).await
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use super::*;
    use crate::lingjing_body_relay::{compress, LEVEL};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

    #[derive(Clone, Copy)]
    pub(crate) enum Act {
        Reply(&'static [u8]),
        /// Read the request, never answer.
        Hold,
        /// Send these bytes (head + first chunk), then stall.
        StartThenHold(&'static [u8]),
        /// Head and first chunk, then the second chunk after a pause, then the end.
        Slow(&'static [u8], &'static [u8], &'static [u8]),
        Close,
    }

    pub(crate) struct Captured {
        pub head: String,
        pub body: Vec<u8>,
    }

    pub(crate) struct FakeEngine {
        pub addr: SocketAddr,
        pub requests: UnboundedReceiver<Captured>,
        pub accepted: UnboundedReceiver<()>,
        /// The peer closed its side after the act (cancellation reached the engine).
        pub closed: UnboundedReceiver<Instant>,
    }

    pub(crate) async fn read_request(socket: &mut TcpStream) -> Option<Captured> {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            if socket.read(&mut byte).await.ok()? != 1 {
                return None;
            }
            head.push(byte[0]);
        }
        let head = String::from_utf8(head).ok()?;
        let length: usize = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().parse().unwrap())
            })
            .unwrap_or(0);
        let mut body = vec![0; length];
        socket.read_exact(&mut body).await.ok()?;
        Some(Captured { head, body })
    }

    pub(crate) async fn fake_engine(act: Act) -> FakeEngine {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (req_tx, requests) = unbounded_channel();
        let (acc_tx, accepted) = unbounded_channel();
        let (closed_tx, closed) = unbounded_channel();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let _ = acc_tx.send(());
                let (req_tx, closed_tx) = (req_tx.clone(), closed_tx.clone());
                tokio::spawn(async move {
                    let Some(captured) = read_request(&mut socket).await else {
                        return;
                    };
                    let _ = req_tx.send(captured);
                    match act {
                        Act::Reply(bytes) => {
                            let _ = socket.write_all(bytes).await;
                            return;
                        }
                        Act::Close => return,
                        Act::Hold => {}
                        Act::StartThenHold(bytes) => {
                            let _ = socket.write_all(bytes).await;
                            loop {
                                match read_request(&mut socket).await {
                                    Some(captured) => {
                                        let _ = req_tx.send(captured);
                                        if socket.write_all(bytes).await.is_err() {
                                            return;
                                        }
                                    }
                                    None => {
                                        let _ = closed_tx.send(Instant::now());
                                        return;
                                    }
                                }
                            }
                        }
                        Act::Slow(first, second, end) => {
                            let _ = socket.write_all(first).await;
                            tokio::time::sleep(Duration::from_millis(400)).await;
                            let _ = socket.write_all(second).await;
                            let _ = socket.write_all(end).await;
                            return;
                        }
                    }
                    let mut buf = [0u8; 64];
                    loop {
                        match tokio::time::timeout(Duration::from_secs(30), socket.read(&mut buf))
                            .await
                        {
                            Ok(Ok(0)) | Ok(Err(_)) => {
                                let _ = closed_tx.send(Instant::now());
                                return;
                            }
                            Ok(Ok(_)) => {}
                            Err(_) => return,
                        }
                    }
                });
            }
        });
        FakeEngine {
            addr,
            requests,
            accepted,
            closed,
        }
    }

    pub(crate) fn test_config(port: u16) -> Config {
        Config {
            host: "127.0.0.1".into(),
            port: 0,
            metrics_port: 0,
            allowed_target_cidrs: vec![Cidr::parse("127.0.0.0/8").unwrap()],
            allowed_target_port: port,
            max_compressed_bytes: 1 << 20,
            max_decompressed_bytes: 4 << 20,
            max_window_log: 25,
            max_concurrency: 4,
            request_timeout: Duration::from_secs(30),
        }
    }

    pub(crate) struct RunningRelay {
        pub url: String,
        pub addr: SocketAddr,
        pub relay: Arc<Relay>,
        pub stop: Option<tokio::sync::oneshot::Sender<()>>,
        pub done: tokio::task::JoinHandle<std::io::Result<()>>,
    }

    pub(crate) async fn start_relay(cfg: Config) -> RunningRelay {
        let relay = Relay::new(cfg).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, rx) = tokio::sync::oneshot::channel::<()>();
        let done = tokio::spawn(serve(relay.clone(), listener, async move {
            let _ = rx.await;
        }));
        RunningRelay {
            url: format!("http://{addr}"),
            addr,
            relay,
            stop: Some(stop),
            done,
        }
    }

    fn chat_body() -> Vec<u8> {
        let text = "relay test message ".repeat(2000);
        serde_json::to_vec(&serde_json::json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": text}]}))
            .unwrap()
    }

    async fn post(
        relay: &RunningRelay,
        target: &str,
        body: Vec<u8>,
        extra: &[(&str, &str)],
    ) -> reqwest::Response {
        let mut request = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
            .post(format!("{}/v1/chat/completions", relay.url))
            .header("content-type", "application/json")
            .header("content-encoding", "zstd")
            .header(TARGET_HEADER, target)
            .body(body);
        for (k, v) in extra {
            request = request.header(*k, *v);
        }
        request.send().await.unwrap()
    }

    fn marker(response: &reqwest::Response) -> (Option<String>, Option<String>) {
        let get = |name| {
            response
                .headers()
                .get(name)
                .map(|v: &HeaderValue| v.to_str().unwrap().to_owned())
        };
        (get(ORIGIN_HEADER), get(ERROR_HEADER))
    }

    const OK_JSON: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-lingjing-relay-error: pre-forward;reason=overloaded\r\nx-lingjing-relay-origin: engine\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";

    #[tokio::test]
    async fn forwards_the_exact_body_and_marks_only_engine_answers() {
        let mut engine = fake_engine(Act::Reply(OK_JSON)).await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        let plain = chat_body();
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&plain, LEVEL).unwrap(),
            &[
                ("authorization", "Bearer k"),
                ("x-request-id", "rid-1"),
                (ORIGIN_HEADER, "engine"),
                ("x-lingjing-relay-other", "1"),
            ],
        )
        .await;
        assert_eq!(response.status(), 200);
        // The engine's own forged markers are dropped; exactly one origin marker is added.
        let origins: Vec<_> = response.headers().get_all(ORIGIN_HEADER).iter().collect();
        assert_eq!(origins, vec![HeaderValue::from_static("engine")]);
        assert!(response.headers().get(ERROR_HEADER).is_none());
        assert_eq!(response.bytes().await.unwrap().as_ref(), b"{}");
        let captured = engine.requests.recv().await.unwrap();
        assert_eq!(captured.body, plain, "engine gets the original bytes");
        let head = captured.head.to_ascii_lowercase();
        assert!(
            head.starts_with("post /v1/chat/completions http/1.1\r\n"),
            "{head}"
        );
        assert!(
            head.contains(&format!("content-length: {}\r\n", plain.len())),
            "{head}"
        );
        assert!(head.contains("authorization: bearer k\r\n"));
        assert!(head.contains("x-request-id: rid-1\r\n"));
        assert!(!head.contains("content-encoding"), "{head}");
        assert!(
            !head.contains("x-lingjing-relay"),
            "router-side markers never reach the engine: {head}"
        );
    }

    #[tokio::test]
    async fn refuses_targets_outside_the_allowlist_without_connecting() {
        let mut engine = fake_engine(Act::Reply(OK_JSON)).await;
        let mut cfg = test_config(engine.addr.port());
        cfg.allowed_target_cidrs = vec![Cidr::parse("127.0.0.0/30").unwrap()];
        let relay = start_relay(cfg).await;
        let body = compress(&chat_body(), LEVEL).unwrap();
        let port = engine.addr.port();
        for target in [
            format!("localhost:{port}"),
            format!("[::1]:{port}"),
            format!("127.0.0.1:{}", port.wrapping_add(1)),
            format!("127.0.0.9:{port}"),
            format!("127.0.0.1:{port}/x"),
            format!("http://127.0.0.1:{port}"),
            "127.0.0.1".to_string(),
        ] {
            let response = post(&relay, &target, body.clone(), &[]).await;
            assert_eq!(response.status(), 403, "{target}");
            assert_eq!(
                marker(&response),
                (None, Some("pre-forward;reason=target_rejected".into())),
                "{target}"
            );
        }
        // Two target headers are refused too.
        let response = post(
            &relay,
            &engine.addr.to_string(),
            body.clone(),
            &[(TARGET_HEADER, "127.0.0.1:1")],
        )
        .await;
        assert_eq!(response.status(), 403);
        // No target header at all.
        let response = reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", relay.url))
            .header("content-encoding", "zstd")
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(
            marker(&response).1.as_deref(),
            Some("pre-forward;reason=target_rejected")
        );
        assert!(
            engine.accepted.try_recv().is_err(),
            "no connection to any engine"
        );
    }

    #[tokio::test]
    async fn refuses_bad_frames_before_connecting() {
        let mut engine = fake_engine(Act::Reply(OK_JSON)).await;
        let mut cfg = test_config(engine.addr.port());
        cfg.max_decompressed_bytes = 1 << 20;
        cfg.max_compressed_bytes = 64 << 10;
        cfg.max_window_log = 20;
        let relay = start_relay(cfg).await;
        let target = engine.addr.to_string();
        let plain = chat_body();
        let mut no_size = zstd::bulk::Compressor::new(3).unwrap();
        no_size
            .set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
            .unwrap();
        no_size
            .set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true))
            .unwrap();
        let mut wide = zstd::bulk::Compressor::new(3).unwrap();
        wide.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true))
            .unwrap();
        wide.set_parameter(zstd::zstd_safe::CParameter::WindowLog(21))
            .unwrap();
        let wide_body: Vec<u8> = (0..3u32 << 19).map(|i| (i % 89) as u8).collect();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let random: Vec<u8> = (0..100_000)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 24) as u8
            })
            .collect();
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("not zstd", plain.clone()),
            ("no content size", no_size.compress(&plain).unwrap()),
            (
                "over max decompressed",
                compress(&vec![b'a'; 2 << 20], LEVEL).unwrap(),
            ),
            ("window over max", wide.compress(&wide_body).unwrap()),
            ("over max compressed", {
                let c = compress(&random, 1).unwrap();
                assert!(c.len() > 64 << 10);
                c
            }),
        ];
        for (name, body) in cases {
            let response = post(&relay, &target, body, &[]).await;
            assert_eq!(
                marker(&response),
                (None, Some("pre-forward;reason=decompress".into())),
                "{name}"
            );
        }
        let response = reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", relay.url))
            .header(TARGET_HEADER, target.as_str())
            .body(compress(&plain, LEVEL).unwrap())
            .send()
            .await
            .unwrap();
        assert_eq!(
            marker(&response).1.as_deref(),
            Some("pre-forward;reason=decompress"),
            "no content-encoding"
        );
        assert!(
            engine.accepted.try_recv().is_err(),
            "no connection to the engine"
        );
    }

    #[tokio::test]
    async fn does_not_follow_engine_redirects() {
        let mut elsewhere = fake_engine(Act::Reply(OK_JSON)).await;
        let location: &'static str = Box::leak(
            format!(
                "HTTP/1.1 307 Temporary Redirect\r\nlocation: http://{}/v1/chat/completions\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                elsewhere.addr
            )
            .into_boxed_str(),
        );
        let engine = fake_engine(Act::Reply(location.as_bytes())).await;
        let mut cfg = test_config(engine.addr.port());
        cfg.allowed_target_port = engine.addr.port();
        let relay = start_relay(cfg).await;
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        assert_eq!(
            response.status(),
            307,
            "the engine's answer, passed through"
        );
        assert_eq!(marker(&response).0.as_deref(), Some("engine"));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            elsewhere.accepted.try_recv().is_err(),
            "the redirect target was never contacted"
        );
    }

    #[tokio::test]
    async fn streams_each_chunk_as_it_arrives() {
        let engine = fake_engine(Act::Slow(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n6\r\ndata:1\r\n",
            b"6\r\ndata:2\r\n",
            b"0\r\n\r\n",
        ))
        .await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        let headers_at = Instant::now();
        let mut stream = response.bytes_stream();
        let first = stream.next().await.unwrap().unwrap();
        let first_at = headers_at.elapsed();
        assert_eq!(first.as_ref(), b"data:1");
        assert!(
            first_at < Duration::from_millis(250),
            "first chunk buffered for {first_at:?}"
        );
        let second = stream.next().await.unwrap().unwrap();
        assert_eq!(second.as_ref(), b"data:2");
        assert!(headers_at.elapsed() >= Duration::from_millis(350));
        assert!(stream.next().await.is_none());
    }

    async fn raw_request(
        relay: &RunningRelay,
        target: &str,
        body: &[u8],
        send: usize,
    ) -> TcpStream {
        let mut socket = TcpStream::connect(relay.addr).await.unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nhost: relay\r\ncontent-type: application/json\r\ncontent-encoding: zstd\r\n{TARGET_HEADER}: {target}\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        socket.write_all(head.as_bytes()).await.unwrap();
        socket.write_all(&body[..send]).await.unwrap();
        socket
    }

    async fn permits_back(relay: &RunningRelay) -> bool {
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            if relay.relay.permits.available_permits() == relay.relay.cfg.max_concurrency {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }

    #[tokio::test]
    async fn cancel_while_receiving_the_body_never_reaches_the_engine() {
        let mut engine = fake_engine(Act::Reply(OK_JSON)).await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        let body = compress(&chat_body(), LEVEL).unwrap();
        let socket = raw_request(&relay, &engine.addr.to_string(), &body, body.len() / 2).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            relay.relay.permits.available_permits(),
            relay.relay.cfg.max_concurrency - 1
        );
        drop(socket);
        assert!(permits_back(&relay).await, "the upload slot is freed");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            engine.accepted.try_recv().is_err(),
            "nothing was sent to the engine"
        );
    }

    #[tokio::test]
    async fn cancel_while_waiting_for_engine_headers_closes_the_engine_side() {
        let mut engine = fake_engine(Act::Hold).await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        let body = compress(&chat_body(), LEVEL).unwrap();
        let socket = raw_request(&relay, &engine.addr.to_string(), &body, body.len()).await;
        engine.requests.recv().await.unwrap();
        let dropped = Instant::now();
        drop(socket);
        let closed = tokio::time::timeout(Duration::from_millis(500), engine.closed.recv())
            .await
            .expect("engine connection closed within 500 ms")
            .unwrap();
        assert!(closed.duration_since(dropped) < Duration::from_millis(500));
        assert!(permits_back(&relay).await);
    }

    #[tokio::test]
    async fn cancel_mid_stream_closes_the_engine_side() {
        let mut engine = fake_engine(Act::StartThenHold(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n6\r\ndata:1\r\n",
        ))
        .await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        let mut stream = response.bytes_stream();
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"data:1");
        let dropped = Instant::now();
        drop(stream);
        let closed = tokio::time::timeout(Duration::from_millis(500), engine.closed.recv())
            .await
            .expect("engine connection closed within 500 ms")
            .unwrap();
        assert!(closed.duration_since(dropped) < Duration::from_millis(500));
    }

    async fn read_response_head(socket: &mut TcpStream, within: Duration) -> Option<String> {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        let deadline = Instant::now() + within;
        while !head.ends_with(b"\r\n\r\n") {
            let left = deadline.saturating_duration_since(Instant::now());
            match tokio::time::timeout(left, socket.read(&mut byte)).await {
                Ok(Ok(1)) => head.push(byte[0]),
                _ => return None,
            }
        }
        Some(String::from_utf8(head).unwrap().to_ascii_lowercase())
    }

    #[tokio::test]
    async fn pre_forward_answers_wait_for_the_whole_body() {
        let mut engine = fake_engine(Act::Reply(OK_JSON)).await;
        let mut cfg = test_config(engine.addr.port());
        cfg.max_concurrency = 1;
        let relay = start_relay(cfg).await;
        let _busy = relay.relay.permits.clone().try_acquire_owned().unwrap();
        let body = compress(&chat_body(), LEVEL).unwrap();
        let half = body.len() / 2;
        let mut socket = raw_request(&relay, &engine.addr.to_string(), &body, half).await;
        assert!(
            read_response_head(&mut socket, Duration::from_millis(300))
                .await
                .is_none(),
            "no answer while the body is still arriving"
        );
        socket.write_all(&body[half..]).await.unwrap();
        let head = read_response_head(&mut socket, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(head.starts_with("http/1.1 503"), "{head}");
        assert!(
            head.contains("x-lingjing-relay-error: pre-forward;reason=overloaded\r\n"),
            "{head}"
        );
        assert!(engine.accepted.try_recv().is_err());
    }

    #[tokio::test]
    async fn engine_failures_are_split_by_delivery() {
        // Nothing listens: no byte reached an engine.
        let refused = tokio::net::TcpSocket::new_v4().unwrap();
        refused.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let port = refused.local_addr().unwrap().port();
        let relay = start_relay(test_config(port)).await;
        let response = post(
            &relay,
            &format!("127.0.0.1:{port}"),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        assert_eq!(
            marker(&response),
            (None, Some("pre-forward;reason=engine_unreachable".into()))
        );

        // The engine took the request and hung up: it may have it.
        let mut engine = fake_engine(Act::Close).await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        assert_eq!(response.status(), 502);
        assert_eq!(
            marker(&response),
            (None, Some("post-forward;reason=upstream_error".into()))
        );
        assert!(engine.requests.recv().await.is_some());
    }

    #[tokio::test]
    async fn shutting_down_refuses_new_requests_and_fails_health() {
        let mut engine = fake_engine(Act::Reply(OK_JSON)).await;
        let relay = start_relay(test_config(engine.addr.port())).await;
        relay.relay.begin_shutdown();
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        assert_eq!(
            marker(&response),
            (None, Some("pre-forward;reason=shutting_down".into()))
        );
        let health = reqwest::get(format!("{}/healthz", relay.url))
            .await
            .unwrap();
        assert_eq!(health.status(), 503);
        assert!(engine.accepted.try_recv().is_err());
    }

    #[tokio::test]
    async fn graceful_shutdown_finishes_streams_and_closes_idle_connections() {
        let engine = fake_engine(Act::Slow(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n6\r\ndata:1\r\n",
            b"6\r\ndata:2\r\n",
            b"0\r\n\r\n",
        ))
        .await;
        let mut relay = start_relay(test_config(engine.addr.port())).await;
        // An idle keep-alive connection (answered health check).
        let mut idle = TcpStream::connect(relay.addr).await.unwrap();
        idle.write_all(b"GET /healthz HTTP/1.1\r\nhost: r\r\n\r\n")
            .await
            .unwrap();
        assert!(read_response_head(&mut idle, Duration::from_secs(1))
            .await
            .unwrap()
            .starts_with("http/1.1 200"));
        let mut rest = [0u8; 2];
        idle.read_exact(&mut rest).await.unwrap();
        // A stream in flight.
        let response = post(
            &relay,
            &engine.addr.to_string(),
            compress(&chat_body(), LEVEL).unwrap(),
            &[],
        )
        .await;
        let mut stream = response.bytes_stream();
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"data:1");
        relay.stop.take().unwrap().send(()).unwrap();
        // The idle connection is closed by the relay.
        let mut buf = [0u8; 1];
        let eof = tokio::time::timeout(Duration::from_secs(1), idle.read(&mut buf))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(eof, 0, "idle keep-alive connection closed");
        // New connections are refused.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            TcpStream::connect(relay.addr).await.is_err(),
            "listener closed"
        );
        // The in-flight stream completes.
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"data:2");
        assert!(stream.next().await.is_none());
        tokio::time::timeout(Duration::from_secs(2), relay.done)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[test]
    fn cidr_parsing_and_matching() {
        let cidr = Cidr::parse("10.233.64.0/18").unwrap();
        assert!(cidr.contains("10.233.64.1".parse().unwrap()));
        assert!(cidr.contains("10.233.127.255".parse().unwrap()));
        assert!(!cidr.contains("10.233.128.0".parse().unwrap()));
        assert!(Cidr::parse("0.0.0.0/0")
            .unwrap()
            .contains("1.2.3.4".parse().unwrap()));
        assert!(Cidr::parse("10.0.0.1/32")
            .unwrap()
            .contains("10.0.0.1".parse().unwrap()));
        for bad in ["10.0.0.0", "10.0.0.0/33", "::1/128", "host/8", "10.0.0.0/x"] {
            assert!(Cidr::parse(bad).is_err(), "{bad}");
        }
    }
}
