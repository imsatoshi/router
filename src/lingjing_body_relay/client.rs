//! Router side of the body relay (lingjing 0018).
//!
//! The replica is chosen first, exactly as before; this module only decides how its body
//! travels. Every outcome maps onto one rule (B1):
//!
//! | router sees                                   | verdict        | action                        |
//! |-----------------------------------------------|----------------|-------------------------------|
//! | connection never established (`is_pre_send`)  | not delivered  | same replica, direct          |
//! | `x-lingjing-relay-error: pre-forward;...`     | not delivered  | same replica, direct          |
//! | `x-lingjing-relay-origin: engine`             | engine answer  | pass through                  |
//! | anything else                                 | unknown        | error, never replayed         |
//!
//! Relay failures never reach `record_outcome` (they say nothing about the replica), never
//! trigger 0013's switch to another replica, and never use the relay twice in one request.
//! Consequence by design: a real engine failure seen through the relay (post-forward) does not
//! count against the replica either; replica health stays with the health checker.

use super::{
    compress, is_ours, Mode, PreForward, ERROR_HEADER, LEVEL, ORIGIN_HEADER, TARGET_HEADER,
};
use crate::lingjing_forward::Forward;
use crate::otel_http::{self, ClientRequestOptions};
use crate::routers::header_utils;
use axum::http::{header, HeaderMap, HeaderValue};
use bytes::Bytes;
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::warn;

pub const ENV_URL: &str = "LINGJING_BODY_RELAY_URL";
pub const ENV_MODE: &str = "LINGJING_BODY_RELAY_MODE";
pub const ENV_MIN_BYTES: &str = "LINGJING_BODY_RELAY_MIN_BYTES";
pub const ENV_MAX_BYTES: &str = "LINGJING_BODY_RELAY_MAX_BYTES";

/// Unset `MIN_BYTES`: 1 MiB. The real threshold comes from shadow data (user decision).
pub const DEFAULT_MIN_BYTES: usize = 1 << 20;
/// Unset `MAX_BYTES`: the engine's request limit (32 MiB). Larger bodies go direct, unchanged.
pub const DEFAULT_MAX_BYTES: usize = 32 << 20;

// Router -> relay crosses the narrow link (README 0018 explains every number).
/// Allows one SYN retransmission (Linux initial retransmission timeout 1 s) before giving up on the relay.
const CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
/// Unacknowledged data older than this kills the connection. On the 30 Mbps link the oldest
/// segment is acked within RTT plus queueing (well under 1 s); 10 s is a wide margin.
#[cfg(target_os = "linux")]
const USER_TIMEOUT: Duration = Duration::from_secs(10);
/// Waiting for response headers has no unacked data, so only keepalive notices a dead relay:
/// probes from 5 s idle every 2 s, aborted by `USER_TIMEOUT` (about 11 s after the last ACK).
const KEEPALIVE_IDLE: Duration = Duration::from_secs(5);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(2);
/// Idle connections older than this are never reused. Nothing tells the router that a relay
/// whose node vanished is gone: its pooled connections look fine until keepalive gives up
/// (about 11 s), and a request sent on one is lost as delivery-unknown after `USER_TIMEOUT`.
/// A fresh connection to a vanished relay instead fails to connect and falls back directly,
/// so only connections used in the last 3 s can still turn into such a 500. A new connection
/// costs one round trip.
const POOL_IDLE: Duration = Duration::from_secs(3);
/// Consecutive relay failures that open the breaker, and how long it stays open.
const BREAKER_THRESHOLD: u32 = 3;
const BREAKER_OPEN: Duration = Duration::from_secs(30);
/// Compressed bodies above this share of the original go direct (images, already compressed).
const MAX_RATIO_PERCENT: usize = 90;

/// Response marker: this failure came from the relay, not from the replica.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RelayFailure;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub mode: Mode,
    /// `http://host:port`, no trailing slash.
    pub url: Option<String>,
    pub min_bytes: usize,
    pub max_bytes: usize,
}

impl Config {
    /// Anything unreadable means off: a typo must not route traffic through the relay.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let off = Config {
            mode: Mode::Off,
            url: None,
            min_bytes: DEFAULT_MIN_BYTES,
            max_bytes: DEFAULT_MAX_BYTES,
        };
        let mode = Mode::parse(ENV_MODE, get(ENV_MODE).as_deref());
        if mode == Mode::Off {
            return off;
        }
        let size = |name: &str, default: usize| -> Option<usize> {
            match get(name).map(|v| v.trim().to_owned()) {
                None => Some(default),
                Some(v) if v.is_empty() => Some(default),
                Some(v) => v.parse().ok().or_else(|| {
                    warn!("{name}={v} is not a byte count; body relay stays off");
                    None
                }),
            }
        };
        let (Some(min_bytes), Some(max_bytes)) = (
            size(ENV_MIN_BYTES, DEFAULT_MIN_BYTES),
            size(ENV_MAX_BYTES, DEFAULT_MAX_BYTES),
        ) else {
            return off;
        };
        if min_bytes > max_bytes {
            warn!(
                "{ENV_MIN_BYTES}={min_bytes} > {ENV_MAX_BYTES}={max_bytes}; body relay stays off"
            );
            return off;
        }
        let url = get(ENV_URL)
            .map(|u| u.trim().trim_end_matches('/').to_owned())
            .filter(|u| !u.is_empty());
        let url = match url {
            None => None,
            Some(u) => match url::Url::parse(&u) {
                Ok(p)
                    if p.scheme() == "http"
                        && p.host().is_some()
                        && p.path() == "/"
                        && p.query().is_none()
                        && p.username().is_empty() =>
                {
                    Some(u)
                }
                _ => {
                    warn!("{ENV_URL}={u} is not http://host:port; body relay stays off");
                    None
                }
            },
        };
        if mode == Mode::On && url.is_none() {
            warn!("{ENV_MODE}=on without a usable {ENV_URL}; body relay stays off");
            return off;
        }
        Config {
            mode,
            url,
            min_bytes,
            max_bytes,
        }
    }
}

fn mode_value(mode: Mode) -> f64 {
    match mode {
        Mode::Off => 0.0,
        Mode::Shadow => 1.0,
        Mode::On => 2.0,
    }
}

fn count(result: &'static str, reason: &'static str) {
    metrics::counter!("vllm_router_lingjing_body_relay_total", "result" => result, "reason" => reason)
        .increment(1);
}

fn wasted(result: &'static str, since: Instant) {
    metrics::histogram!(
        "vllm_router_lingjing_body_relay_fallback_wasted_duration_seconds",
        "result" => result
    )
    .record(since.elapsed().as_secs_f64());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admission {
    Closed,
    Probe,
    Open,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    Success,
    Failure,
    /// Says nothing about the relay (engine unreachable, engine failed after delivery).
    Neutral,
}

#[derive(Default)]
struct BreakerState {
    failures: u32,
    open_until: Option<Instant>,
    probing: bool,
}

/// Consecutive relay failures open it; while open every request goes direct; after the open
/// period exactly one request probes the relay.
pub(crate) struct Breaker {
    state: Mutex<BreakerState>,
    threshold: u32,
    open_for: Duration,
}

impl Default for Breaker {
    fn default() -> Self {
        Self::new(BREAKER_THRESHOLD, BREAKER_OPEN)
    }
}

impl Breaker {
    pub(crate) fn new(threshold: u32, open_for: Duration) -> Self {
        Self {
            state: Mutex::new(BreakerState::default()),
            threshold: threshold.max(1),
            open_for,
        }
    }

    pub(crate) fn admit(&self) -> Admission {
        let mut state = self.state.lock();
        match state.open_until {
            None => Admission::Closed,
            Some(until) if Instant::now() < until || state.probing => Admission::Open,
            Some(_) => {
                state.probing = true;
                Admission::Probe
            }
        }
    }

    pub(crate) fn record(&self, probe: bool, outcome: Outcome) {
        let mut state = self.state.lock();
        if probe {
            state.probing = false;
        }
        match outcome {
            Outcome::Success => {
                state.failures = 0;
                state.open_until = None;
            }
            Outcome::Failure => {
                state.failures = state.failures.saturating_add(1);
                if probe || state.failures >= self.threshold {
                    state.open_until = Some(Instant::now() + self.open_for);
                }
            }
            Outcome::Neutral => {}
        }
        let open = state.open_until.is_some();
        drop(state);
        metrics::gauge!("vllm_router_lingjing_body_relay_breaker_open").set(if open {
            1.0
        } else {
            0.0
        });
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn is_open(&self) -> bool {
        self.state.lock().open_until.is_some()
    }
}

/// One admission through the breaker. A probe that ends without an outcome (the client went
/// away) frees the probe slot without changing the breaker.
pub(crate) struct Ticket {
    breaker: Arc<Breaker>,
    probe: bool,
    done: bool,
}

impl Ticket {
    fn finish(mut self, outcome: Outcome) {
        self.done = true;
        self.breaker.record(self.probe, outcome);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if !self.done && self.probe {
            self.breaker.record(true, Outcome::Neutral);
        }
    }
}

pub(crate) struct Attempt {
    body: Bytes,
    compressed: Bytes,
    target: String,
    ticket: Ticket,
}

pub(crate) enum Plan {
    /// Serialization failed: leave the request to the unchanged `.json()` path.
    Untouched,
    /// Direct, reusing the serialized body (the same bytes `.json()` would send).
    Direct(Bytes),
    Relay(Box<Attempt>),
}

pub(crate) enum Sent {
    /// The engine answered through the relay; the origin marker is already removed.
    Engine {
        response: Box<reqwest::Response>,
        forward: Box<Forward>,
        sent_at: Instant,
    },
    /// Nothing reached the engine: send the same bytes directly to the same replica.
    Fallback(Bytes),
    /// Delivery unknown or failed after delivery: return an error, never replay.
    Failed(String),
}

pub struct RouterRelay {
    cfg: Config,
    client: reqwest::Client,
    breaker: Arc<Breaker>,
}

impl std::fmt::Debug for RouterRelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RouterRelay")
            .field("cfg", &self.cfg)
            .finish()
    }
}

impl RouterRelay {
    /// `None` unless `LINGJING_BODY_RELAY_MODE` is shadow / on and the rest is usable. The mode
    /// gauge is always published, so a router without 0018 shows up as a missing series.
    pub fn from_env(
        request_timeout: Duration,
        intra_node_data_parallel_size: usize,
    ) -> Option<Arc<Self>> {
        let mut cfg = Config::from_lookup(|name| std::env::var(name).ok());
        if cfg.mode != Mode::Off && intra_node_data_parallel_size > 1 {
            warn!("body relay does not cover intra-node data parallel; it stays off");
            cfg.mode = Mode::Off;
        }
        metrics::gauge!("vllm_router_lingjing_body_relay_breaker_open").set(0.0);
        let relay = match cfg.mode {
            Mode::Off => None,
            _ => match Self::new(cfg.clone(), request_timeout, Breaker::default()) {
                Ok(relay) => Some(Arc::new(relay)),
                Err(error) => {
                    warn!(%error, "body relay client could not be built; it stays off");
                    None
                }
            },
        };
        let mode = relay.as_ref().map_or(Mode::Off, |r| r.cfg.mode);
        metrics::gauge!("vllm_router_lingjing_body_relay_mode").set(mode_value(mode));
        if let Some(relay) = &relay {
            tracing::info!(?relay.cfg, "lingjing body relay enabled");
        }
        relay
    }

    pub(crate) fn new(
        cfg: Config,
        request_timeout: Duration,
        breaker: Breaker,
    ) -> Result<Self, reqwest::Error> {
        let builder = reqwest::Client::builder()
            .no_proxy()
            .http1_only()
            .pool_max_idle_per_host(64)
            .pool_idle_timeout(Some(POOL_IDLE))
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(request_timeout)
            .tcp_nodelay(true)
            .tcp_keepalive(Some(KEEPALIVE_IDLE))
            .tcp_keepalive_interval(KEEPALIVE_INTERVAL)
            .tcp_keepalive_retries(3u32);
        #[cfg(target_os = "linux")]
        let builder = builder.tcp_user_timeout(Some(USER_TIMEOUT));
        // The 0013 connector observation is what tells "never connected" apart from
        // "unknown"; redirects are never followed (set after it, so this policy wins).
        let client = crate::lingjing_forward::observe_client(builder)
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            cfg,
            client,
            breaker: Arc::new(breaker),
        })
    }

    #[cfg(all(test, feature = "cpu", feature = "ready"))]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn breaker(&self) -> &Breaker {
        &self.breaker
    }

    /// Decide how this body travels. The replica is already chosen.
    pub(crate) async fn plan<T: serde::Serialize>(&self, typed_req: &T, worker_url: &str) -> Plan {
        let Ok(body) = serde_json::to_vec(typed_req) else {
            return Plan::Untouched;
        };
        let body = Bytes::from(body);
        metrics::histogram!("vllm_router_lingjing_body_relay_original_bytes")
            .record(body.len() as f64);
        if self.cfg.mode == Mode::Off {
            count("off", "none");
            return Plan::Direct(body);
        }
        if body.len() < self.cfg.min_bytes {
            count("skip_small", "none");
            return Plan::Direct(body);
        }
        if body.len() > self.cfg.max_bytes {
            count("skip_large", "none");
            return Plan::Direct(body);
        }
        if self.cfg.mode == Mode::Shadow {
            let shadow = body.clone();
            tokio::task::spawn_blocking(move || match measure(&shadow) {
                Some(compressed) if fits(compressed, shadow.len()) => {
                    count("shadow", "would_relay")
                }
                Some(_) => count("shadow", "incompressible"),
                None => count("shadow", "error"),
            });
            return Plan::Direct(body);
        }
        let Some(target) = target_of(worker_url) else {
            count("skip_unsupported", "target");
            return Plan::Direct(body);
        };
        let probe = match self.breaker.admit() {
            Admission::Open => {
                count("breaker_open", "none");
                return Plan::Direct(body);
            }
            Admission::Probe => true,
            Admission::Closed => false,
        };
        let ticket = Ticket {
            breaker: self.breaker.clone(),
            probe,
            done: false,
        };
        let input = body.clone();
        let compressed = match tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            compress(&input, LEVEL).map(|c| (c, started.elapsed()))
        })
        .await
        {
            Ok(Ok((compressed, took))) => {
                metrics::histogram!("vllm_router_lingjing_body_relay_compress_duration_seconds")
                    .record(took.as_secs_f64());
                metrics::histogram!("vllm_router_lingjing_body_relay_compressed_bytes")
                    .record(compressed.len() as f64);
                compressed
            }
            _ => {
                count("skip_incompressible", "error");
                return Plan::Direct(body);
            }
        };
        if !fits(compressed.len(), body.len()) {
            count("skip_incompressible", "none");
            return Plan::Direct(body);
        }
        Plan::Relay(Box::new(Attempt {
            body,
            compressed: Bytes::from(compressed),
            target,
            ticket,
        }))
    }

    /// Send one attempt through the relay and classify what came back (B1).
    pub(crate) async fn send(
        &self,
        attempt: Attempt,
        headers: Option<&HeaderMap>,
        worker_url: &str,
        route: &str,
        is_stream: bool,
        timeout: Option<Duration>,
    ) -> Sent {
        let Attempt {
            body,
            compressed,
            target,
            ticket,
        } = attempt;
        let url = format!("{}{}", self.cfg.url.as_deref().unwrap_or_default(), route);
        let mut builder = self
            .client
            .post(&url)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_ENCODING, "zstd")
            .header(TARGET_HEADER, target.as_str())
            .body(compressed);
        if let Some(headers) = headers {
            for (name, value) in headers {
                if *name != header::CONTENT_TYPE
                    && *name != header::CONTENT_LENGTH
                    && *name != header::CONTENT_ENCODING
                    && !is_ours(name.as_str())
                    && !header_utils::TRACE_HEADER_NAMES
                        .iter()
                        .any(|&th| name.as_str().eq_ignore_ascii_case(th))
                {
                    builder = builder.header(name, value);
                }
            }
        }
        if let Some(timeout) = timeout {
            builder = builder.timeout(timeout);
        }
        let mut forward = Forward::new(headers, worker_url, 0, is_stream).via_relay();
        let sent_at = Instant::now();
        let send = otel_http::send_client_request(
            builder,
            headers,
            ClientRequestOptions {
                method: "POST",
                url: &url,
                route: Some(route),
                request_phase: Some("inference"),
            },
        );
        let result = forward.send(send).await;
        let mut response = match result {
            Ok(response) => response,
            Err(error) if forward.is_pre_send(&error) => {
                forward.log("connect", 0, Some(&error));
                count("fallback_connect", "none");
                wasted("fallback_connect", sent_at);
                ticket.finish(Outcome::Failure);
                return Sent::Fallback(body);
            }
            Err(error) => {
                forward.log("send_or_wait_headers", 0, Some(&error));
                let reason = if error.is_timeout() {
                    "timeout"
                } else {
                    "transport"
                };
                count("unknown", reason);
                wasted("unknown", sent_at);
                ticket.finish(Outcome::Failure);
                return Sent::Failed(format!(
                    "Request failed: body relay delivery unknown: {error}"
                ));
            }
        };
        let status = response.status().as_u16();
        match classify(response.headers()) {
            Verdict::Engine => {
                response.headers_mut().remove(ORIGIN_HEADER);
                count("relayed", "none");
                ticket.finish(Outcome::Success);
                Sent::Engine {
                    response: Box::new(response),
                    forward: Box::new(forward),
                    sent_at,
                }
            }
            Verdict::PreForward(reason) => {
                forward.log("relay_pre_forward", status, None);
                let label = reason.map_or("other", PreForward::as_str);
                count("fallback_pre_forward", label);
                wasted("fallback_pre_forward", sent_at);
                ticket.finish(if reason == Some(PreForward::EngineUnreachable) {
                    Outcome::Neutral
                } else {
                    Outcome::Failure
                });
                Sent::Fallback(body)
            }
            Verdict::PostForward => {
                forward.log("relay_post_forward", status, None);
                count("post_forward", "none");
                ticket.finish(Outcome::Neutral);
                Sent::Failed("Request failed: engine connection failed after the body relay forwarded the request".to_owned())
            }
            Verdict::Unknown(reason) => {
                forward.log("relay_unmarked", status, None);
                count("unknown", reason);
                wasted("unknown", sent_at);
                ticket.finish(Outcome::Failure);
                Sent::Failed(format!(
                    "Request failed: body relay answered {status} without a delivery marker"
                ))
            }
        }
    }
}

fn measure(body: &[u8]) -> Option<usize> {
    let started = Instant::now();
    let compressed = compress(body, LEVEL).ok()?;
    metrics::histogram!("vllm_router_lingjing_body_relay_compress_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    metrics::histogram!("vllm_router_lingjing_body_relay_compressed_bytes")
        .record(compressed.len() as f64);
    Some(compressed.len())
}

fn fits(compressed: usize, original: usize) -> bool {
    compressed.saturating_mul(100) <= original.saturating_mul(MAX_RATIO_PERCENT)
}

/// `<ipv4>:<port>` of a plain `http://a.b.c.d:port` worker; anything else is not relayed.
pub(crate) fn target_of(worker_url: &str) -> Option<String> {
    let url = url::Url::parse(worker_url).ok()?;
    if url.scheme() != "http"
        || !url.username().is_empty()
        || !(url.path().is_empty() || url.path() == "/")
        || url.query().is_some()
    {
        return None;
    }
    match url.host()? {
        url::Host::Ipv4(ip) => Some(format!("{ip}:{}", url.port_or_known_default()?)),
        _ => None,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Engine,
    PreForward(Option<PreForward>),
    PostForward,
    Unknown(&'static str),
}

/// Positive markers only: a response without exactly one recognised marker is unknown.
pub(crate) fn classify(headers: &HeaderMap) -> Verdict {
    let origin: Vec<&HeaderValue> = headers.get_all(ORIGIN_HEADER).iter().collect();
    let error: Vec<&HeaderValue> = headers.get_all(ERROR_HEADER).iter().collect();
    match (origin.as_slice(), error.as_slice()) {
        ([origin], []) if origin.as_bytes() == b"engine" => Verdict::Engine,
        ([], [error]) => {
            let Ok(error) = error.to_str() else {
                return Verdict::Unknown("bad_marker");
            };
            let (kind, reason) = error.split_once(';').unwrap_or((error, ""));
            let reason = reason.trim().strip_prefix("reason=").unwrap_or("");
            match kind.trim() {
                "pre-forward" => Verdict::PreForward(PreForward::parse(reason)),
                "post-forward" => Verdict::PostForward,
                _ => Verdict::Unknown("bad_marker"),
            }
        }
        ([], []) => Verdict::Unknown("no_marker"),
        _ => Verdict::Unknown("bad_marker"),
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    #[test]
    fn config_is_off_unless_every_value_is_usable() {
        let url = (ENV_URL, "http://relay.tokvyr.svc:8080");
        assert_eq!(Config::from_lookup(lookup(&[])).mode, Mode::Off);
        assert_eq!(Config::from_lookup(lookup(&[url])).mode, Mode::Off);
        let on = Config::from_lookup(lookup(&[url, (ENV_MODE, "on")]));
        assert_eq!(on.mode, Mode::On);
        assert_eq!(on.url.as_deref(), Some("http://relay.tokvyr.svc:8080"));
        assert_eq!(
            (on.min_bytes, on.max_bytes),
            (DEFAULT_MIN_BYTES, DEFAULT_MAX_BYTES)
        );
        // The value volcano renders on ty, verbatim (fully qualified, trailing dot).
        let ty = "http://vllm-router-relay.tokvyr.svc.cluster.local.:8080";
        let on = Config::from_lookup(lookup(&[(ENV_URL, ty), (ENV_MODE, "on")]));
        assert_eq!((on.mode, on.url.as_deref()), (Mode::On, Some(ty)));
        let sized = Config::from_lookup(lookup(&[
            (ENV_URL, "http://10.0.0.1:8080/"),
            (ENV_MODE, "shadow"),
            (ENV_MIN_BYTES, "65536"),
            (ENV_MAX_BYTES, "1048576"),
        ]));
        assert_eq!(sized.mode, Mode::Shadow);
        assert_eq!(sized.url.as_deref(), Some("http://10.0.0.1:8080"));
        assert_eq!((sized.min_bytes, sized.max_bytes), (65536, 1048576));
        // Shadow never contacts the relay, so it does not need a URL.
        assert_eq!(
            Config::from_lookup(lookup(&[(ENV_MODE, "shadow")])).mode,
            Mode::Shadow
        );
        for bad in [
            vec![(ENV_MODE, "on")],
            vec![url, (ENV_MODE, "yes please")],
            vec![(ENV_URL, "https://relay:8080"), (ENV_MODE, "on")],
            vec![(ENV_URL, "http://relay:8080/v1"), (ENV_MODE, "on")],
            vec![(ENV_URL, "relay:8080"), (ENV_MODE, "on")],
            vec![url, (ENV_MODE, "on"), (ENV_MIN_BYTES, "1MiB")],
            vec![url, (ENV_MODE, "on"), (ENV_MAX_BYTES, "-1")],
            vec![
                url,
                (ENV_MODE, "on"),
                (ENV_MIN_BYTES, "2"),
                (ENV_MAX_BYTES, "1"),
            ],
        ] {
            assert_eq!(Config::from_lookup(lookup(&bad)).mode, Mode::Off, "{bad:?}");
        }
    }

    #[test]
    fn only_plain_ipv4_workers_have_a_target() {
        assert_eq!(
            target_of("http://10.233.1.2:8000").as_deref(),
            Some("10.233.1.2:8000")
        );
        assert_eq!(
            target_of("http://10.233.1.2").as_deref(),
            Some("10.233.1.2:80")
        );
        for url in [
            "http://engine.svc:8000",
            "http://[::1]:8000",
            "https://10.0.0.1:8000",
            "http://10.0.0.1:8000@1",
            "http://u@10.0.0.1:8000",
            "http://10.0.0.1:8000/x",
            "grpc://10.0.0.1:8000",
        ] {
            assert_eq!(target_of(url), None, "{url}");
        }
    }

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(*k, HeaderValue::from_static(v));
        }
        h
    }

    #[test]
    fn classification_needs_one_positive_marker() {
        assert_eq!(
            classify(&headers(&[(ORIGIN_HEADER, "engine")])),
            Verdict::Engine
        );
        assert_eq!(
            classify(&headers(&[(ERROR_HEADER, "pre-forward;reason=overloaded")])),
            Verdict::PreForward(Some(PreForward::Overloaded))
        );
        assert_eq!(
            classify(&headers(&[(ERROR_HEADER, "pre-forward;reason=martian")])),
            Verdict::PreForward(None)
        );
        assert_eq!(
            classify(&headers(&[(
                ERROR_HEADER,
                "post-forward;reason=upstream_error"
            )])),
            Verdict::PostForward
        );
        assert_eq!(classify(&headers(&[])), Verdict::Unknown("no_marker"));
        for bad in [
            vec![(ORIGIN_HEADER, "Engine")],
            vec![(ORIGIN_HEADER, "engine"), (ORIGIN_HEADER, "engine")],
            vec![
                (ORIGIN_HEADER, "engine"),
                (ERROR_HEADER, "pre-forward;reason=overloaded"),
            ],
            vec![
                (ERROR_HEADER, "pre-forward;reason=overloaded"),
                (ERROR_HEADER, "pre-forward;reason=overloaded"),
            ],
            vec![(ERROR_HEADER, "forward-ish")],
        ] {
            assert_eq!(
                classify(&headers(&bad)),
                Verdict::Unknown("bad_marker"),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn breaker_opens_after_consecutive_failures_and_probes_once() {
        let breaker = Breaker::new(3, Duration::from_millis(100));
        for _ in 0..2 {
            assert_eq!(breaker.admit(), Admission::Closed);
            breaker.record(false, Outcome::Failure);
        }
        // A success resets the run.
        breaker.record(false, Outcome::Success);
        for _ in 0..2 {
            breaker.record(false, Outcome::Failure);
        }
        assert_eq!(breaker.admit(), Admission::Closed);
        // Neutral outcomes neither count nor reset.
        breaker.record(false, Outcome::Neutral);
        assert_eq!(breaker.admit(), Admission::Closed);
        breaker.record(false, Outcome::Failure);
        assert_eq!(breaker.admit(), Admission::Open);
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(breaker.admit(), Admission::Probe);
        assert_eq!(breaker.admit(), Admission::Open, "one probe at a time");
        breaker.record(true, Outcome::Failure);
        assert_eq!(breaker.admit(), Admission::Open, "a failed probe reopens");
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(breaker.admit(), Admission::Probe);
        breaker.record(true, Outcome::Neutral);
        assert_eq!(
            breaker.admit(),
            Admission::Probe,
            "a neutral probe frees the slot"
        );
        breaker.record(true, Outcome::Success);
        assert_eq!(breaker.admit(), Admission::Closed);
        assert!(!breaker.is_open());
    }

    #[test]
    fn dropped_probe_frees_the_slot() {
        let breaker = Arc::new(Breaker::new(1, Duration::from_millis(1)));
        breaker.record(false, Outcome::Failure);
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(breaker.admit(), Admission::Probe);
        drop(Ticket {
            breaker: breaker.clone(),
            probe: true,
            done: false,
        });
        assert_eq!(breaker.admit(), Admission::Probe);
    }

    #[test]
    fn ratio_gate_is_ninety_percent() {
        assert!(fits(90, 100));
        assert!(!fits(91, 100));
    }
}
