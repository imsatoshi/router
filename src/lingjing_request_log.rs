use std::pin::Pin;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex, OnceLock,
};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::{
    body::{Body, Bytes},
    extract::Request,
    middleware::Next,
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};

use crate::middleware::RequestId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Errors,
    All,
}

static CONFIG: OnceLock<(Mode, Duration)> = OnceLock::new();

#[derive(Default)]
struct Dispatch {
    worker: String,
    prefill: String,
    decode: String,
    pd_uuid: String,
    policy: &'static str,
    result: &'static str,
    attempt: u32,
}

tokio::task_local! {
    static DISPATCH: Arc<Mutex<Dispatch>>;
}

fn update(f: impl FnOnce(&mut Dispatch)) {
    let _ = DISPATCH.try_with(|dispatch| f(&mut dispatch.lock().unwrap()));
}

pub(crate) fn begin_attempt(attempt: u32) {
    update(|dispatch| {
        *dispatch = Dispatch {
            attempt,
            ..Dispatch::default()
        };
    });
}

pub(crate) fn worker(url: &str, policy: &'static str) {
    update(|dispatch| {
        dispatch.worker = url.to_owned();
        dispatch.policy = policy;
        if dispatch.result.is_empty() {
            dispatch.result = "selected";
        }
    });
}

pub(crate) fn policy_result(result: &'static str) {
    update(|dispatch| dispatch.result = result);
}

pub(crate) fn pd(prefill: &str, decode: &str, uuid: &str) {
    update(|dispatch| {
        dispatch.prefill = prefill.to_owned();
        dispatch.decode = decode.to_owned();
        dispatch.pd_uuid = uuid.to_owned();
        if dispatch.result.is_empty() {
            dispatch.result = "selected_pair";
        }
    });
}

// The observer does not alter framing, including exact lengths and trailers.
struct ObservedBody<F> {
    body: Body,
    observe: F,
}

impl<F: FnMut(&Frame<Bytes>) + Unpin> HttpBody for ObservedBody<F> {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        let frame = Pin::new(&mut this.body).poll_frame(cx);
        if let Poll::Ready(Some(Ok(ref frame))) = frame {
            (this.observe)(frame);
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

struct Completion {
    request_id: String,
    session_hash: String,
    status: u16,
    start: Instant,
    response_headers: Option<Duration>,
    first_packet: Option<Duration>,
    mode: Mode,
    slow: Duration,
    bytes: Arc<AtomicU64>,
    dispatch: Arc<Mutex<Dispatch>>,
}

impl Completion {
    fn observe(&mut self, frame: &Frame<Bytes>) {
        if self.first_packet.is_none() && frame.data_ref().is_some_and(|data| !data.is_empty()) {
            self.first_packet = Some(self.start.elapsed());
        }
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        let first_packet = self
            .first_packet
            .or(self.response_headers)
            .unwrap_or(elapsed);
        if self.mode == Mode::Errors
            && (200..300).contains(&self.status)
            && first_packet < self.slow
        {
            return;
        }
        let dispatch = self.dispatch.lock().unwrap();
        tracing::info!(
            request_id = ?self.request_id,
            session_hash = %self.session_hash,
            worker = %dispatch.worker,
            policy = dispatch.policy,
            policy_result = dispatch.result,
            router_retries = dispatch.attempt,
            status = self.status,
            elapsed_ms = elapsed.as_millis() as u64,
            first_packet_ms = first_packet.as_millis() as u64,
            body_bytes = self.bytes.load(Ordering::Relaxed),
            pd_uuid = %dispatch.pd_uuid,
            prefill = %dispatch.prefill,
            decode = %dispatch.decode,
            "lingjing_proxy_request"
        );
    }
}

pub(crate) async fn log_request(req: Request, next: Next) -> Response {
    let &(mode, slow) = CONFIG.get_or_init(|| {
        let mode = match std::env::var("LINGJING_ROUTER_REQUEST_LOG").as_deref() {
            Ok("off") => Mode::Off,
            Ok("errors") => Mode::Errors,
            _ => Mode::All,
        };
        let slow_ms = std::env::var("LINGJING_ROUTER_REQUEST_LOG_SLOW_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(5_000);
        let slow = Duration::from_millis(slow_ms);
        tracing::info!(?mode, slow_ms, "lingjing request log configuration");
        (mode, slow)
    });
    if mode == Mode::Off || !tracing::enabled!(tracing::Level::INFO) {
        return next.run(req).await;
    }

    let request_id = req
        .extensions()
        .get::<RequestId>()
        .map(|id| id.0.clone())
        .unwrap_or_default();
    let session_hash = req
        .headers()
        .get("x-session-id")
        .and_then(|header| header.to_str().ok())
        .filter(|value| value.len() == 16 && value.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|value| value[..8].to_owned())
        .unwrap_or_default();
    let bytes = Arc::new(AtomicU64::new(0));
    let dispatch = Arc::new(Mutex::new(Dispatch::default()));
    let mut completion = Completion {
        request_id,
        session_hash,
        status: 499,
        start: Instant::now(),
        response_headers: None,
        first_packet: None,
        mode,
        slow,
        bytes: bytes.clone(),
        dispatch: dispatch.clone(),
    };

    let (parts, body) = req.into_parts();
    let body = ObservedBody {
        body,
        observe: move |frame: &Frame<Bytes>| {
            if let Some(data) = frame.data_ref() {
                bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
            }
        },
    };
    let response = DISPATCH
        .scope(
            dispatch,
            next.run(Request::from_parts(parts, Body::new(body))),
        )
        .await;

    let (parts, body) = response.into_parts();
    completion.status = parts.status.as_u16();
    completion.response_headers = Some(completion.start.elapsed());
    // Keep the guard attached until the response body is sent or dropped.
    let body = ObservedBody {
        body,
        observe: move |frame: &Frame<Bytes>| completion.observe(frame),
    };
    Response::from_parts(parts, Body::new(body))
}
