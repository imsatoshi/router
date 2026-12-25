//! Connector evidence for one inference dispatch. No observation is not proof.
use axum::http::HeaderMap;
use parking_lot::Mutex;
use std::{
    error::Error,
    future::Future,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Connection {
    started: Option<Instant>,
    elapsed: Option<Duration>,
    attempts: u32,
    connected: bool,
    redirected: bool,
}

tokio::task_local! {
    static CONNECTION: Arc<Mutex<Connection>>;
}

pub(crate) fn observe_client(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    let redirect_policy = reqwest::redirect::Policy::default();
    builder
        .retry(reqwest::retry::never())
        .redirect(reqwest::redirect::Policy::custom(move |attempt| {
            let _ = CONNECTION.try_with(|state| state.lock().redirected = true);
            redirect_policy.redirect(attempt)
        }))
        .connector_layer(tower::util::MapFutureLayer::new(|future| {
            let state = CONNECTION.try_with(Arc::clone).ok();
            async move {
                if let Some(state) = &state {
                    let mut connection = state.lock();
                    connection.started = Some(Instant::now());
                    connection.elapsed = None;
                    connection.attempts += 1;
                }
                let result: Result<_, tower::BoxError> = future.await;
                if let Some(state) = &state {
                    let mut connection = state.lock();
                    connection.elapsed = connection.started.map(|time| time.elapsed());
                    connection.connected |= result.is_ok();
                }
                result
            }
        }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransportFailure {
    BeforeSend,
    DeliveryUnknown,
}

/// Structured timing and connector evidence for one dispatch. The body relay uses the same
/// wrapper as the direct path and marks its diagnostic record with `via=relay`.
pub(crate) struct Forward {
    connection: Arc<Mutex<Connection>>,
    request_id: String,
    worker: String,
    via: &'static str,
    attempt: u32,
    streaming: bool,
    start: Instant,
    send_started: Option<Instant>,
    headers_received: Option<Instant>,
    first_stream_chunk: Option<Instant>,
}

impl Forward {
    pub(crate) fn new(
        headers: Option<&HeaderMap>,
        worker: &str,
        attempt: u32,
        streaming: bool,
    ) -> Self {
        let request_id = headers
            .and_then(|headers| headers.get("x-request-id"))
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        Self {
            connection: Arc::new(Mutex::new(Connection::default())),
            request_id: request_id.to_owned(),
            worker: worker.to_owned(),
            via: "direct",
            attempt,
            streaming,
            start: Instant::now(),
            send_started: None,
            headers_received: None,
            first_stream_chunk: None,
        }
    }

    pub(crate) fn via_relay(mut self) -> Self {
        self.via = "relay";
        self
    }

    pub(crate) async fn send(
        &mut self,
        future: impl Future<Output = Result<reqwest::Response, reqwest::Error>>,
    ) -> Result<reqwest::Response, reqwest::Error> {
        self.send_started = Some(Instant::now());
        let result = CONNECTION.scope(self.connection.clone(), future).await;
        if result.is_ok() {
            self.headers_received = Some(Instant::now());
        }
        result
    }

    pub(crate) fn is_pre_send(&self, error: &reqwest::Error) -> bool {
        let connection = self.connection.lock();
        error.is_connect()
            && connection.attempts == 1
            && !connection.connected
            && !connection.redirected
    }

    pub(crate) fn first_stream_chunk(&mut self) {
        self.first_stream_chunk = Some(Instant::now());
    }

    pub(crate) fn log(&self, phase: &'static str, status: u16, error: Option<&reqwest::Error>) {
        if !tracing::enabled!(tracing::Level::INFO) {
            return;
        }
        let now = Instant::now();
        let connection = self.connection.lock();
        let build_ms = self
            .send_started
            .map(|time| time.duration_since(self.start).as_millis() as u64);
        let send_ms = self.send_started.map(|time| {
            self.headers_received
                .unwrap_or(now)
                .duration_since(time)
                .as_millis() as u64
        });
        let body_ms = self
            .headers_received
            .map(|time| now.duration_since(time).as_millis() as u64);
        let connect_ms = connection
            .elapsed
            .or_else(|| connection.started.map(|time| time.elapsed()));
        let pre_connect_ms = self
            .send_started
            .zip(connection.started)
            .map(|(send, connect)| connect.duration_since(send).as_millis() as u64);
        let first_stream_chunk_ms = self
            .headers_received
            .zip(self.first_stream_chunk)
            .map(|(headers, chunk)| chunk.duration_since(headers).as_millis() as u64);
        let error_chain = error.map(transport_sources);
        tracing::info!(
            request_id = ?self.request_id,
            worker = %self.worker,
            via = self.via,
            attempt = self.attempt,
            stream = self.streaming,
            phase,
            status,
            build_ms,
            pre_connect_ms,
            connect_attempts = connection.attempts,
            connect_ms = connect_ms.map(|duration| duration.as_millis() as u64),
            connect_completed = connection.elapsed.is_some(),
            connect_succeeded = connection.connected,
            redirected = connection.redirected,
            send_to_headers_or_error_ms = send_ms,
            response_body_ms = body_ms,
            first_stream_chunk_ms,
            elapsed_ms = now.duration_since(self.start).as_millis() as u64,
            error_connect = error.is_some_and(reqwest::Error::is_connect),
            error_timeout = error.is_some_and(reqwest::Error::is_timeout),
            error_request = error.is_some_and(reqwest::Error::is_request),
            error_body = error.is_some_and(reqwest::Error::is_body),
            error_decode = error.is_some_and(reqwest::Error::is_decode),
            error_chain = ?error_chain,
            "lingjing_worker_forward"
        );
    }
}

fn transport_sources(error: &reqwest::Error) -> Vec<String> {
    if error.is_builder() || error.is_redirect() {
        return Vec::new();
    }
    let mut chain = Vec::new();
    let mut source = error.source();
    while let Some(cause) = source {
        if chain.len() == 12 {
            break;
        }
        let message = cause.to_string();
        if message.contains("://") {
            chain.push("[source contains URL]".to_owned());
        } else {
            chain.push(message.chars().take(256).collect());
        }
        source = cause.source();
    }
    chain
}

pub(crate) async fn send(
    future: impl Future<Output = Result<reqwest::Response, reqwest::Error>>,
) -> Result<reqwest::Response, (reqwest::Error, TransportFailure)> {
    let state = Arc::new(Mutex::new(Connection::default()));
    CONNECTION
        .scope(state.clone(), future)
        .await
        .map_err(|error| {
            let connection = state.lock();
            let before_send = error.is_connect()
                && connection.attempts == 1
                && !connection.connected
                && !connection.redirected;
            let failure = if before_send {
                TransportFailure::BeforeSend
            } else {
                TransportFailure::DeliveryUnknown
            };
            tracing::info!(
                ?failure,
                connector_attempts = connection.attempts,
                connected = connection.connected,
                redirected = connection.redirected,
                timeout = error.is_timeout(),
                "lingjing_worker_forward"
            );
            (error, failure)
        })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn client() -> reqwest::Client {
        observe_client(reqwest::Client::builder().no_proxy())
            .timeout(Duration::from_millis(500))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn connector_refusal_is_proven_before_send() {
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        drop(socket);
        let result = send(client().post(url).body("test").send()).await;
        assert_eq!(result.unwrap_err().1, TransportFailure::BeforeSend);
    }

    #[tokio::test]
    async fn no_connector_observation_is_not_proof() {
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        drop(socket);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        assert_eq!(
            send(client.post(url).send()).await.unwrap_err().1,
            TransportFailure::DeliveryUnknown
        );
    }

    #[tokio::test]
    async fn after_send_disconnect_and_timeout_are_unknown() {
        for timeout in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let task = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut received = Vec::new();
                loop {
                    let mut chunk = [0; 256];
                    let n = socket.read(&mut chunk).await.unwrap();
                    assert!(n > 0);
                    received.extend_from_slice(&chunk[..n]);
                    if received.ends_with(b"\r\n\r\ntest") {
                        break;
                    }
                }
                if timeout {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                } else {
                    socket.shutdown().await.unwrap();
                }
            });
            let (error, failure) = send(client().post(url).body("test").send())
                .await
                .unwrap_err();
            assert_eq!(failure, TransportFailure::DeliveryUnknown);
            assert_eq!(error.is_timeout(), timeout);
            task.await.unwrap();
        }
    }
}
