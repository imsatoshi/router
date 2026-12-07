//! Connector evidence for one inference dispatch. No observation is not proof.
use parking_lot::Mutex;
use std::{future::Future, sync::Arc};

#[derive(Default)]
struct Connection {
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
                    state.lock().attempts += 1;
                }
                let result: Result<_, tower::BoxError> = future.await;
                if let Some(state) = &state {
                    state.lock().connected |= result.is_ok();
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
