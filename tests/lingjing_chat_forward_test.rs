//! Exercise the public Axum endpoint and inspect the JSON read by an HTTP worker.
mod common;

use axum::{
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use vllm_router_rs::{
    config::{RouterConfig, RoutingMode},
    protocols::spec::{ChatCompletionRequest, GenerationRequest},
    routers::RouterFactory,
};

async fn serve(app: Router) -> String {
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = socket.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
    format!("http://{address}")
}

fn mixed_messages() -> Value {
    json!([
        {"role":"assistant", "content":null, "reasoning_content":"history", "vendor_field":7},
        {"role":"user", "vendor_field":{"x":1}, "content":[
            {"type":"text","text":"before", "cache_control":{"type":"ephemeral"}},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}},
            {"type":"text","text":"after"},
            {"type":"input_audio","input_audio":{"format":"wav","data":"AAAA"}},
            {"type":"file","file":{"file_id":"file-1"}},
            {"type":"future_part","text":"opaque","payload":[2,1]}
        ]}
    ])
}

#[test]
fn routing_keeps_only_text_from_mixed_parts() {
    let request: ChatCompletionRequest =
        serde_json::from_value(json!({"messages":mixed_messages()})).unwrap();
    assert_eq!(
        request.extract_text_for_routing(),
        "user:before\nuser:after"
    );
    assert_eq!(
        request.extract_text_for_program_scheduling(),
        "user:before\nuser:after"
    );
}

async fn recording_router() -> (reqwest::Client, String, mpsc::Receiver<Value>) {
    let (send, received) = mpsc::channel(2);
    let worker = serve(
        Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/models", get(|| async { Json(json!({"data":[]})) }))
            .route(
                "/v1/chat/completions",
                post(move |Json(body): Json<Value>| {
                    let send = send.clone();
                    async move {
                        let streaming = body["stream"].as_bool() == Some(true);
                        send.send(body).await.unwrap();
                        if streaming {
                            ([("content-type", "text/event-stream")], "data: [DONE]\n\n")
                        } else {
                            ([("content-type", "application/json")], "{}")
                        }
                    }
                }),
            ),
    )
    .await;
    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![worker],
        },
        worker_startup_timeout_secs: 5,
        worker_startup_check_interval_secs: 1,
        request_timeout_secs: 10,
        ..RouterConfig::default()
    };
    let router = RouterFactory::create_router(&common::create_test_context(config.clone()))
        .await
        .unwrap();
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = serve(common::test_app::create_test_app(
        router.into(),
        client.clone(),
        &config,
    ))
    .await;
    (client, format!("{base}/v1/chat/completions"), received)
}

#[tokio::test]
async fn worker_receives_original_chat_messages() {
    let (client, url, mut received) = recording_router().await;
    for stream in [true, false] {
        let mut sent = json!({"model":"m", "messages":mixed_messages(), "stream":stream,
            "thinking":{"type":"enabled"}, "chat_template_kwargs":{"enable_thinking":true}, "reasoning_effort":"high"});
        if stream {
            sent["stream_options"] = json!({"include_usage":true, "include_obfuscation":false});
        }
        let reply = client.post(&url).json(&sent).send().await.unwrap();
        assert_eq!(reply.status(), 200);
        reply.bytes().await.unwrap();
        let observed = received
            .try_recv()
            .expect("worker received the chat request");
        for (field, value) in sent.as_object().unwrap() {
            assert_eq!(&observed[field], value, "worker field {field}");
        }
    }
}

#[tokio::test]
async fn worker_receives_original_tools() {
    let (client, url, mut received) = recording_router().await;
    let plain = json!([
        {"type": "function", "function": {
            "name": "weather", "description": "Look up the weather",
            "parameters": {"type": "object", "properties": {
                "location": {"type": "object", "properties": {"city": {"type": "string"}}}
            }}
        }},
        {"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}
    ]);
    let mut extended = plain.clone();
    extended[0]["cache_control"] = json!({"type": "ephemeral"});
    extended[0]["vendor_tool"] = json!(["one", "two"]);
    extended[0]["function"]["strict"] = json!(true);
    extended[0]["function"]["vendor_function"] = json!({"version": 2});
    extended[1]["function"]["strict"] = json!(false);

    for stream in [false, true] {
        for tools in [&plain, &extended] {
            let sent = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                "tools": tools, "stream": stream});
            let reply = client.post(&url).json(&sent).send().await.unwrap();
            assert_eq!(reply.status(), 200);
            reply.bytes().await.unwrap();
            let observed = received.try_recv().expect("worker received tools");
            assert_eq!(&observed["tools"], tools, "worker tools (stream={stream})");
        }
    }
}
