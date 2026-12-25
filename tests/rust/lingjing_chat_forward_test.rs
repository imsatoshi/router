#![cfg(all(feature = "cpu", feature = "ready"))]
use serde_json::{json, Value};
use vllm_router_rs::protocols::spec::ChatCompletionRequest;

#[test]
fn lingjing_chat_message_wire_roundtrip() {
    let sent = json!({"messages":[
        {"role":"assistant","content":null,"reasoning_content":"history","vendor_field":7},
        {"role":"user","vendor_field":{"x":1},"content":[
            {"type":"text","text":"before","cache_control":{"type":"ephemeral"}},
            {"type":"future_part","payload":[2,1]},
            {"type":"text","text":"after"}
        ]}
    ]});
    let typed: ChatCompletionRequest = serde_json::from_value(sent.clone()).unwrap();
    let observed: Value = serde_json::to_value(typed).unwrap();
    assert_eq!(observed["messages"], sent["messages"]);
}

#[test]
fn lingjing_chat_tool_wire_roundtrip() {
    let sent = json!({"messages":[{"role":"user","content":"hi"}],"tools":[
        {"type":"function","cache_control":{"type":"ephemeral"},"vendor_tool":[1,2],
         "function":{"name":"weather","parameters":{"type":"object"},"strict":true,
                     "vendor_function":{"version":2}}},
        {"type":"function","function":{"name":"clock","parameters":{},"strict":false}}
    ]});
    let typed: ChatCompletionRequest = serde_json::from_value(sent.clone()).unwrap();
    let observed = serde_json::to_value(typed).unwrap();
    assert_eq!(observed["tools"], sent["tools"]);
}
