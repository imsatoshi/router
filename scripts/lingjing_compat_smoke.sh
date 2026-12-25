#!/usr/bin/env bash
set -euo pipefail

# Start the router with the ty 12-25 launch shape and assert each rendered
# LINGJING_* setting appears in the component's parsed configuration log.
# This is a local compatibility smoke test. It does not contact Kubernetes or
# a worker and it never mutates a cluster.

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${VLLM_ROUTER_BIN:-"$ROOT/target/debug/vllm-router"}
RELAY_BIN=${VLLM_ROUTER_RELAY_BIN:-"$ROOT/target/debug/vllm-router-relay"}
if [[ ! -x "$BIN" ]]; then
  cargo build --locked --features cpu,ready --bin vllm-router --manifest-path "$ROOT/Cargo.toml"
fi
if [[ ! -x "$RELAY_BIN" ]]; then
  cargo build --locked --features cpu,ready --bin vllm-router-relay --manifest-path "$ROOT/Cargo.toml"
fi

read -r ROUTER_PORT PROM_PORT RELAY_PORT RELAY_METRICS_PORT < <(python3 - <<'PY'
import socket
ports = []
for _ in range(4):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    s.close()
print(*ports)
PY
)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/lingjing-compat.XXXXXX")
LOG="$TMP/router.log"
RELAY_LOG="$TMP/relay.log"
PID=""
RELAY_PID=""
cleanup() {
  if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
  fi
  if [[ -n "$RELAY_PID" ]] && kill -0 "$RELAY_PID" 2>/dev/null; then
    kill "$RELAY_PID" 2>/dev/null || true
    wait "$RELAY_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP"
}
trap cleanup EXIT

export NO_COLOR=1
export RUST_LOG=info
export LINGJING_KEEP_HIT_ON_IMBALANCE=on
export LINGJING_LOAD_AVOID_SATURATED=1
export LINGJING_LOAD_INTERVAL_MS=2000
export LINGJING_MAX_NUM_SEQS=48
export LINGJING_ROUTER_PEERS=127.0.0.1
export LINGJING_ROUTER_SELF_IP=127.0.0.2
export LINGJING_ROUTER_PEER_PORT="$ROUTER_PORT"
export LINGJING_ROUTER_REQUEST_LOG=errors
export LINGJING_ROUTER_REQUEST_LOG_SLOW_MS=5000
export LINGJING_SAT_WAITING=8
export LINGJING_UNCACHED_MODE=off
export LINGJING_BODY_RELAY_MODE=on
export LINGJING_BODY_RELAY_URL=http://127.0.0.1:9
export LINGJING_BODY_RELAY_MIN_BYTES=1048576
export LINGJING_BODY_RELAY_MAX_BYTES=33554432
export LINGJING_WARMUP_MODE=on
export LINGJING_WARMUP_SECS=600
export LINGJING_WARMUP_MAX_BODY_BYTES=1048576
export LINGJING_EVICT_KEEP_AFFINITY=on
export LINGJING_SESSION_EXACT_MATCH=on
export LINGJING_ROUTE_QUALITY=on

"$BIN" \
  --host 127.0.0.1 --port "$ROUTER_PORT" --policy cache_aware \
  --service-discovery --service-discovery-namespace org-7 \
  --selector inference-service-name=inf-385 leaderworkerset.sigs.k8s.io/worker-index=0 \
  --service-discovery-port 8000 \
  --worker-startup-timeout-secs 1 --worker-startup-check-interval 1 \
  --request-timeout-secs 1800 --retry-max-retries 1 --cache-threshold 0.3 \
  --balance-abs-threshold 8 --balance-rel-threshold 1.2 \
  --health-check-interval-secs 15 --health-failure-threshold 2 \
  --prometheus-host 127.0.0.1 --prometheus-port "$PROM_PORT" \
  --max-tree-size 33554432 --log-level info >"$LOG" 2>&1 &
PID=$!

"$RELAY_BIN" \
  --host 127.0.0.1 --port "$RELAY_PORT" --metrics-port "$RELAY_METRICS_PORT" \
  --allowed-target-cidr 10.233.64.0/18 --allowed-target-port 8000 \
  --max-compressed-bytes 33554432 --max-decompressed-bytes 33554432 \
  --max-window-log 25 --max-concurrency 8 >"$RELAY_LOG" 2>&1 &
RELAY_PID=$!

for _ in $(seq 1 100); do
  if curl --noproxy '*' -fsS "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    cat "$LOG"
    echo "router exited before becoming reachable" >&2
    exit 1
  fi
  sleep 0.1
done
for _ in $(seq 1 100); do
  if curl --noproxy '*' -fsS "http://127.0.0.1:$RELAY_PORT/healthz" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$RELAY_PID" 2>/dev/null; then
    cat "$RELAY_LOG"
    echo "relay exited before becoming reachable" >&2
    exit 1
  fi
  sleep 0.1
done
curl --noproxy '*' -sS -X POST -H content-type:application/json \
  --data '{"model":"m","messages":[]}' \
  "http://127.0.0.1:$ROUTER_PORT/v1/chat/completions" >/dev/null || true

CLEAN="$TMP/router.clean.log"
sed $'s/\033\\[[0-9;]*m//g' "$LOG" >"$CLEAN"
RELAY_CLEAN="$TMP/relay.clean.log"
sed $'s/\033\\[[0-9;]*m//g' "$RELAY_LOG" >"$RELAY_CLEAN"

grep -Eq 'lingjing load sampler started.*interval_ms: 2000.*sat_waiting: 8.*max_num_seqs: 48' "$CLEAN"
grep -Eq 'lingjing session affinity features enabled.*warmup_mode: On.*keep_hit: On.*keep_affinity: On.*exact_session: On.*route_quality: On' "$CLEAN"
grep -Eq 'lingjing uncached configuration.*mode: Off' "$CLEAN"
grep -Eq 'lingjing affinity sync: peers=127\.0\.0\.1 port=' "$CLEAN"
grep -Eq 'lingjing body relay enabled.*mode: On.*min_bytes: 1048576.*max_bytes: 33554432' "$CLEAN"
grep -Eq 'lingjing request log configuration.*mode=Errors.*slow_ms=5000' "$CLEAN"
grep -Eq 'body relay listening.*metrics_port=[0-9]+.*allowed_target_port=8000.*cidrs=1.*max_compressed_bytes=33554432.*max_decompressed_bytes=33554432.*max_window_log=25.*max_concurrency=8' "$RELAY_CLEAN"

echo "compatibility smoke passed"
