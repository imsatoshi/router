# PR #4 rework acceptance record

Branch `port/v0.1.18.1-kvaware` keeps the local 0001–0018 patch set. The table records the
current implementation and the evidence used for each item.

| Patch | Status | Current hunk or replacement | Evidence |
| --- | --- | --- | --- |
| 0001 | 已移植 | `src/policies/cache_aware.rs:245-275,623-645` adds tree-size to the low-load tie key. | `low_match_load_ties_use_tree_size_before_random_tie_break` |
| 0002 | 已移植 | `src/lingjing_affinity.rs` adds peer resolution, self-IP filtering, startup snapshot, 100 ms batching and journal. `src/server.rs` exposes the snapshot and apply endpoints. | `lingjing_affinity::tests`, `two_router_instances_exchange_affinity_over_http` |
| 0003 | 由上游 #470 语义取代并保留回归测试 | Upstream commit `7743f0e` supplies the bounded SSE forwarder. `src/routers/http/router.rs:12070-12154` retains the `tx.closed()` cancellation behavior for an idle upstream stream. | `test_stalled_stream_disconnect_before_tracked_0003`, `test_stalled_stream_disconnect_between_tracked_0003` |
| 0004 | 已移植 | `src/routers/http/router.rs:135-252` keeps one `RequestLoadGuard` across dispatch, response streaming and drop, while the forwarding path preserves the original bytes and headers. | `relay_attempt_and_fallback_share_one_load_reservation`, request forwarding unit coverage |
| 0005 | 已移植 | `src/core/worker_registry.rs:521-540` resets drift only when the fleet is near idle, preserving active reservations. | `drift_reset_spares_busy_workers_and_clears_near_idle_drift`, non-2xx stream release tests |
| 0006 | 已移植 | Current KV-aware admission and load accounting remain in the branch. | KV-aware library suite |
| 0007 | 已移植 | Current router and relay configuration wiring remains in the branch. | compatibility smoke and relay suite |
| 0008 | 已移植 | `src/lingjing_warmup.rs`, `src/policies/cache_aware.rs` and `src/server.rs` implement all warmup, keep-hit, eviction-affinity, exact-session, route-quality and load switches. Defaults are off. | `slow_start_and_kept_affinity_over_real_http`, warmup unit suite, compatibility smoke |
| 0009 | 已移植 | `src/lingjing_uncached.rs` implements all `LINGJING_UNCACHED_*` settings, reservations, first-chunk release, timeout release and peer snapshots. Defaults are off. | `a_charge_ends_at_the_first_chunk_or_when_the_client_leaves`, uncached unit suite |
| 0010 | 由上游 #382 语义取代并保留回归测试 | Backport commit `102b395` carries upstream `202713e`. The current implementation reconciles Prefill cached-token usage in `src/routers/http/vllm_pd_router.rs:408-510` and preserves the response dialects. | `reconciled_dual_dialect_json_observes_the_rewritten_field`, `finalizer_reconciles_identity_encoded_responses`, `finalizer_reconciles_usage_accounting_edge_cases_for_json_and_sse` |
| 0011 | 已移植 | Existing router lifecycle and metrics changes remain intact. | focused router and metrics suites |
| 0012 | 已移植 | Existing connector and admission changes remain intact. | connector and admission suites |
| 0013 | 已移植 | Existing cache-aware and KV-aware selection changes remain intact. | cache-aware and KV-aware suites |
| 0014 | 已移植 | Existing service discovery and worker lifecycle changes remain intact. | worker registry and discovery suites |
| 0015 | 已移植 | Existing request log and load sampler configuration remains intact. | compatibility smoke |
| 0016 | 已移植 | Existing configuration and metric registration remains intact. | compatibility smoke and metrics suites |
| 0017 | 已移植 | `src/routers/http/pd_router.rs:2437-2510` retains discovered PD ranks in role affinity policy trees, including the platform-deploy `312e8f11` behavior. | `discovered_pd_prefixes_stick_to_separate_prefill_ranks`, role-policy tests |
| 0018 | 已移植 | `src/lingjing_body_relay` and router integration restore the relay route behavior. The test-only `fn breaker` accessor is at `src/lingjing_body_relay/client.rs:385`. | 15 relay route tests, including all 11 restored route cases |

## 0008 and 0009 interaction

With every 0008 switch off, cache-aware selection follows the existing path. When peer sync is
enabled, short session hashes use the text path so a received affinity can select the same replica.
0008 modes then add their own warmup and keep-affinity decisions. When upstream hard session
affinity is also enabled, its hard pin branch runs before cache-aware selection, so it remains the
authoritative pin and 0008 keeps its metrics and warmup bookkeeping. The combination parser test is
`lingjing_keep_hit_and_exact_session_modes_compose`, and hard-pin coverage is
`hard_affinity_follows_policy_and_mode`. 0009 is independent and stays off unless it has both a
non-off mode and calibrated `PEAK_TPS` and `BYTES_PER_TOKEN` values.

## Active ty compatibility

`scripts/lingjing_compat_smoke.sh` starts both binaries and checks the parsed startup logs. The
router uses the ty launch shape with a local host and short startup timeout. The relay uses the
current ty arguments and checks `/healthz`.

| Setting | Value exercised | Evidence |
| --- | --- | --- |
| `LINGJING_KEEP_HIT_ON_IMBALANCE` | `on` | compatibility smoke |
| `LINGJING_LOAD_AVOID_SATURATED` | `1` | compatibility smoke |
| `LINGJING_LOAD_INTERVAL_MS` | `2000` | compatibility smoke |
| `LINGJING_MAX_NUM_SEQS` | `48` | compatibility smoke |
| `LINGJING_ROUTER_PEERS` | `127.0.0.1` | compatibility smoke |
| `LINGJING_ROUTER_SELF_IP` | `127.0.0.2` | compatibility smoke |
| `LINGJING_ROUTER_PEER_PORT` | allocated local port | compatibility smoke |
| `LINGJING_ROUTER_REQUEST_LOG` | `errors` | compatibility smoke |
| `LINGJING_ROUTER_REQUEST_LOG_SLOW_MS` | `5000` | compatibility smoke |
| `LINGJING_SAT_WAITING` | `8` | compatibility smoke |
| `LINGJING_UNCACHED_MODE` | `off` | compatibility smoke |
| `LINGJING_BODY_RELAY_MODE` | `on` | compatibility smoke |
| `LINGJING_BODY_RELAY_URL` | local URL | compatibility smoke |
| `LINGJING_BODY_RELAY_MIN_BYTES` | `1048576` | compatibility smoke |
| `LINGJING_BODY_RELAY_MAX_BYTES` | `33554432` | compatibility smoke |
| `LINGJING_WARMUP_MODE` | `on` | compatibility smoke |
| `LINGJING_WARMUP_SECS` | `600` | compatibility smoke |
| `LINGJING_WARMUP_MAX_BODY_BYTES` | `1048576` | compatibility smoke |
| `LINGJING_EVICT_KEEP_AFFINITY` | `on` | compatibility smoke |
| `LINGJING_SESSION_EXACT_MATCH` | `on` | compatibility smoke |
| `LINGJING_ROUTE_QUALITY` | `on` | compatibility smoke |

The router arguments exercised are `--host`, `--port`, `--policy cache_aware`, service discovery
namespace and selector, discovery port, worker and request timeouts, retry count, cache threshold,
balance thresholds, health interval and failure threshold, Prometheus host and port, and
`--max-tree-size 33554432`. The relay arguments exercised are `--port`, `--metrics-port`,
`--allowed-target-cidr 10.233.64.0/18`, `--allowed-target-port 8000`, both 32 MiB limits,
`--max-window-log 25` and `--max-concurrency 8`.

## Test evidence

The route-level relay filter passes 15 tests. This includes the 11 restored cases

`relay_connect_failure_goes_direct_to_the_same_replica`,
`relay_pre_forward_marker_goes_direct_to_the_same_replica`,
`relay_failures_are_never_replayed_nor_held_against_the_replica`,
`relay_cut_answers_are_unknown_and_not_held_against_the_replica`,
`relay_connections_idle_past_the_pool_limit_are_not_reused`,
`relay_engine_answers_count_for_the_replica_and_retry_directly`,
`relay_breaker_opens_bypasses_and_probes_once`,
`relay_skips_oversized_and_incompressible_bodies`,
`relay_fallback_then_connect_failure_uses_the_backup_directly`,
`relay_attempt_and_fallback_share_one_load_reservation`, and
`relay_client_disconnect_closes_the_relay_connection`.

The real HTTP affinity integration passes 2 tests. The uncached integration passes 1 test. The
compatibility script passes for both router and relay binaries.

Mutation checks were run and then restored byte-for-byte.

| Patch | Mutation | Failure | Restore |
| --- | --- | --- | --- |
| 0002 | disable the 64-byte sync limit | `two_router_instances_exchange_affinity_over_http` assertion failure | source SHA restored |
| 0002 | invert the empty-batch guard | `two_router_instances_exchange_affinity_over_http` assertion failure | source SHA restored |
| 0008 | force `warmup_mode` on | defaults-off assertion failure | source SHA restored |
| 0008 | force `keep_hit` on | defaults-off assertion failure | source SHA restored |
| 0009 | change calibration fallback to `On` | `uncached_stays_off_without_calibration` assertion failure | source SHA restored |
| 0009 | remove the charge value | `a_charge_ends_at_the_first_chunk_or_when_the_client_leaves` assertion failure | source SHA restored |

For the full command

```text
cargo test --locked --features cpu,ready --lib --tests -- --test-threads=2
```

clean `v0.1.18.1` at `c8703ba` and PR #3 at `888ff59` both reproduce 1761 passed, 5 failed and
3 ignored. The current branch reports 1762 passed, 5 failed and 3 ignored. The extra passing test
is the 0008 combination parser test added in this rework. The same five failures are the existing
preprocess, HTTP completion load, registry health-guard, and two PD dispatch tests, with no new
failure relative to either clean head.

On n103, the Rust image was used by image ID `sha256:16f343a9ffda2124f2cb307d650cca994b089759161c56671a749237ddb26024`. The Linux targeted results were affinity 3, real HTTP session exchange 2, uncached accounting 1, connector 3, admission 35, relay routes 15, role policy 4 and 0017 1, all passed. The remote run used only `/data02/codex-rport1181-*`, with 385G available before cleanup and 408G after cleanup. `cx-router0014:cargo-cache` was untouched.

## Production image gap

The Qingpu and ty PD router templates run

```text
(while :; do python3 -c "$LINGJING_PD_WARMUP"; sleep 5; done) & exec vllm-router "$@"
```

The production image must include `python3`.
