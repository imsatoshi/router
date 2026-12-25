//! lingjing 0018: large chat bodies cross the narrow master -> inference link zstd-compressed.
//!
//! ```text
//! router ──zstd──▶ relay (inference network) ──plain──▶ engine
//!        └── off, small, oversized, incompressible, breaker open: direct, exactly as 0017
//! ```
//!
//! `client` is the router side (decides, compresses, classifies the relay's answer);
//! `server` is the `vllm-router-relay` binary (decompresses, forwards, streams back).
//! Both share the frame rules and the marker headers below.

pub mod client;
pub mod server;

use std::io;

/// Body-relay mode. This is local to 0018 because the earlier warmup patch is intentionally
/// not part of this port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    pub fn parse(name: &str, value: Option<&str>) -> Self {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("shadow") => Self::Shadow,
            Some("on") | Some("1") | Some("true") => Self::On,
            Some("off") | Some("0") | Some("false") => Self::Off,
            Some(value) if !value.is_empty() => {
                tracing::warn!(%name, value, "unknown body relay mode, keeping it off");
                Self::Off
            }
            _ => Self::Off,
        }
    }
}

/// Router -> relay: the engine to forward to, `<ipv4>:<port>`.
pub const TARGET_HEADER: &str = "x-lingjing-relay-target";
/// Relay -> router: `engine` only when the status and headers really came from the engine.
pub const ORIGIN_HEADER: &str = "x-lingjing-relay-origin";
/// Relay -> router: `pre-forward;reason=<r>` (no byte reached the engine) or
/// `post-forward;reason=<r>` (the engine may have the request).
pub const ERROR_HEADER: &str = "x-lingjing-relay-error";
/// Every header with this prefix is ours: stripped from client input and engine output.
pub const HEADER_PREFIX: &str = "x-lingjing-relay-";

/// zstd level, chosen on measured data (see README 0018): level 3 is 28.6% on ty traffic
/// against 33.1% for level 1; on the 30 Mbps link the saved bytes outweigh the extra CPU.
pub const LEVEL: i32 = 3;

const MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Why the relay refused a request before forwarding a single byte to the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreForward {
    Overloaded,
    ShuttingDown,
    EngineUnreachable,
    Decompress,
    TargetRejected,
}

impl PreForward {
    pub const ALL: [PreForward; 5] = [
        PreForward::Overloaded,
        PreForward::ShuttingDown,
        PreForward::EngineUnreachable,
        PreForward::Decompress,
        PreForward::TargetRejected,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            PreForward::Overloaded => "overloaded",
            PreForward::ShuttingDown => "shutting_down",
            PreForward::EngineUnreachable => "engine_unreachable",
            PreForward::Decompress => "decompress",
            PreForward::TargetRejected => "target_rejected",
        }
    }

    pub fn parse(reason: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.as_str() == reason)
    }
}

/// Compress one request body into a single frame that carries its size and a checksum.
pub fn compress(body: &[u8], level: i32) -> io::Result<Vec<u8>> {
    use zstd::zstd_safe::CParameter;
    let mut compressor = zstd::bulk::Compressor::new(level)?;
    compressor.set_parameter(CParameter::ChecksumFlag(true))?;
    compressor.set_parameter(CParameter::ContentSizeFlag(true))?;
    compressor.compress(body)
}

/// What the frame header promises, read before anything is allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub content_size: u64,
    pub window_size: u64,
    pub checksum: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_decompressed: u64,
    pub max_window_log: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    Truncated,
    NotZstd,
    Reserved,
    Dictionary,
    NoContentSize,
    NoChecksum,
    TooLarge(u64),
    WindowTooLarge(u64),
    NotOneFrame,
    Corrupt(String),
    SizeMismatch(u64),
}

/// Parse a zstd frame header (RFC 8878 3.1.1.1). Only the plain shape this router writes is
/// accepted: no dictionary, content size present, checksum present.
pub fn frame_header(src: &[u8]) -> Result<FrameHeader, FrameError> {
    if src.len() < 5 {
        return Err(FrameError::Truncated);
    }
    if src[..4] != MAGIC {
        // Also refuses skippable and legacy frames, whose magic numbers differ.
        return Err(FrameError::NotZstd);
    }
    let descriptor = src[4];
    let fcs_flag = descriptor >> 6;
    let single_segment = descriptor & 0x20 != 0;
    if descriptor & 0x08 != 0 {
        return Err(FrameError::Reserved);
    }
    let checksum = descriptor & 0x04 != 0;
    if descriptor & 0x03 != 0 {
        return Err(FrameError::Dictionary);
    }
    let mut pos = 5;
    let window = if single_segment {
        None
    } else {
        let byte = *src.get(pos).ok_or(FrameError::Truncated)?;
        pos += 1;
        let log = 10 + u32::from(byte >> 3);
        let base = 1u64 << log;
        Some(base + (base / 8) * u64::from(byte & 0x07))
    };
    let fcs_len = match (fcs_flag, single_segment) {
        (0, true) => 1,
        (0, false) => 0,
        (1, _) => 2,
        (2, _) => 4,
        _ => 8,
    };
    if fcs_len == 0 {
        return Err(FrameError::NoContentSize);
    }
    let field = src.get(pos..pos + fcs_len).ok_or(FrameError::Truncated)?;
    let mut content_size = field
        .iter()
        .rev()
        .fold(0u64, |acc, byte| (acc << 8) | u64::from(*byte));
    if fcs_len == 2 {
        content_size += 256;
    }
    if !checksum {
        return Err(FrameError::NoChecksum);
    }
    Ok(FrameHeader {
        content_size,
        window_size: window.unwrap_or(content_size),
        checksum,
    })
}

/// Decompress exactly one frame into a buffer sized from its header; the checksum is verified
/// by zstd. Every refusal happens before the relay connects to the engine.
pub fn decompress(src: &[u8], limits: Limits) -> Result<Vec<u8>, FrameError> {
    let header = frame_header(src)?;
    if header.content_size > limits.max_decompressed {
        return Err(FrameError::TooLarge(header.content_size));
    }
    // One-shot decompression ignores ZSTD_d_windowLogMax, so the window is checked here.
    if header.window_size > 1u64 << limits.max_window_log.min(63) {
        return Err(FrameError::WindowTooLarge(header.window_size));
    }
    match zstd::zstd_safe::find_frame_compressed_size(src) {
        Ok(len) if len == src.len() => {}
        Ok(_) => return Err(FrameError::NotOneFrame),
        Err(code) => {
            return Err(FrameError::Corrupt(
                zstd::zstd_safe::get_error_name(code).to_owned(),
            ))
        }
    }
    let mut out = Vec::with_capacity(header.content_size as usize);
    let mut decompressor =
        zstd::bulk::Decompressor::new().map_err(|e| FrameError::Corrupt(e.to_string()))?;
    let written = decompressor
        .decompress_to_buffer(src, &mut out)
        .map_err(|e| FrameError::Corrupt(e.to_string()))?;
    if written as u64 != header.content_size || out.len() as u64 != header.content_size {
        return Err(FrameError::SizeMismatch(written as u64));
    }
    Ok(out)
}

pub(crate) fn is_ours(name: &str) -> bool {
    name.len() >= HEADER_PREFIX.len()
        && name[..HEADER_PREFIX.len()].eq_ignore_ascii_case(HEADER_PREFIX)
}

pub(crate) fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "proxy-connection"
            | "te"
            | "trailer"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

pub(crate) const BYTE_BUCKETS: &[f64] = &[
    16_384.0,
    65_536.0,
    131_072.0,
    262_144.0,
    524_288.0,
    1_048_576.0,
    2_097_152.0,
    4_194_304.0,
    8_388_608.0,
    16_777_216.0,
    33_554_432.0,
    67_108_864.0,
];

/// Byte histograms need their own buckets; `*_duration_seconds` already gets the shared ones.
pub fn prometheus_buckets(
    builder: metrics_exporter_prometheus::PrometheusBuilder,
) -> metrics_exporter_prometheus::PrometheusBuilder {
    use metrics_exporter_prometheus::Matcher;
    let mut builder = builder;
    for name in [
        "vllm_router_lingjing_body_relay_original_bytes",
        "vllm_router_lingjing_body_relay_compressed_bytes",
        "lingjing_body_relay_decompressed_bytes",
    ] {
        builder = builder
            .set_buckets_for_metric(Matcher::Full(name.to_owned()), BYTE_BUCKETS)
            .expect("byte buckets");
    }
    builder
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn limits() -> Limits {
        Limits {
            max_decompressed: 1 << 20,
            max_window_log: 21,
        }
    }

    #[test]
    fn round_trip_keeps_every_byte_and_writes_size_and_checksum() {
        let body: Vec<u8> = (0..200_000u32)
            .flat_map(|i| (i % 251).to_le_bytes())
            .collect();
        let frame = compress(&body, LEVEL).unwrap();
        let header = frame_header(&frame).unwrap();
        assert_eq!(header.content_size, body.len() as u64);
        assert!(header.checksum);
        assert_eq!(
            decompress(
                &frame,
                Limits {
                    max_decompressed: body.len() as u64,
                    max_window_log: 21
                }
            )
            .unwrap(),
            body
        );
        // Small bodies use the 1- and 2-byte size fields.
        for len in [0usize, 1, 255, 256, 300, 70_000] {
            let body = vec![b'x'; len];
            assert_eq!(
                decompress(&compress(&body, LEVEL).unwrap(), limits()).unwrap(),
                body
            );
        }
    }

    #[test]
    fn refuses_frames_without_size_or_checksum() {
        let body = vec![b'a'; 10_000];
        let mut c = zstd::bulk::Compressor::new(3).unwrap();
        c.set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
            .unwrap();
        c.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true))
            .unwrap();
        let no_size = c.compress(&body).unwrap();
        assert_eq!(
            decompress(&no_size, limits()),
            Err(FrameError::NoContentSize)
        );

        let mut c = zstd::bulk::Compressor::new(3).unwrap();
        c.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(false))
            .unwrap();
        let no_checksum = c.compress(&body).unwrap();
        assert_eq!(
            decompress(&no_checksum, limits()),
            Err(FrameError::NoChecksum)
        );
    }

    #[test]
    fn refuses_bombs_before_allocating() {
        // Declared size over the limit: 64 MiB of zeros compresses to a few KiB.
        let zeros = vec![0u8; 64 << 20];
        let bomb = compress(&zeros, LEVEL).unwrap();
        assert!(bomb.len() < 64 << 10);
        assert_eq!(
            decompress(
                &bomb,
                Limits {
                    max_decompressed: 32 << 20,
                    max_window_log: 27
                }
            ),
            Err(FrameError::TooLarge(64 << 20))
        );

        // A size within limits but a declared window over the limit (window < content size,
        // so the frame is not single-segment and carries a window descriptor).
        let mut c = zstd::bulk::Compressor::new(3).unwrap();
        c.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true))
            .unwrap();
        c.set_parameter(zstd::zstd_safe::CParameter::WindowLog(22))
            .unwrap();
        let wide_body: Vec<u8> = (0..5u32 << 20).map(|i| (i % 97) as u8).collect();
        let wide = c.compress(&wide_body).unwrap();
        let header = frame_header(&wide).unwrap();
        assert_eq!(header.window_size, 4 << 20, "{header:?}");
        let roomy = Limits {
            max_decompressed: 8 << 20,
            max_window_log: 21,
        };
        assert_eq!(
            decompress(&wide, roomy),
            Err(FrameError::WindowTooLarge(4 << 20))
        );
        assert_eq!(
            decompress(
                &wide,
                Limits {
                    max_window_log: 22,
                    ..roomy
                }
            )
            .unwrap(),
            wide_body
        );

        // A frame that lies about its size: patch the size field down.
        let body = vec![b'z'; 100_000];
        let mut lying = compress(&body, LEVEL).unwrap();
        let header = frame_header(&lying).unwrap();
        assert_eq!(header.content_size, 100_000);
        let fcs_at = 5 + usize::from(lying[4] & 0x20 == 0);
        let fcs_len = match lying[4] >> 6 {
            1 => 2,
            2 => 4,
            3 => 8,
            _ => 1,
        };
        assert_eq!(fcs_len, 4);
        lying[fcs_at..fcs_at + 4].copy_from_slice(&1000u32.to_le_bytes());
        assert!(decompress(&lying, limits()).is_err());

        // Trailing bytes and a second frame.
        let frame = compress(b"hello", LEVEL).unwrap();
        let mut two = frame.clone();
        two.extend_from_slice(&frame);
        assert_eq!(decompress(&two, limits()), Err(FrameError::NotOneFrame));
        let mut trailing = frame.clone();
        trailing.push(0);
        assert!(decompress(&trailing, limits()).is_err());

        // Corrupted payload fails the checksum (or decoding).
        let body: Vec<u8> = (0..50_000u32).map(|i| (i * 7 % 256) as u8).collect();
        let mut corrupt = compress(&body, LEVEL).unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        assert!(decompress(&corrupt, limits()).is_err());

        // Not zstd at all, skippable frame, dictionary flag, reserved bit, truncation.
        assert_eq!(
            decompress(b"{\"model\":1}", limits()),
            Err(FrameError::NotZstd)
        );
        assert_eq!(
            decompress(&[0x50, 0x2A, 0x4D, 0x18, 0, 0, 0, 0], limits()),
            Err(FrameError::NotZstd)
        );
        let mut dict = frame.clone();
        dict[4] |= 0x01;
        assert_eq!(decompress(&dict, limits()), Err(FrameError::Dictionary));
        let mut reserved = frame.clone();
        reserved[4] |= 0x08;
        assert_eq!(decompress(&reserved, limits()), Err(FrameError::Reserved));
        assert_eq!(
            decompress(&frame[..4], limits()),
            Err(FrameError::Truncated)
        );
    }

    #[test]
    fn reasons_round_trip() {
        for reason in PreForward::ALL {
            assert_eq!(PreForward::parse(reason.as_str()), Some(reason));
        }
        assert_eq!(PreForward::parse("other"), None);
        assert!(is_ours("X-Lingjing-Relay-Origin"));
        assert!(!is_ours("x-lingjing-admission"));
    }
}
