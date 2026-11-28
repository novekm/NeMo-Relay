// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AWS event-stream framing, as Bedrock's `invoke-with-response-stream` replies use it.
//!
//! A frame is `total_len(4) headers_len(4) prelude_crc(4) headers payload message_crc(4)`, all
//! lengths big-endian, both CRCs CRC-32 (IEEE). The gateway passes the reply bytes through to
//! the client unchanged; this decoder only reads them so the LLM codecs and plugins can see each
//! event.

use base64::Engine as _;

const MAX_FRAME: usize = 16 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum EventStreamError {
    TooLarge(usize),
    Malformed(&'static str),
    BadChecksum,
    /// The service sent an exception or error frame.
    Service {
        kind: String,
        message: String,
    },
}

impl std::fmt::Display for EventStreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge(size) => write!(f, "event-stream frame of {size} bytes is too large"),
            Self::Malformed(why) => write!(f, "malformed event-stream frame: {why}"),
            Self::BadChecksum => write!(f, "event-stream frame checksum mismatch"),
            Self::Service { kind, message } => write!(f, "{kind}: {message}"),
        }
    }
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
}
static CRC_TABLE: [u32; 256] = crc_table();

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for byte in data {
        c = CRC_TABLE[((c ^ *byte as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) payload: Vec<u8>,
}

impl Frame {
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// The Anthropic stream event a Bedrock `chunk` frame carries, or `None` for a frame that
    /// carries no event. An exception or error frame is an error.
    pub(crate) fn event_json(&self) -> Result<Option<Vec<u8>>, EventStreamError> {
        match self.header(":message-type") {
            Some("event") if self.header(":event-type") == Some("chunk") => {
                let value: serde_json::Value = serde_json::from_slice(&self.payload)
                    .map_err(|_| EventStreamError::Malformed("chunk payload is not JSON"))?;
                let encoded = value
                    .get("bytes")
                    .and_then(|bytes| bytes.as_str())
                    .ok_or(EventStreamError::Malformed("chunk has no bytes"))?;
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map(Some)
                    .map_err(|_| EventStreamError::Malformed("chunk bytes are not base64"))
            }
            Some("exception") | Some("error") => Err(EventStreamError::Service {
                kind: self
                    .header(":exception-type")
                    .or_else(|| self.header(":error-code"))
                    .unwrap_or("unknown")
                    .to_string(),
                message: String::from_utf8_lossy(&self.payload).into_owned(),
            }),
            _ => Ok(None),
        }
    }
}

/// Incremental decoder: push bytes as they arrive, pull whole frames.
#[derive(Default)]
pub(crate) struct Decoder {
    buffer: Vec<u8>,
}

impl Decoder {
    pub(crate) fn push(&mut self, data: &[u8]) {
        self.buffer.extend_from_slice(data);
    }

    pub(crate) fn next_frame(&mut self) -> Result<Option<Frame>, EventStreamError> {
        if self.buffer.len() < 12 {
            return Ok(None);
        }
        let u32_at = |at: usize| u32::from_be_bytes(self.buffer[at..at + 4].try_into().unwrap());
        let total = u32_at(0) as usize;
        let headers_len = u32_at(4) as usize;
        if crc32(&self.buffer[..8]) != u32_at(8) {
            return Err(EventStreamError::BadChecksum);
        }
        if total > MAX_FRAME {
            return Err(EventStreamError::TooLarge(total));
        }
        if total < 16 + headers_len {
            return Err(EventStreamError::Malformed("lengths disagree"));
        }
        if self.buffer.len() < total {
            return Ok(None);
        }
        let frame: Vec<u8> = self.buffer.drain(..total).collect();
        if crc32(&frame[..total - 4]) != u32::from_be_bytes(frame[total - 4..].try_into().unwrap())
        {
            return Err(EventStreamError::BadChecksum);
        }
        let headers = parse_headers(&frame[12..12 + headers_len])?;
        Ok(Some(Frame {
            headers,
            payload: frame[12 + headers_len..total - 4].to_vec(),
        }))
    }
}

fn parse_headers(mut bytes: &[u8]) -> Result<Vec<(String, String)>, EventStreamError> {
    let bad = EventStreamError::Malformed("header");
    let mut headers = Vec::new();
    while !bytes.is_empty() {
        let name_len = *bytes.first().ok_or(EventStreamError::Malformed("header"))? as usize;
        let name = bytes
            .get(1..1 + name_len)
            .ok_or(EventStreamError::Malformed("header name"))?;
        let name = String::from_utf8_lossy(name).into_owned();
        let kind = *bytes
            .get(1 + name_len)
            .ok_or(EventStreamError::Malformed("header type"))?;
        bytes = &bytes[2 + name_len..];
        let take = |bytes: &mut &[u8], n: usize| -> Result<Vec<u8>, EventStreamError> {
            let value = bytes
                .get(..n)
                .ok_or(EventStreamError::Malformed("header value"))?;
            let value = value.to_vec();
            *bytes = &bytes[n..];
            Ok(value)
        };
        let value = match kind {
            0 => "true".to_string(),
            1 => "false".to_string(),
            2 => take(&mut bytes, 1)?[0].to_string(),
            3 => take(&mut bytes, 2)?.len().to_string(),
            4 => take(&mut bytes, 4)?.len().to_string(),
            5 | 8 => take(&mut bytes, 8)?.len().to_string(),
            6 | 7 => {
                let len = u16::from_be_bytes(take(&mut bytes, 2)?.try_into().unwrap()) as usize;
                String::from_utf8_lossy(&take(&mut bytes, len)?).into_owned()
            }
            9 => take(&mut bytes, 16)?.len().to_string(),
            _ => return Err(bad),
        };
        headers.push((name, value));
    }
    Ok(headers)
}

/// Encode one frame with string headers.
pub(crate) fn encode_frame(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut header_bytes = Vec::new();
    for (name, value) in headers {
        header_bytes.push(name.len() as u8);
        header_bytes.extend_from_slice(name.as_bytes());
        header_bytes.push(7);
        header_bytes.extend_from_slice(&(value.len() as u16).to_be_bytes());
        header_bytes.extend_from_slice(value.as_bytes());
    }
    let total = 16 + header_bytes.len() + payload.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(total as u32).to_be_bytes());
    out.extend_from_slice(&(header_bytes.len() as u32).to_be_bytes());
    let prelude_crc = crc32(&out);
    out.extend_from_slice(&prelude_crc.to_be_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(payload);
    let message_crc = crc32(&out);
    out.extend_from_slice(&message_crc.to_be_bytes());
    out
}

/// A Bedrock `chunk` frame around one Anthropic stream event.
pub(crate) fn chunk_frame(event_json: &str) -> Vec<u8> {
    let payload = serde_json::json!({
        "bytes": base64::engine::general_purpose::STANDARD.encode(event_json)
    });
    encode_frame(
        &[
            (":event-type", "chunk"),
            (":content-type", "application/json"),
            (":message-type", "event"),
        ],
        payload.to_string().as_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn frames_decode_across_arbitrary_splits() {
        let mut wire = chunk_frame(r#"{"type":"message_start"}"#);
        wire.extend(chunk_frame(r#"{"type":"message_stop"}"#));
        let mut decoder = Decoder::default();
        let mut events = Vec::new();
        for piece in wire.chunks(7) {
            decoder.push(piece);
            while let Some(frame) = decoder.next_frame().unwrap() {
                events.push(String::from_utf8(frame.event_json().unwrap().unwrap()).unwrap());
            }
        }
        assert_eq!(
            events,
            [r#"{"type":"message_start"}"#, r#"{"type":"message_stop"}"#]
        );
    }

    #[test]
    fn a_flipped_bit_is_a_checksum_error() {
        let mut wire = chunk_frame(r#"{"type":"ping"}"#);
        let last = wire.len() - 6;
        wire[last] ^= 1;
        let mut decoder = Decoder::default();
        decoder.push(&wire);
        assert_eq!(decoder.next_frame(), Err(EventStreamError::BadChecksum));
    }

    #[test]
    fn an_exception_frame_is_a_service_error() {
        let wire = encode_frame(
            &[
                (":message-type", "exception"),
                (":exception-type", "throttlingException"),
            ],
            br#"{"message":"slow down"}"#,
        );
        let mut decoder = Decoder::default();
        decoder.push(&wire);
        let frame = decoder.next_frame().unwrap().unwrap();
        assert!(matches!(
            frame.event_json(),
            Err(EventStreamError::Service { kind, .. }) if kind == "throttlingException"
        ));
    }

    #[test]
    fn an_oversized_length_is_refused() {
        let mut wire = Vec::new();
        wire.extend_from_slice(&(u32::MAX).to_be_bytes());
        wire.extend_from_slice(&0u32.to_be_bytes());
        let crc = crc32(&wire);
        wire.extend_from_slice(&crc.to_be_bytes());
        let mut decoder = Decoder::default();
        decoder.push(&wire);
        assert!(matches!(
            decoder.next_frame(),
            Err(EventStreamError::TooLarge(_))
        ));
    }
}
