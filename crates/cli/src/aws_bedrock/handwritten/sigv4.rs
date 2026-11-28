// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AWS Signature Version 4 for one HTTP request.
//!
//! Signs `host`, `x-amz-date` and, with session credentials, `x-amz-security-token`. The payload
//! hash is the SHA-256 of the exact body that will be sent, so the caller signs after any
//! plugin or interceptor has produced the final request.

use sha2::{Digest, Sha256};

/// Long-lived or session credentials for one signature.
#[derive(Clone)]
pub(crate) struct AwsCredentials {
    pub(crate) access_key_id: String,
    pub(crate) secret_access_key: String,
    pub(crate) session_token: Option<String>,
}

impl std::fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"<redacted>")
            .field(
                "session_token",
                &self.session_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// The headers a signed request must carry in addition to its own.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SignedHeaders {
    pub(crate) authorization: String,
    pub(crate) x_amz_date: String,
    pub(crate) x_amz_security_token: Option<String>,
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut block = [0u8; BLOCK];
    if key.len() > BLOCK {
        block[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Sha256::new();
    inner.update(block.map(|byte| byte ^ 0x36));
    inner.update(data);
    let inner = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(block.map(|byte| byte ^ 0x5c));
    outer.update(inner);
    outer.finalize().into()
}

/// Percent-encode everything except unreserved characters (and `/` when `keep_slash`).
fn encode(input: &str, keep_slash: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            b'/' if keep_slash => out.push('/'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Canonical URI for a non-S3 service: the path as sent on the wire, encoded a second time.
fn canonical_uri(wire_path: &str) -> String {
    let path = if wire_path.is_empty() { "/" } else { wire_path };
    encode(path, true)
}

/// Canonical query string: sorted by encoded name then value.
fn canonical_query(query: &str) -> String {
    let mut pairs: Vec<(String, String)> = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            (name.to_string(), value.to_string())
        })
        .collect();
    pairs.sort();
    pairs
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join("&")
}

/// The parts of one request that are signed. `wire_path` is the request path exactly as it is
/// sent (already percent-encoded once); `amz_date` is `YYYYMMDDTHHMMSSZ`.
#[derive(Clone, Copy)]
pub(crate) struct SigningRequest<'a> {
    pub(crate) method: &'a str,
    pub(crate) host: &'a str,
    pub(crate) wire_path: &'a str,
    pub(crate) query: &'a str,
    pub(crate) body: &'a [u8],
    pub(crate) region: &'a str,
    pub(crate) service: &'a str,
    pub(crate) amz_date: &'a str,
}

/// Sign one request.
pub(crate) fn sign(credentials: &AwsCredentials, request: &SigningRequest<'_>) -> SignedHeaders {
    let SigningRequest {
        method,
        host,
        wire_path,
        query,
        body,
        region,
        service,
        amz_date,
    } = *request;
    let date = &amz_date[..8];
    let mut canonical_headers = format!("host:{host}\nx-amz-date:{amz_date}\n");
    let mut signed = String::from("host;x-amz-date");
    if let Some(token) = &credentials.session_token {
        canonical_headers.push_str(&format!("x-amz-security-token:{token}\n"));
        signed.push_str(";x-amz-security-token");
    }
    let canonical_request = format!(
        "{method}\n{}\n{}\n{canonical_headers}\n{signed}\n{}",
        canonical_uri(wire_path),
        canonical_query(query),
        sha256_hex(body)
    );
    let scope = format!("{date}/{region}/{service}/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );
    let key = hmac_sha256(
        format!("AWS4{}", credentials.secret_access_key).as_bytes(),
        date.as_bytes(),
    );
    let key = hmac_sha256(&key, region.as_bytes());
    let key = hmac_sha256(&key, service.as_bytes());
    let key = hmac_sha256(&key, b"aws4_request");
    let signature = hex(&hmac_sha256(&key, string_to_sign.as_bytes()));
    SignedHeaders {
        authorization: format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed}, Signature={signature}",
            credentials.access_key_id
        ),
        x_amz_date: amz_date.to_string(),
        x_amz_security_token: credentials.session_token.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> AwsCredentials {
        AwsCredentials {
            access_key_id: "AKIDEXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".into(),
            session_token: None,
        }
    }

    // AWS Signature Version 4 test suite, case "get-vanilla".
    #[test]
    fn matches_the_published_get_vanilla_vector() {
        let signed = sign(
            &example(),
            &SigningRequest {
                method: "GET",
                host: "example.amazonaws.com",
                wire_path: "/",
                query: "",
                body: b"",
                region: "us-east-1",
                service: "service",
                amz_date: "20150830T123600Z",
            },
        );
        assert_eq!(
            signed.authorization,
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
             SignedHeaders=host;x-amz-date, \
             Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
        );
    }

    // RFC 4231 test case 2.
    #[test]
    fn hmac_matches_rfc_4231() {
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn model_id_colon_is_encoded_twice_in_the_canonical_path() {
        assert_eq!(
            canonical_uri("/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/invoke"),
            "/model/anthropic.claude-3-5-sonnet-20241022-v2%253A0/invoke"
        );
    }

    #[test]
    fn session_token_is_signed_and_returned() {
        let mut credentials = example();
        credentials.session_token = Some("TOKEN".into());
        let signed = sign(
            &credentials,
            &SigningRequest {
                method: "POST",
                host: "bedrock-runtime.us-east-1.amazonaws.com",
                wire_path: "/model/m/invoke",
                query: "",
                body: b"{}",
                region: "us-east-1",
                service: "bedrock",
                amz_date: "20261120T000000Z",
            },
        );
        assert!(
            signed
                .authorization
                .contains("SignedHeaders=host;x-amz-date;x-amz-security-token")
        );
        assert_eq!(signed.x_amz_security_token.as_deref(), Some("TOKEN"));
    }

    #[test]
    fn debug_output_hides_secrets() {
        let mut credentials = example();
        credentials.session_token = Some("TOKEN".into());
        let text = format!("{credentials:?}");
        assert!(!text.contains("wJalr") && !text.contains("TOKEN"));
    }
}
