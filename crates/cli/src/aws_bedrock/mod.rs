// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Amazon Bedrock runtime support for the gateway: request signing and credentials behind one
//! small interface ([`BedrockRequestSigner`]), and the AWS event-stream framing of streaming
//! replies. The shipped signer uses the official AWS crates; a hand-written SigV4 implementation
//! exists for tests only, to check the shipped signer's signatures.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};

pub(crate) mod eventstream;
#[cfg(test)]
pub(crate) mod handwritten;
mod official;

/// Base URL of the Bedrock runtime the gateway forwards to: `NEMO_RELAY_BEDROCK_BASE_URL` when
/// set (a local fake or a VPC endpoint), otherwise the public runtime endpoint of the Region in
/// `AWS_REGION` or `AWS_DEFAULT_REGION`.
pub(crate) fn runtime_base_url() -> String {
    if let Ok(url) = std::env::var("NEMO_RELAY_BEDROCK_BASE_URL")
        && !url.is_empty()
    {
        return url.trim_end_matches('/').to_string();
    }
    let region = std::env::var("AWS_REGION")
        .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
        .unwrap_or_else(|_| "us-east-1".to_string());
    format!("https://bedrock-runtime.{region}.amazonaws.com")
}

/// One request to sign: the exact bytes that will be sent.
pub(crate) struct SignInput<'a> {
    pub(crate) method: &'a str,
    pub(crate) url: &'a str,
    pub(crate) body: &'a [u8],
}

pub(crate) type SignFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<(&'static str, String)>, String>> + Send + 'a>>;

/// Signs a Bedrock runtime request with credentials found from the process's own environment.
/// Returns the headers to add. An error means the request must not be sent.
pub(crate) trait BedrockRequestSigner: Send + Sync {
    fn sign<'a>(&'a self, input: SignInput<'a>) -> SignFuture<'a>;
}

static SIGNER: OnceLock<Arc<dyn BedrockRequestSigner>> = OnceLock::new();

/// The signer in use: the official-crates signer, unless a host installs another.
fn signer() -> &'static Arc<dyn BedrockRequestSigner> {
    SIGNER.get_or_init(|| Arc::new(official::OfficialSigner::default()))
}

/// Sign the final request for the Bedrock runtime. Any failure is an error: the request is not
/// sent unsigned.
pub(crate) async fn sign_request(
    mut builder: reqwest::RequestBuilder,
    method: &str,
    url: &str,
    body: &[u8],
) -> Result<reqwest::RequestBuilder, String> {
    for (name, value) in signer().sign(SignInput { method, url, body }).await? {
        builder = builder.header(name, value);
    }
    Ok(builder)
}

/// One line per forwarded (`bedrock_request`) or denied (`bedrock_denied`) Bedrock request, appended to the file named by
/// `NEMO_RELAY_BEDROCK_AUDIT_FILE` when it is set, whatever the log level. The number of lines is
/// the number of model requests the gateway sent to Bedrock. A write failure is logged and does not
/// stop the request.
pub(crate) fn audit_request(
    event: &str,
    model: &str,
    operation: &str,
    session: Option<&str>,
    body: &[u8],
) {
    use sha2::{Digest, Sha256};
    use std::io::Write;
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Ok(path) = std::env::var("NEMO_RELAY_BEDROCK_AUDIT_FILE") else {
        return;
    };
    if path.is_empty() {
        return;
    }
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let line = serde_json::json!({
        "event": event,
        "unix_seconds": seconds,
        "body_sha256": Sha256::digest(body).iter().take(8).map(|byte| format!("{byte:02x}")).collect::<String>(),
        "body_bytes": body.len(),
        "model": model,
        "operation": operation,
        "session": session,
    });
    let _guard = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut file| writeln!(file, "{line}"));
    if let Err(error) = written {
        log::warn!(
            target: "nemo_relay.gateway",
            event = "bedrock_audit_write_failed",
            error_kind = format!("{:?}", error.kind()).as_str();
            "The Bedrock audit file could not be written"
        );
    }
}
