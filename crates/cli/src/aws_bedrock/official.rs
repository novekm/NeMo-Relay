// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shipped Bedrock signer: credentials from the AWS SDK default provider chain
//! (`aws-config`), SigV4 from `aws-sigv4`.

use std::time::SystemTime;

use aws_config::{BehaviorVersion, SdkConfig};
use aws_credential_types::provider::ProvideCredentials;
use aws_sigv4::http_request::{SignableBody, SignableRequest, SigningSettings, sign};
use aws_sigv4::sign::v4;
use tokio::sync::OnceCell;

use super::{BedrockRequestSigner, SignFuture, SignInput};

#[derive(Default)]
pub(crate) struct OfficialSigner {
    config: OnceCell<SdkConfig>,
}

impl BedrockRequestSigner for OfficialSigner {
    fn sign<'a>(&'a self, input: SignInput<'a>) -> SignFuture<'a> {
        Box::pin(async move {
            let config = self
                .config
                .get_or_init(|| async {
                    aws_config::defaults(BehaviorVersion::latest()).load().await
                })
                .await;
            let provider = config
                .credentials_provider()
                .ok_or_else(|| "no AWS credentials provider is available".to_string())?;
            let credentials = provider
                .provide_credentials()
                .await
                .map_err(|error| format!("AWS credentials could not be loaded: {error}"))?;
            let url = reqwest::Url::parse(input.url)
                .map_err(|_| "the Bedrock upstream URL is invalid".to_string())?;
            let host = match (url.host_str(), url.port()) {
                (Some(host), Some(port)) => format!("{host}:{port}"),
                (Some(host), None) => host.to_string(),
                _ => return Err("the Bedrock upstream URL has no host".to_string()),
            };
            // Region: from a public runtime endpoint's own host, else the SDK's resolved Region.
            let region = url
                .host_str()
                .and_then(|host| host.strip_prefix("bedrock-runtime."))
                .and_then(|rest| rest.split('.').next())
                .map(str::to_string)
                .or_else(|| config.region().map(|region| region.to_string()))
                .ok_or_else(|| "no AWS Region is configured (set AWS_REGION)".to_string())?;
            let identity = credentials.into();
            let params = v4::SigningParams::builder()
                .identity(&identity)
                .region(&region)
                .name("bedrock")
                .time(SystemTime::now())
                .settings(SigningSettings::default())
                .build()
                .map_err(|error| format!("SigV4 parameters are invalid: {error}"))?
                .into();
            let signable = SignableRequest::new(
                input.method,
                input.url.to_string(),
                [("host", host.as_str())].into_iter(),
                SignableBody::Bytes(input.body),
            )
            .map_err(|error| format!("the request cannot be signed: {error}"))?;
            let (instructions, _signature) = sign(signable, &params)
                .map_err(|error| format!("signing failed: {error}"))?
                .into_parts();
            let (headers, _query) = instructions.into_parts();
            Ok(headers
                .into_iter()
                .map(|header| {
                    // `Authorization`, `x-amz-date`, `x-amz-security-token`: static names for reqwest.
                    let name: &'static str = match header.name() {
                        "authorization" => "authorization",
                        "x-amz-date" => "x-amz-date",
                        "x-amz-security-token" => "x-amz-security-token",
                        _ => "x-amz-unknown",
                    };
                    (name, header.value().to_string())
                })
                .filter(|(name, _)| *name != "x-amz-unknown")
                .collect())
        })
    }
}
