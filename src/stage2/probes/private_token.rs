//! Builds the Private Access Token worker result and elapsed wall-clock duration.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use url::Url;

use super::platform;
use crate::js::{JsObject, JsValue, Options, json};
use crate::listing;
use crate::stage2::analysis::recognize::ProbeView;
use crate::stage2::reference;

pub(crate) const OUTPUTS: [&str; 5] = [
    reference::SHARED_RESULT,
    reference::PRIVATE_TOKEN_ELAPSED,
    reference::PRIVATE_TOKEN_ERROR,
    reference::PRIVATE_TOKEN_TOKEN,
    reference::PRIVATE_TOKEN_TIMESTAMP,
];

/// Maximum response length in UTF-16 code units, as limited by `substring`.
const LIMIT_UTF16: usize = 2048;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Fields {
    pub token_value: String,
    pub timestamp_value: String,
    pub url_path: String,
    /// The session's option naming the platform segment of the request path.
    pub platform_property: String,
    /// The prefix the probe puts before a non-success response status.
    pub status_prefix: String,
}

/// How the worker's fetch settled.
pub enum WorkerOutcome {
    Response {
        ok: bool,
        status: u16,
        text: String,
        receipt: Option<String>,
    },
    Rejected {
        worker_error: String,
    },
}

pub struct Measurement {
    pub outcome: WorkerOutcome,
    pub started_ms: i64,
    pub finished_ms: i64,
}

impl Fields {
    /// Builds the resource URL using the family's platform segment and path.
    pub fn url(&self, options: &Options, input: &JsValue, base: &Url) -> Result<Url> {
        platform::url(
            options,
            &self.platform_property,
            &self.url_path,
            input,
            base,
        )
    }

    /// Builds a record from truncated response text or a fetch error, plus elapsed time.
    pub fn collect(&self, input: &Measurement) -> Result<JsObject> {
        let elapsed = input
            .finished_ms
            .checked_sub(input.started_ms)
            .context("PAT elapsed duration overflow")?;
        let fields = [
            (reference::PRIVATE_TOKEN_TOKEN, json!(self.token_value)),
            (
                reference::PRIVATE_TOKEN_TIMESTAMP,
                json!(self.timestamp_value),
            ),
            (reference::PRIVATE_TOKEN_ELAPSED, json!(elapsed)),
        ];
        let mut fields =
            JsObject::from_iter(fields.map(|(field, value)| (field.to_owned(), value)));
        let truncate = |text: &str| {
            let units: Vec<u16> = text.encode_utf16().take(LIMIT_UTF16).collect();
            String::from_utf16(&units).context("PAT substring ends in an unpaired surrogate")
        };
        match &input.outcome {
            WorkerOutcome::Response {
                ok,
                status,
                text,
                receipt,
            } => {
                let result = truncate(
                    receipt
                        .as_deref()
                        .filter(|receipt| !receipt.is_empty())
                        .unwrap_or(text),
                )?;
                let error = if *ok {
                    None
                } else {
                    Some(format!("{}{status}", self.status_prefix))
                };
                fields.insert(reference::SHARED_RESULT.to_owned(), json!(result));
                if let Some(error) = error {
                    fields.insert(reference::PRIVATE_TOKEN_ERROR.to_owned(), json!(error));
                }
            }
            WorkerOutcome::Rejected { worker_error } => {
                // The parent creates a new Error from the worker's stringified error. The
                // promise catch then stringifies that new Error.
                fields.insert(
                    reference::PRIVATE_TOKEN_ERROR.to_owned(),
                    json!(if worker_error.is_empty() {
                        "Error".into()
                    } else {
                        format!("Error: {worker_error}")
                    }),
                );
                fields.insert(reference::SHARED_RESULT.to_owned(), json!("E"));
            }
        }
        Ok(fields)
    }
}

pub(crate) fn recognize(probe: &ProbeView<'_>) -> Option<Fields> {
    let strings = &probe.strings;
    let markers = [
        "isSecureContext",
        "no-cache",
        "follow",
        "substring",
        ").then(function(r){return r.text().then(function(b){postMessage({",
    ];
    if !strings.has_all(&markers) {
        return None;
    }
    if OUTPUTS.iter().all(|name| strings.has(name)) && !strings.stores_all(&OUTPUTS) {
        return None;
    }
    let decoded = |prefix: &str| {
        strings
            .features()
            .iter()
            .find(|text| text.starts_with(prefix))
            .and_then(|text| listing::decode_string(text, "").ok())
    };
    let platform_property = platform::option_name(probe.session_features)
        .unwrap_or_else(|| probe.session_name(reference::PLATFORM_OPTION).to_owned());
    Some(Fields {
        token_value: decoded("\0@")?,
        timestamp_value: decoded("\0\r")?,
        url_path: strings.decoded_starting("/pat/")?,
        platform_property,
        status_prefix: status_prefix(probe.session_features)
            .unwrap_or_else(|| "status_".to_owned()),
    })
}

/// Recovers the prefix placed before a non-success status code.
///
/// The feature string immediately before `:r.status,` names the worker's
/// status property. In the parent's reply handling, another feature string
/// precedes the same property name; that string is the prefix.
fn status_prefix(features: &[String]) -> Option<String> {
    let marker = features.iter().position(|text| text == ":r.status,")?;
    let status_key = features.get(marker.checked_sub(1)?)?;
    for (index, text) in features.iter().enumerate() {
        if index == 0 || index + 1 == marker {
            continue;
        }
        if text == status_key {
            let prefix = &features[index - 1];
            if !prefix.is_empty() {
                return Some(prefix.clone());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{Fields, Measurement, WorkerOutcome, status_prefix};
    use crate::js::json;
    use crate::stage2::reference::SHARED_RESULT;

    #[test]
    fn recovers_the_error_prefix_from_the_parent_handler() {
        let features: Vec<String> = ["_prefix", "_statusKey", "_statusKey", ":r.status,"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert_eq!(status_prefix(&features), Some("_prefix".to_owned()));
    }

    #[test]
    fn reads_the_response_receipt_instead_of_the_short_body() -> anyhow::Result<()> {
        let fields = Fields {
            token_value: "token".into(),
            timestamp_value: "1".into(),
            url_path: "/pat/".into(),
            platform_property: "platform".into(),
            status_prefix: "status_".into(),
        };
        let measurement = Measurement {
            outcome: WorkerOutcome::Response {
                ok: false,
                status: 401,
                text: "J".into(),
                receipt: Some("receipt".into()),
            },
            started_ms: 1,
            finished_ms: 2,
        };
        let record = fields.collect(&measurement)?;
        assert_eq!(record.get(SHARED_RESULT), Some(&json!("receipt")));
        Ok(())
    }
}
