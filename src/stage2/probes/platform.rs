//! Builds challenge-platform resource URLs for probes.

use anyhow::Result;
use url::Url;

use crate::js::{self, JsValue, Options};

/// Builds a probe URL relative to the iframe by concatenating platform path, option `platform`,
/// resource `path`, and probe `input` using JavaScript string conversion.
pub(crate) fn url(
    options: &Options,
    platform: &str,
    path: &str,
    input: &JsValue,
    base: &Url,
) -> Result<Url> {
    let path = format!(
        "/cdn-cgi/challenge-platform/h/{}{path}{}",
        js::string(options.get(platform)),
        js::string(Some(input)),
    );
    Ok(base.join(&path)?)
}

/// Finds the option holding the platform path segment. The option is introduced beside a
/// challenge-platform URL fragment in the feature table; another `_cf_chl_opt` read may appear
/// first.
pub(crate) fn option_name(features: &[String]) -> Option<String> {
    let pairs: Vec<(usize, &String)> = features
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0] == "_cf_chl_opt" && is_option_name(&pair[1]))
        .map(|(index, pair)| (index, &pair[1]))
        .collect();
    let near_url = |index: usize| {
        features[..index].iter().rev().take(8).any(|text| {
            text == "/h/"
                || text.contains("/cdn-cgi/challenge-platform")
                || text.contains("/pat/")
                || text.contains("/ci/")
                || text.contains("/di/")
                || text == "/w"
                || text.ends_with("/w")
        })
    };
    pairs
        .iter()
        .find(|(index, _)| near_url(*index))
        .or_else(|| pairs.first())
        .map(|(_, name)| (*name).clone())
}

fn is_option_name(text: &str) -> bool {
    text.len() == 25
        && text.starts_with('_')
        && text[1..].bytes().all(|byte| byte.is_ascii_hexdigit())
}
