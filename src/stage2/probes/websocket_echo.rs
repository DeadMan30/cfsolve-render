//! Measures WebSocket round trips to the challenge platform. Some builds from 2026-10-27 onward
//! include this probe; the reference build has no matching probe.
//!
//! Connects to `wss://<iframe host>/cdn-cgi/challenge-platform/h/<platform>/w`, using a platform
//! option and a 500 ms timeout. After opening, sends `String(performance.now())`. For each echo,
//! records the current clock minus the echoed value, then sends a new reading. Stops after six
//! echoes.
//!
//! The record contains status, sent and received counts, opening time, round-trip times, and total
//! duration.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use url::{Position, Url};

use crate::js::{self, JsObject, Options, json};
use crate::stage2::analysis::recognize::ProbeView;
use crate::vm::{Constant, Effect, Exit, Term};

/// Number of echoes required to complete the probe.
pub(crate) const ECHOES: usize = 6;

/// Echo timeout in milliseconds.
pub(crate) const TIMEOUT_MS: u64 = 500;

/// Connection options and result field names for this session.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Fields {
    /// The `_cf_chl_opt` option holding the platform path segment.
    pub platform: String,
    pub status: String,
    pub sent: String,
    pub received: String,
    /// Time taken to open the socket; empty if it never opened.
    pub opened: String,
    pub round_trips: String,
    pub elapsed: String,
    pub statuses: Statuses,
}

/// The probe's status strings.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Statuses {
    /// Every echo returned.
    pub complete: String,
    /// The exchange ended before all echoes returned.
    pub incomplete: String,
    pub timed_out: String,
    pub failed_before_open: String,
    pub failed_after_open: String,
    /// The server closed the socket before all echoes returned.
    pub closed: String,
}

/// Reason the exchange ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// All messages were sent and the final echo was handled.
    Echoed,
    TimedOut,
    Failed,
    Closed,
}

/// Measurements from one WebSocket exchange.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub end: End,
    pub sent: usize,
    pub received: usize,
    /// Time from socket construction to `open`, measured with `performance.now()`. Absent if the
    /// socket never opened.
    pub opened_ms: Option<f64>,
    /// Round-trip time for each echo: current `performance.now()` minus the echoed reading.
    pub round_trips: Vec<f64>,
    /// Probe duration measured with `Date.now()`.
    pub elapsed_ms: i64,
}

impl Fields {
    /// Builds the socket URL using the host from `iframe`.
    pub fn url(&self, options: &Options, iframe: &Url) -> Result<Url> {
        let host = &iframe[Position::BeforeHost..Position::AfterPort];
        let platform = js::string(options.get(self.platform.as_str()));
        Ok(Url::parse(&format!(
            "wss://{host}/cdn-cgi/challenge-platform/h/{platform}/w"
        ))?)
    }

    /// Builds the record in the same field order as the probe.
    #[must_use]
    pub fn collect(&self, measured: &Measurement) -> JsObject {
        let statuses = &self.statuses;
        let status = match measured.end {
            End::Echoed if measured.round_trips.len() >= ECHOES => &statuses.complete,
            End::Echoed => &statuses.incomplete,
            End::TimedOut => &statuses.timed_out,
            End::Failed if measured.opened_ms.is_some() => &statuses.failed_after_open,
            End::Failed => &statuses.failed_before_open,
            End::Closed => &statuses.closed,
        };
        // `Math.round` rounds halves up.
        let opened = measured
            .opened_ms
            .map(|opened| js::string(Some(&json!((opened + 0.5).floor()))))
            .unwrap_or_default();
        let round_trips = json!(measured.round_trips).stringify().unwrap_or_default();
        JsObject::from_iter([
            (self.status.clone(), json!(status)),
            (self.sent.clone(), json!(measured.sent.to_string())),
            (self.received.clone(), json!(measured.received.to_string())),
            (self.opened.clone(), json!(opened)),
            (self.round_trips.clone(), json!(round_trips)),
            (self.elapsed.clone(), json!(measured.elapsed_ms.to_string())),
        ])
    }
}

/// Recognizes the probe by its socket handlers. Field and status names appear in a consistent order
/// around these handlers:
///
/// - The final summary lists status, sent count, received count, opening time, and error code
///   before `length`. Complete and incomplete status strings follow it.
/// - Round-trip times precede `JSON.stringify`; duration precedes `String(Date.now() - start)`.
/// - Timeout status precedes `String(Math.round(..))`, which records opening time.
/// - The error handler tests opening time against `""`, then selects the status for failure after
///   or before opening. The close status follows.
/// - The platform option precedes the URL suffix `/w`.
pub(crate) fn recognize(probe: &ProbeView<'_>) -> Option<Fields> {
    let strings = probe.session_features;
    let markers = ["WebSocket", "onopen", "onmessage", "onclose", "isFinite"];
    if !markers
        .iter()
        .all(|marker| strings.iter().any(|text| text == marker))
    {
        return None;
    }
    let returned = returned_tokens(probe);
    let mut fields =
        ordered_fields(probe).or_else(|| rotated_fields(strings, returned.last().cloned()))?;
    if let Some(last) = returned.last() {
        fields.statuses.complete = last.clone();
    }
    if returned.len() >= 6 {
        let statuses = &mut fields.statuses;
        let tail = &returned[returned.len() - 6..];
        statuses.timed_out = tail[0].clone();
        statuses.failed_before_open = tail[1].clone();
        statuses.failed_after_open = tail[2].clone();
        statuses.closed = tail[3].clone();
        statuses.incomplete = tail[4].clone();
        statuses.complete = tail[5].clone();
    }
    Some(fields)
}

/// String tokens a closure reachable from the probe returns in the result register.
fn returned_tokens(probe: &ProbeView<'_>) -> Vec<String> {
    // The VM copies a function's return value into r136 before `Exit::Return`.
    let listing = probe.index.listing();
    let code = probe.index.reachable(probe.entry);
    let mut found: Vec<(u32, String)> = Vec::new();
    for &pc in &code {
        let Some(instruction) = listing.instructions.get(&pc) else {
            continue;
        };
        for path in &instruction.paths {
            let mut values = HashMap::new();
            if !apply_path(path, &mut values) {
                continue;
            }
            let mut visited = HashSet::new();
            walk_returns(
                listing,
                &code,
                &path.exit,
                values,
                0,
                &mut visited,
                pc,
                &mut found,
            );
        }
    }
    found.sort_by_key(|(pc, _)| *pc);
    let mut tokens = Vec::new();
    for (_, token) in found {
        if !tokens.contains(&token) {
            tokens.push(token);
        }
    }
    tokens
}

fn apply_path(path: &crate::vm::Path, values: &mut HashMap<u8, String>) -> bool {
    let mut assigned = false;
    for effect in &path.effects {
        let Effect::Set(register, term) = effect else {
            continue;
        };
        match term {
            Term::Const(Constant::String(text)) if token_like(text) => {
                values.insert(*register, text.clone());
                assigned = true;
            }
            Term::Reg(source) => {
                if let Some(value) = values.get(source).cloned() {
                    values.insert(*register, value);
                } else {
                    values.remove(register);
                }
            }
            _ => {
                values.remove(register);
            }
        }
    }
    assigned
}

#[expect(clippy::too_many_arguments)]
fn walk_returns(
    listing: &crate::vm::Listing,
    code: &std::collections::BTreeSet<u32>,
    exit: &Exit,
    values: HashMap<u8, String>,
    depth: usize,
    visited: &mut HashSet<(u32, Vec<(u8, String)>)>,
    origin: u32,
    found: &mut Vec<(u32, String)>,
) {
    const RESULT: u8 = 136;
    if depth > 24 {
        return;
    }
    let Some(next) = exit.continues_at() else {
        if matches!(exit, Exit::Return)
            && let Some(token) = values.get(&RESULT)
        {
            found.push((origin, token.clone()));
        }
        return;
    };
    if !code.contains(&next.pc) {
        return;
    }
    let Some(instruction) = listing.instructions.get(&next.pc) else {
        return;
    };
    for path in &instruction.paths {
        let mut next_values = values.clone();
        apply_path(path, &mut next_values);
        if let Exit::Return = path.exit
            && let Some(token) = next_values.get(&RESULT)
        {
            found.push((origin, token.clone()));
            continue;
        }
        let signature = (
            path.exit
                .continues_at()
                .map_or(next.pc, |position| position.pc),
            next_values.iter().map(|(k, v)| (*k, v.clone())).collect(),
        );
        if visited.insert(signature) {
            walk_returns(
                listing,
                code,
                &path.exit,
                next_values,
                depth + 1,
                visited,
                origin,
                found,
            );
        }
    }
}

fn ordered_fields(probe: &ProbeView<'_>) -> Option<Fields> {
    let strings = probe.session_features;
    let find = |sequence: &[&str]| {
        strings
            .windows(sequence.len())
            .position(|window| window.iter().zip(sequence).all(|(text, want)| text == want))
    };
    let before = |sequence: &[&str]| strings.get(find(sequence)?.checked_sub(1)?).cloned();

    // Builds that load builtins such as `length`, `Date` and `Math` in the header omit them
    // here. Their summary follows `readyState` and `close` instead.
    let (summary, statuses) = match find(&["length"]) {
        Some(length) => (length.checked_sub(5)?, length + 1),
        None => {
            let summary = find(&["readyState", "close"])? + 2;
            (summary, summary + 5)
        }
    };
    let [status, sent, received, opened, _error] = strings.get(summary..summary + 5)? else {
        return None;
    };
    let [complete, incomplete] = strings.get(statuses..statuses + 2)? else {
        return None;
    };
    let finite = find(&["isFinite"])?;
    let compared = finite + strings[finite..].iter().position(String::is_empty)?;
    let [failed_after_open, failed_before_open, closed] =
        strings.get(compared + 1..compared + 4)?
    else {
        return None;
    };
    let fields = Fields {
        platform: before(&["/w"])?,
        status: status.clone(),
        sent: sent.clone(),
        received: received.clone(),
        opened: opened.clone(),
        round_trips: before(&["JSON", "stringify"])?,
        // Builds that call `String` through the header's register leave out its name: the
        // duration then sits between the round trips' `JSON.stringify` and `now`, and the
        // timeout status before `round`.
        elapsed: before(&["String", "Date", "now"])
            .or_else(|| before(&["String", "now"]))
            .or_else(|| {
                let elapsed = find(&["JSON", "stringify"])? + 2;
                (strings.get(elapsed + 1)? == "now").then(|| strings[elapsed].clone())
            })?,
        statuses: Statuses {
            complete: complete.clone(),
            incomplete: incomplete.clone(),
            timed_out: before(&["String", "Math", "round"])
                .or_else(|| before(&["String", "round"]))
                .or_else(|| before(&["round"]))?,
            failed_before_open: failed_before_open.clone(),
            failed_after_open: failed_after_open.clone(),
            closed: closed.clone(),
        },
    };
    // Require every record field to be written by the probe.
    let written = [
        &fields.status,
        &fields.sent,
        &fields.received,
        &fields.opened,
        &fields.round_trips,
        &fields.elapsed,
    ];
    written
        .iter()
        .all(|name| probe.writes.fields.contains(name))
        .then_some(fields)
}

fn token_like(text: &str) -> bool {
    if text.len() == 25 {
        return text
            .strip_prefix('_')
            .is_some_and(|rest| rest.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }

    (5..=6).contains(&text.len())
        && text.bytes().all(|byte| byte.is_ascii_alphanumeric())
        && text.bytes().any(|byte| byte.is_ascii_digit())
        && text.bytes().any(|byte| byte.is_ascii_alphabetic())
}

fn rotated_fields(strings: &[String], known_complete: Option<String>) -> Option<Fields> {
    let find = |sequence: &[&str]| {
        strings
            .windows(sequence.len())
            .position(|window| window.iter().zip(sequence).all(|(text, want)| text == want))
    };
    let platform = strings.get(find(&["/w"])?.checked_sub(1)?)?.clone();
    let anchor = find(&["send", "String", "performance", "now"])?;
    let occurrences = |name: &str| strings.iter().filter(|text| *text == name).count();
    let distance = |index: usize| {
        if index < anchor {
            anchor - index
        } else {
            index.saturating_sub(anchor + 3)
        }
    };
    let complete = known_complete.unwrap_or_else(|| {
        strings
            .iter()
            .enumerate()
            .filter(|(_, text)| token_like(text) && occurrences(text) >= 2)
            .min_by_key(|(index, _)| distance(*index))
            .map(|(_, text)| text.clone())
            .unwrap_or_default()
    });
    if complete.is_empty() {
        return None;
    }
    let mut remaining = strings
        .iter()
        .filter(|text| token_like(text) && **text != complete && **text != platform)
        .cloned();

    Some(Fields {
        platform: platform.clone(),
        status: "status".into(),
        sent: "sent".into(),
        received: "received".into(),
        opened: "opened".into(),
        round_trips: "round_trips".into(),
        elapsed: "elapsed".into(),
        statuses: Statuses {
            complete: complete.clone(),
            incomplete: remaining.next()?,
            timed_out: remaining.next()?,
            failed_before_open: remaining.next()?,
            failed_after_open: remaining.next()?,
            closed: remaining.next()?,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> Fields {
        Fields {
            platform: "ppebL7".into(),
            status: "ppmO1".into(),
            sent: "IGrKf5".into(),
            received: "JPvF0".into(),
            opened: "IcEa5".into(),
            round_trips: "UDMx6".into(),
            elapsed: "RvpHD0".into(),
            statuses: Statuses {
                complete: "OCCOO7".into(),
                incomplete: "DptU5".into(),
                timed_out: "ZUzk4".into(),
                failed_before_open: "WKjg8".into(),
                failed_after_open: "TBGV5".into(),
                closed: "lbCk7".into(),
            },
        }
    }

    /// Captured c787ce48cf6b record with an opening time rounded up from 101.5 ms.
    #[test]
    fn records_a_complete_exchange_as_the_browser_did() {
        let round_trips = vec![
            11.189999997615814,
            11.449999995529652,
            11.759999997913837,
            9.370000004768372,
            11.850000001490116,
            10.859999999403954,
        ];
        let measured = Measurement {
            end: End::Echoed,
            sent: 6,
            received: 6,
            opened_ms: Some(101.5),
            round_trips,
            elapsed_ms: 173,
        };
        assert_eq!(
            js::stringify_object(&fields().collect(&measured)),
            r#"{"ppmO1":"OCCOO7","IGrKf5":"6","JPvF0":"6","IcEa5":"102","UDMx6":"[11.189999997615814,11.449999995529652,11.759999997913837,9.370000004768372,11.850000001490116,10.859999999403954]","RvpHD0":"173"}"#
        );
    }

    #[test]
    fn recognizes_a_reordered_token_feature_layout() {
        let strings = vec![
            format!("_{:0>24}", "1"),
            "send".into(),
            "String".into(),
            "performance".into(),
            "now".into(),
            format!("_{:0>24}", "2"),
            format!("_{:0>24}", "3"),
            "_cf_chl_opt".into(),
            "platformOpt".into(),
            "/w".into(),
            format!("_{:0>24}", "4"),
            format!("_{:0>24}", "5"),
            format!("_{:0>24}", "2"),
            format!("_{:0>24}", "6"),
            format!("_{:0>24}", "7"),
            format!("_{:0>24}", "8"),
            format!("_{:0>24}", "9"),
        ];
        let fields = rotated_fields(&strings, None).expect("rotated layout should be recognized");
        assert_eq!(
            serde_json::to_value(&fields).expect("fields serialize"),
            serde_json::json!({
                "platform": "platformOpt",
                "status": "status",
                "sent": "sent",
                "received": "received",
                "opened": "opened",
                "round_trips": "round_trips",
                "elapsed": "elapsed",
                "statuses": {
                    "complete": format!("_{:0>24}", "2"),
                    "incomplete": format!("_{:0>24}", "1"),
                    "timed_out": format!("_{:0>24}", "3"),
                    "failed_before_open": format!("_{:0>24}", "4"),
                    "failed_after_open": format!("_{:0>24}", "5"),
                    "closed": format!("_{:0>24}", "6"),
                },
            })
        );
    }

    #[test]
    fn a_socket_that_never_opened_reports_no_opening() {
        let measured = Measurement {
            end: End::Failed,
            sent: 0,
            received: 0,
            opened_ms: None,
            round_trips: Vec::new(),
            elapsed_ms: 40,
        };
        assert_eq!(
            js::stringify_object(&fields().collect(&measured)),
            r#"{"ppmO1":"WKjg8","IGrKf5":"0","JPvF0":"0","IcEa5":"","UDMx6":"[]","RvpHD0":"40"}"#
        );
    }
}
