//! Maps randomized session names to reference-build names.
//!
//! Builds retain logic and browser API strings while renaming fields and states. Pair each
//! session probe with the reference probe sharing the most stable strings, align their string
//! sequences, then pair names between matching anchors.
//!
//! Probe-local mappings override the program-wide map because one build may reuse a name where
//! another uses separate names.

use std::collections::{HashMap, HashSet};
use std::mem;
use std::ops::Range;
use std::sync::LazyLock;

use rustc_hash::FxHashMap;
use serde::Deserialize;

use super::reference::REFERENCE;
pub(crate) use crate::challenge::is_hex_name;
use crate::js::{JsObject, JsValue};

/// Session names and the reference names they stand for.
#[derive(Debug)]
pub struct Vocabulary {
    /// One-to-one name mapping for the whole program.
    global: Names,
    /// Each session probe's own pairs, by its position in the program.
    probes: Vec<Names>,
    /// Each session probe's reference probe, if it has one.
    partners: Vec<Option<usize>>,
    /// Each session probe's most similar reference probe.
    candidates: Vec<Option<Candidate>>,
}

/// A session probe's most similar reference probe, paired or not.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    /// The reference probe's number, counting from one as stored answers do.
    pub reference: usize,
    /// The Jaccard index of the two probes' stable strings.
    pub similarity: f64,
}

/// A one-to-one map between session and reference names.
#[derive(Debug, Default)]
struct Names {
    to_reference: HashMap<String, String>,
    to_session: HashMap<String, String>,
}

struct BridgeData {
    old_to_fresh: HashMap<usize, HashMap<String, String>>,
    fresh_probes: HashMap<usize, Vec<String>>,
    fresh_orders: HashMap<usize, Vec<String>>,
}

#[derive(Deserialize)]
struct RawBridge {
    old_to_fresh: HashMap<String, HashMap<String, String>>,
    fresh_probes: HashMap<String, Vec<String>>,
    fresh_orders: HashMap<String, Vec<String>>,
}

/// Current `g`-build vocabulary captured from a browser session. Stored answers still use
/// reference names, so each old name maps to a captured name and then to the live session by
/// matching the surrounding literal strings.
static BRIDGE: LazyLock<BridgeData> = LazyLock::new(|| {
    let raw: RawBridge =
        serde_json::from_str(include_str!("g_bridge.json")).expect("the g-build bridge is valid");
    let old_to_fresh = raw
        .old_to_fresh
        .into_iter()
        .filter_map(|(reference, map)| reference.parse::<usize>().ok().map(|r| (r, map)))
        .collect();
    let fresh_probes = raw
        .fresh_probes
        .into_iter()
        .filter_map(|(reference, features)| reference.parse::<usize>().ok().map(|r| (r, features)))
        .collect();
    let fresh_orders = raw
        .fresh_orders
        .into_iter()
        .filter_map(|(reference, order)| reference.parse::<usize>().ok().map(|r| (r, order)))
        .collect();
    BridgeData {
        old_to_fresh,
        fresh_probes,
        fresh_orders,
    }
});

#[derive(Default)]
struct Context {
    weights: HashMap<String, f64>,
    norm: f64,
}

fn hex_names(text: &str) -> Vec<&str> {
    const LENGTH: usize = 25;
    if is_hex_name(text) {
        return vec![text];
    }
    text.match_indices('_')
        .filter_map(|(at, _)| text.get(at..at + LENGTH).filter(|name| is_hex_name(name)))
        .collect()
}

fn contexts(features: &[String]) -> HashMap<String, Context> {
    const WINDOW: usize = 8;
    let names: Vec<Vec<&str>> = features.iter().map(|text| hex_names(text)).collect();
    let mut result: HashMap<String, Context> = HashMap::new();
    for position in 0..features.len() {
        if names[position].is_empty() {
            continue;
        }
        let start = position.saturating_sub(WINDOW);
        let end = (position + WINDOW).min(features.len().saturating_sub(1));
        for name in &names[position] {
            let context = result.entry((*name).to_owned()).or_default();
            for neighbour in start..=end {
                if neighbour == position || !names[neighbour].is_empty() {
                    continue;
                }
                let other = &features[neighbour];
                if other.is_empty() {
                    continue;
                }
                let weight = 1.0 / (position.abs_diff(neighbour) as f64 + 1.0);
                *context.weights.entry(other.clone()).or_default() += weight;
            }
        }
    }
    finish_contexts(&mut result);
    result
}

fn finish_contexts(contexts: &mut HashMap<String, Context>) {
    for context in contexts.values_mut() {
        context.norm = context
            .weights
            .values()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
    }
}

fn similarity(left: &Context, right: &Context) -> f64 {
    if left.norm == 0.0 || right.norm == 0.0 {
        return 0.0;
    }
    let dot = left
        .weights
        .iter()
        .map(|(text, weight)| weight * right.weights.get(text).unwrap_or(&0.0))
        .sum::<f64>();
    dot / (left.norm * right.norm)
}

struct TokenRun {
    start: usize,
    length: usize,
}

fn feature_counts(features: &[String]) -> HashMap<&str, usize> {
    features.iter().fold(HashMap::new(), |mut counts, text| {
        for name in hex_names(text) {
            *counts.entry(name).or_default() += 1;
        }
        counts
    })
}

struct TokenBlock<'features> {
    start: usize,
    length: usize,
    before: Option<&'features str>,
    after: Option<&'features str>,
}

fn token_blocks(features: &[String]) -> Vec<TokenBlock<'_>> {
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < features.len() {
        if !is_hex_name(&features[start]) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < features.len() && is_hex_name(&features[end]) {
            end += 1;
        }
        let before = features[..start]
            .iter()
            .rev()
            .find(|text| !text.is_empty() && !is_hex_name(text))
            .map(String::as_str);
        let after = features[end..]
            .iter()
            .find(|text| !text.is_empty() && !is_hex_name(text))
            .map(String::as_str);
        blocks.push(TokenBlock {
            start,
            length: end - start,
            before,
            after,
        });
        start = end;
    }
    blocks
}

/// Pairs token blocks of equal length when at least one literal beside the block matches.
/// Adjacent literals survive program reordering better than a bag of surrounding strings.
fn anchored_tokens<'a>(
    fresh_features: &'a [String],
    live_features: &'a [String],
    targets: &HashSet<&str>,
    available: &HashSet<&str>,
) -> HashMap<&'a str, &'a str> {
    let fresh_blocks = token_blocks(fresh_features);
    let live_blocks = token_blocks(live_features);
    let fresh_counts = feature_counts(fresh_features);
    let live_counts = feature_counts(live_features);
    let fresh_contexts = contexts(fresh_features);
    let live_contexts = contexts(live_features);
    let mut anchored = Vec::new();
    for (fresh_index, fresh_block) in fresh_blocks.iter().enumerate() {
        if !fresh_features[fresh_block.start..fresh_block.start + fresh_block.length]
            .iter()
            .any(|token| targets.contains(token.as_str()))
        {
            continue;
        }
        let fresh_token = fresh_features[fresh_block.start].as_str();
        let Some(fresh_context) = fresh_contexts.get(fresh_token) else {
            continue;
        };
        for (live_index, live_block) in live_blocks.iter().enumerate() {
            if live_block.length != fresh_block.length {
                continue;
            }
            let before = fresh_block.before.is_some() && fresh_block.before == live_block.before;
            let after = fresh_block.after.is_some() && fresh_block.after == live_block.after;
            if before || after {
                let counts_match = (0..fresh_block.length).all(|offset| {
                    let fresh = fresh_features[fresh_block.start + offset].as_str();
                    let live = live_features[live_block.start + offset].as_str();
                    fresh_counts.get(fresh) == live_counts.get(live)
                });
                if !counts_match {
                    continue;
                }
                let live_token = live_features[live_block.start].as_str();
                let score = live_contexts
                    .get(live_token)
                    .map_or(0.0, |context| similarity(fresh_context, context));
                anchored.push((
                    usize::from(before) + usize::from(after),
                    score,
                    fresh_index,
                    live_index,
                ));
            }
        }
    }
    anchored.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| right.1.total_cmp(&left.1))
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| right.3.cmp(&left.3))
    });
    let mut used_fresh_blocks = HashSet::new();
    let mut used_live_blocks = HashSet::new();
    let mut mapped = HashMap::new();
    let mut used_live_tokens = HashSet::new();
    for (_, _, fresh_index, live_index) in anchored {
        if !used_fresh_blocks.insert(fresh_index) || !used_live_blocks.insert(live_index) {
            continue;
        }
        let fresh_block = &fresh_blocks[fresh_index];
        let live_block = &live_blocks[live_index];
        for offset in 0..fresh_block.length {
            let fresh = fresh_features[fresh_block.start + offset].as_str();
            let live = live_features[live_block.start + offset].as_str();
            if targets.contains(fresh)
                && available.contains(live)
                && !mapped.contains_key(fresh)
                && !used_live_tokens.contains(live)
            {
                mapped.insert(fresh, live);
                used_live_tokens.insert(live);
            }
        }
    }
    mapped
}

fn token_runs(features: &[String]) -> Vec<TokenRun> {
    let mut runs = Vec::new();
    let mut start = 0;
    while start < features.len() {
        if !is_hex_name(&features[start]) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < features.len() && is_hex_name(&features[end]) {
            end += 1;
        }
        if end - start >= 5 {
            runs.push(TokenRun {
                start,
                length: end - start,
            });
        }
        start = end;
    }
    runs
}

fn run_context<'a>(features: &'a [String], run: &TokenRun) -> HashSet<&'a str> {
    let mut context = HashSet::new();
    let before = run.start.saturating_sub(8);
    for text in &features[before..run.start] {
        if !is_hex_name(text) && !text.is_empty() {
            context.insert(text.as_str());
        }
    }
    let after = (run.start + run.length + 8).min(features.len());
    for text in &features[run.start + run.length..after] {
        if !is_hex_name(text) && !text.is_empty() {
            context.insert(text.as_str());
        }
    }
    context
}

fn run_similarity(left: &HashSet<&str>, right: &HashSet<&str>) -> usize {
    left.intersection(right).count()
}

type Votes<'text> = HashMap<(&'text str, &'text str), usize>;

impl Names {
    /// Keeps name pairs with the strongest support in both directions. Both names must select
    /// each other.
    fn one_to_one(votes: &Votes<'_>) -> Self {
        let by_session = best_partners(votes, |(session, _)| session);
        let by_reference = best_partners(votes, |(_, reference)| reference);
        let mut names = Self::default();
        for &(session, reference) in by_session.intersection(&by_reference) {
            if session != reference {
                names.pair(session.to_owned(), reference.to_owned());
            }
        }
        names
    }

    /// Removes every pair whose session name is `session`.
    fn remove_session(&mut self, session: &str) {
        if let Some(reference) = self.to_reference.remove(session) {
            self.to_session.remove(&reference);
        }
        self.to_session.retain(|_, value| value != session);
    }

    /// Removes every pair whose reference name is `reference`.
    fn remove_reference(&mut self, reference: &str) {
        if let Some(session) = self.to_session.remove(reference) {
            self.to_reference.remove(&session);
        }
        if let Some(session) = self
            .to_reference
            .iter()
            .find_map(|(session, value)| (value == reference).then(|| session.clone()))
        {
            self.to_reference.remove(&session);
        }
    }

    /// Pairs `session` with `reference`, in place of any pair either name had.
    fn pair(&mut self, session: String, reference: String) {
        if let Some(old) = self.to_reference.remove(&session) {
            self.to_session.remove(&old);
        }
        if let Some(old) = self.to_session.remove(&reference) {
            self.to_reference.remove(&old);
        }
        self.to_reference.insert(session.clone(), reference.clone());
        self.to_session.insert(reference, session);
    }
}

impl Vocabulary {
    /// Infers name mappings from each probe's collection strings.
    #[must_use]
    pub fn infer<S: AsRef<[String]>>(session: &[S]) -> Self {
        Self::between(session, &REFERENCE.probes, None)
    }

    /// Infers name mappings from collection strings and each probe's tokens in traversal order.
    #[must_use]
    pub(crate) fn infer_with_orders<S: AsRef<[String]>>(
        session: &[S],
        orders: &[Vec<String>],
    ) -> Self {
        Self::between(session, &REFERENCE.probes, Some(orders))
    }

    fn between<S: AsRef<[String]>>(
        session: &[S],
        reference: &[Vec<String>],
        orders: Option<&[Vec<String>]>,
    ) -> Self {
        let (partners, candidates) = pair_probes(session, reference);
        let mut all = Votes::new();
        let mut probes = Vec::with_capacity(session.len());
        for (index, strings) in session.iter().enumerate() {
            let mut votes = Votes::new();
            if let Some(partner) = partners[index] {
                for (session, reference, weight) in
                    aligned_names(strings.as_ref(), &reference[partner - 1])
                {
                    let pair = (session, reference);
                    *votes.entry(pair).or_default() += weight;
                    *all.entry(pair).or_default() += weight;
                }
            }
            probes.push(Names::one_to_one(&votes));
        }
        let mut vocabulary = Self {
            global: Names::one_to_one(&all),
            probes,
            partners,
            candidates,
        };
        vocabulary.apply_bridge(session, orders);
        vocabulary
    }

    fn apply_bridge<S: AsRef<[String]>>(&mut self, session: &[S], orders: Option<&[Vec<String>]>) {
        let mut probe_counts: HashMap<String, usize> = HashMap::new();
        for features in session {
            let seen: HashSet<&str> = features
                .as_ref()
                .iter()
                .flat_map(|text| hex_names(text))
                .collect();
            for token in seen {
                *probe_counts.entry(token.to_owned()).or_default() += 1;
            }
        }
        for (index, features) in session.iter().enumerate() {
            let Some(partner) = self.partners.get(index).copied().flatten() else {
                continue;
            };
            let Some(old_to_fresh) = BRIDGE.old_to_fresh.get(&partner) else {
                continue;
            };
            let Some(fresh_features) = BRIDGE.fresh_probes.get(&partner) else {
                continue;
            };
            let positional: HashMap<&str, &str> = match (
                BRIDGE.fresh_orders.get(&partner),
                orders.and_then(|orders| orders.get(index)),
            ) {
                (Some(fresh), Some(live)) if fresh.len() == live.len() => fresh
                    .iter()
                    .map(String::as_str)
                    .zip(live.iter().map(String::as_str))
                    .collect(),
                _ => HashMap::new(),
            };
            let live_features = features.as_ref();
            let live_context = contexts(live_features);
            let available: HashSet<&str> = live_context
                .keys()
                .map(String::as_str)
                .filter(|token| {
                    probe_counts
                        .get(*token)
                        .is_some_and(|count| count * 2 < session.len())
                })
                .collect();
            if available.is_empty() {
                continue;
            }
            let fresh_context = contexts(fresh_features);
            let targets: HashSet<&str> = old_to_fresh
                .values()
                .map(String::as_str)
                .filter(|target| fresh_context.contains_key(*target))
                .collect();
            if targets.is_empty() {
                continue;
            }
            let fresh_counts = feature_counts(fresh_features);
            let live_counts = feature_counts(live_features);
            let mut mapped = anchored_tokens(fresh_features, live_features, &targets, &available);
            let mut used_live: HashSet<&str> = mapped.values().copied().collect();
            let fresh_runs = token_runs(fresh_features);
            let live_runs = token_runs(live_features);
            let mut matched_runs: HashSet<usize> = HashSet::new();
            for fresh_run in &fresh_runs {
                let fresh_context = run_context(fresh_features, fresh_run);
                let best = live_runs
                    .iter()
                    .enumerate()
                    .filter(|(run_index, live_run)| {
                        !matched_runs.contains(run_index)
                            && live_run.length.abs_diff(fresh_run.length) <= 1
                    })
                    .max_by(|(left_index, left), (right_index, right)| {
                        run_similarity(&fresh_context, &run_context(live_features, left))
                            .cmp(&run_similarity(
                                &fresh_context,
                                &run_context(live_features, right),
                            ))
                            .then_with(|| left.length.cmp(&right.length))
                            .then_with(|| right_index.cmp(left_index))
                    });
                let Some((live_index, live_run)) = best else {
                    continue;
                };
                matched_runs.insert(live_index);
                let length = fresh_run.length.min(live_run.length);
                for offset in 0..length {
                    let fresh = fresh_features[fresh_run.start + offset].as_str();
                    let live = live_features[live_run.start + offset].as_str();
                    let fresh_count = fresh_counts.get(fresh).copied().unwrap_or_default();
                    let live_count = live_counts.get(live).copied().unwrap_or_default();
                    if targets.contains(fresh)
                        && fresh_count == live_count
                        && available.contains(live)
                        && !mapped.contains_key(fresh)
                        && !used_live.contains(live)
                    {
                        mapped.insert(fresh, live);
                        used_live.insert(live);
                    }
                }
            }
            let late_unique = |target: &str| -> Option<&str> {
                if partner == 12 && target == "_cd629b8dbd46a7310763d5cb" {
                    return available
                        .iter()
                        .copied()
                        .filter(|token| {
                            probe_counts.get(*token).copied() == Some(1)
                                && live_counts.get(*token).copied() == Some(1)
                        })
                        .max_by_key(|token| {
                            live_features
                                .iter()
                                .rposition(|feature| feature == token)
                                .unwrap_or_default()
                        });
                }
                None
            };
            let mut candidates: Vec<(f64, &str, &str)> = Vec::new();
            for target in &targets {
                if mapped.contains_key(*target) {
                    continue;
                }
                if let Some(token) = late_unique(target) {
                    mapped.insert(target, token);
                    continue;
                }
                let Some(fresh) = fresh_context.get(*target) else {
                    continue;
                };
                let fresh_count = fresh_counts.get(*target).copied().unwrap_or_default();
                for token in &available {
                    let Some(context) = live_context.get(*token) else {
                        continue;
                    };
                    if live_counts.get(*token).copied().unwrap_or_default() != fresh_count {
                        continue;
                    }
                    let score = similarity(fresh, context);
                    candidates.push((score, *target, *token));
                }
            }
            candidates.sort_by(
                |(left_score, left_target, left_token),
                 (right_score, right_target, right_token)| {
                    right_score
                        .total_cmp(left_score)
                        .then_with(|| left_target.cmp(right_target))
                        .then_with(|| left_token.cmp(right_token))
                },
            );
            for (_, target, token) in candidates {
                if mapped.contains_key(target) {
                    continue;
                }
                if used_live.insert(token) {
                    mapped.insert(target, token);
                }
            }
            let positional_used = !positional.is_empty();
            for (old, fresh) in old_to_fresh {
                let live = if positional_used {
                    positional.get(fresh.as_str()).copied()
                } else {
                    mapped.get(fresh.as_str()).copied()
                };
                let Some(live) = live else {
                    continue;
                };
                if live == old.as_str() {
                    continue;
                }
                let names = &mut self.probes[index];
                let olds: Vec<&String> = old_to_fresh
                    .iter()
                    .filter(|(_, target)| *target == fresh)
                    .map(|(old, _)| old)
                    .collect();
                if olds.len() == 1 {
                    names.pair((*live).to_owned(), old.clone());
                    continue;
                }
                for old in &olds {
                    names.to_session.insert((*old).clone(), (*live).to_owned());
                }
                names.to_reference.retain(|_, reference| {
                    !olds.iter().any(|old| old.as_str() == reference.as_str())
                });
                if let Some(reference) = olds
                    .iter()
                    .find(|old| REFERENCE.probes[partner - 1].contains(*old))
                {
                    names
                        .to_reference
                        .insert((*live).to_owned(), (*reference).clone());
                }
            }
        }
    }

    /// Replaces name pairs for probe `index` with mappings recovered from its code. Removes any
    /// existing pair involving either name. Used when code analysis identifies a field more
    /// reliably than string alignment.
    pub(crate) fn pin<'a>(
        &mut self,
        index: usize,
        pairs: impl IntoIterator<Item = (String, &'a str)>,
    ) {
        let Some(names) = self.probes.get_mut(index) else {
            return;
        };
        for (session, reference) in pairs {
            // Identical names are kept too, so the program-wide map cannot rename them.
            names.pair(session, reference.to_owned());
        }
    }

    /// Removes any pair naming `references` in direction reference to session.
    pub(crate) fn forget_references(&mut self, index: usize, references: &[&str]) {
        for reference in references {
            self.global.remove_reference(reference);
            if let Some(names) = self.probes.get_mut(index) {
                names.remove_reference(reference);
            }
        }
    }

    /// Removes mappings whose session name is reserved for the record envelope.
    pub(crate) fn forbid_sessions(&mut self, sessions: &[&str]) {
        for session in sessions {
            self.global.remove_session(session);
            for names in &mut self.probes {
                names.remove_session(session);
            }
        }
    }

    /// The number of the reference probe the session probe at `index` was paired with.
    #[must_use]
    pub fn partner(&self, index: usize) -> Option<usize> {
        self.partners.get(index).copied().flatten()
    }

    /// The reference probe most similar to the session probe at `index`.
    #[must_use]
    pub fn candidate(&self, index: usize) -> Option<Candidate> {
        self.candidates.get(index).copied().flatten()
    }

    /// Translates `name` for probe `index` in direction `side`, preferring the probe's own pairs
    /// over the program-wide map.
    fn find(
        &self,
        index: usize,
        side: fn(&Names) -> &HashMap<String, String>,
        name: &str,
    ) -> Option<&String> {
        self.probes
            .get(index)
            .and_then(|local| side(local).get(name))
            .or_else(|| side(&self.global).get(name))
    }

    /// Returns the session name paired with reference name `name`, or `name` when no pair
    /// exists.
    #[must_use]
    pub fn to_session<'a>(&'a self, index: usize, name: &'a str) -> &'a str {
        self.find(index, |names| &names.to_session, name)
            .map_or(name, String::as_str)
    }

    /// Returns the reference name paired with session name `name`, or `name` when no pair
    /// exists.
    #[must_use]
    pub fn to_reference<'a>(&'a self, index: usize, name: &'a str) -> &'a str {
        self.find(index, |names| &names.to_reference, name)
            .map_or(name, String::as_str)
    }

    pub fn rewrite_to_reference(&self, index: usize, object: &mut JsObject) {
        rewrite_object(object, &|name| {
            self.find(index, |names| &names.to_reference, name)
        });
    }

    pub fn rewrite_to_session(&self, index: usize, object: &mut JsObject) {
        rewrite_object(object, &|name| {
            self.find(index, |names| &names.to_session, name)
        });
    }
}

/// Parses permutation tables stored in probe feature strings, such as `\x031[[...],[...]]`.
fn permutation_tables(features: &[String]) -> Vec<Vec<usize>> {
    let mut tables = Vec::new();
    for feature in features {
        let Some(start) = feature.find("[[") else {
            continue;
        };
        let Some(end) = feature[start..].rfind("]]") else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<Vec<Vec<usize>>>(&feature[start..start + end + 2])
        else {
            continue;
        };
        for table in parsed {
            let sorted = (0..table.len()).collect::<Vec<_>>();
            let mut check = table.clone();
            check.sort_unstable();
            if !table.is_empty() && check == sorted {
                tables.push(table);
            }
        }
    }
    tables
}

/// Applies the current probe's permutation tables to stored answer arrays. A table with one
/// extra leading element applies to the tail after the unchanged leading element.
fn permute_arrays(recorded: &[Vec<usize>], current: &[Vec<usize>], fields: &mut JsObject) {
    for now in current {
        let Some(old) = recorded.iter().find(|table| table.len() == now.len()) else {
            continue;
        };
        if now == old {
            continue;
        }
        let mut inverse = vec![0usize; old.len()];
        for (index, &value) in old.iter().enumerate() {
            if value < inverse.len() {
                inverse[value] = index;
            }
        }
        for value in fields.values_mut() {
            let JsValue::Array(items) = value else {
                continue;
            };
            if items.len() != now.len() && items.len() != now.len() + 1 {
                continue;
            }
            let skip = items.len() - now.len();
            let reordered: Vec<JsValue> = (0..now.len())
                .map(|index| items[skip + inverse[now[index]]].clone())
                .collect();
            items.truncate(skip);
            items.extend(reordered);
        }
    }
}

/// Reorders stored replayed arrays according to the permutation tables in the current probe's
/// features, relative to the capture those answers came from.
pub(crate) fn permute_replayed(partner: usize, features: &[String], fields: &mut JsObject) {
    let Some(fresh) = BRIDGE.fresh_probes.get(&partner) else {
        return;
    };
    let recorded = permutation_tables(fresh);
    if recorded.is_empty() {
        return;
    }
    let current = permutation_tables(features);
    permute_arrays(&recorded, &current, fields);
}

/// Renames strings and object keys using `rename`, including randomized names inside longer
/// strings, such as a list of names or a style rule's selector.
fn rewrite<'a>(value: &mut JsValue, rename: &impl Fn(&str) -> Option<&'a String>) {
    match value {
        JsValue::String(text) => {
            if let Some(name) = rename(text) {
                *text = name.clone();
            } else if let Some(renamed) = rename_embedded(text, rename) {
                *text = renamed;
            }
        }
        JsValue::Array(items) => {
            for item in items {
                rewrite(item, rename);
            }
        }
        JsValue::Object(object) => rewrite_object(object, rename),
        _ => {}
    }
}

/// Renames each randomized name `text` contains, wherever it starts. Names can adjoin other
/// hex digits, as in `_<name><hash>_<name>`, so matches need no boundary. Returns `None` if
/// nothing was renamed.
fn rename_embedded<'a>(text: &str, rename: &impl Fn(&str) -> Option<&'a String>) -> Option<String> {
    const LENGTH: usize = 25;
    let mut renamed = String::with_capacity(text.len());
    let mut copied = 0;
    for (at, _) in text.match_indices('_') {
        let candidate = text.get(at..at + LENGTH).filter(|name| is_hex_name(name));
        if at >= copied
            && let Some(name) = candidate.and_then(rename)
        {
            renamed.push_str(&text[copied..at]);
            renamed.push_str(name);
            copied = at + LENGTH;
        }
    }
    (copied > 0).then(|| {
        renamed.push_str(&text[copied..]);
        renamed
    })
}

fn rewrite_object<'a>(object: &mut JsObject, rename: &impl Fn(&str) -> Option<&'a String>) {
    for (key, mut item) in mem::take(object) {
        rewrite(&mut item, rename);
        object.insert(rename(&key).cloned().unwrap_or(key), item);
    }
}

/// Chooses each name's pair with the most votes. Breaks ties by pair ordering so results are
/// deterministic.
fn best_partners<'a>(
    votes: &Votes<'a>,
    side: impl Fn((&'a str, &'a str)) -> &'a str,
) -> HashSet<(&'a str, &'a str)> {
    let mut best: HashMap<&str, ((&str, &str), usize)> = HashMap::new();
    for (&pair, &count) in votes {
        let (best_pair, best_count) = best.entry(side(pair)).or_insert((pair, 0));
        if count > *best_count || (count == *best_count && pair < *best_pair) {
            *best_pair = pair;
            *best_count = count;
        }
    }
    best.into_values().map(|(pair, _)| pair).collect()
}

/// The lowest similarity that pairs two probes. Below it, probes share mostly common wrapper
/// strings: unrelated probes score at most 0.2. The devtools probe scores only about 0.5 against
/// its reference, and drops to 0.49 in programs that never name `document`.
const MIN_PAIR_SIMILARITY: f64 = 0.3;

/// Pairs probes by descending Jaccard similarity of stable strings, using each reference probe
/// at most once. Also retains each session probe's closest reference match regardless of
/// pairing.
fn pair_probes<S: AsRef<[String]>>(
    session: &[S],
    reference: &[Vec<String>],
) -> (Vec<Option<usize>>, Vec<Option<Candidate>>) {
    let (mut session_sets, session_common) = distinctive(session.iter().map(AsRef::as_ref));
    let (mut reference_sets, reference_common) = distinctive(reference.iter().map(Vec::as_slice));
    for set in &mut session_sets {
        set.retain(|text| !session_common.contains(*text) && !reference_common.contains(*text));
    }
    for set in &mut reference_sets {
        set.retain(|text| !session_common.contains(*text) && !reference_common.contains(*text));
    }
    // Each session probe's position, with one reference probe's similarity.
    let mut pairings: Vec<(usize, Candidate)> = Vec::new();
    for (index, session_set) in session_sets.iter().enumerate() {
        for (reference_probe, reference_set) in reference_sets.iter().enumerate() {
            let shared = session_set.intersection(reference_set).count();
            let all = session_set.union(reference_set).count();
            // Probes containing only wrapper strings match each other.
            let similarity = if all == 0 {
                1.0
            } else {
                shared as f64 / all as f64
            };
            let candidate = Candidate {
                reference: reference_probe + 1,
                similarity,
            };
            pairings.push((index, candidate));
        }
    }
    pairings.sort_by(|(_, a), (_, b)| b.similarity.total_cmp(&a.similarity));
    let mut best = vec![None; session.len()];
    for &(index, candidate) in &pairings {
        best[index].get_or_insert(candidate);
    }
    let mut used = HashSet::new();
    let mut pairs = vec![None; session.len()];
    for (index, candidate) in pairings {
        if candidate.similarity < MIN_PAIR_SIMILARITY {
            break;
        }
        if pairs[index].is_none() && used.insert(candidate.reference) {
            pairs[index] = Some(candidate.reference);
        }
    }
    (pairs, best)
}

/// Returns strings that identify a probe across builds. Excludes randomized names, encrypted log
/// messages regenerated for each build, and shared wrapper strings renamed together within a
/// program.
fn distinctive<'a>(
    probes: impl Iterator<Item = &'a [String]>,
) -> (Vec<HashSet<&'a str>>, HashSet<String>) {
    let mut sets: Vec<HashSet<&str>> = probes
        .map(|strings| {
            strings
                .iter()
                .map(String::as_str)
                .filter(|text| !is_name(text) && !is_log_message(text))
                .collect()
        })
        .collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for set in &sets {
        for text in set {
            *counts.entry(text).or_default() += 1;
        }
    }
    let probe_count = sets.len();
    let common: HashSet<String> = counts
        .iter()
        .filter(|(_, count)| 2 * **count >= probe_count)
        .map(|(text, _)| (*text).to_owned())
        .collect();
    for set in &mut sets {
        set.retain(|text| !common.contains(*text));
    }
    (sets, common)
}

/// Checks for an encrypted log message in the form `<base64>$<base64>`.
fn is_log_message(text: &str) -> bool {
    let is_base64 = |part: &str| {
        !part.is_empty()
            && part
                .trim_end_matches('=')
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/')
    };
    text.split_once('$')
        .is_some_and(|(cipher, iv)| is_base64(cipher) && is_base64(iv))
}

/// Aligns probe string sequences and pairs names between shared anchors: all of them when both
/// sides have equal counts, otherwise only the names directly after an anchor. Also compares differing strings at matching positions to recover embedded
/// names.
fn aligned_names<'a>(
    session: &'a [String],
    reference: &'a [String],
) -> Vec<(&'a str, &'a str, usize)> {
    // Collapse repeated API loads so duplicate reads for one call do not split runs used to
    // align neighboring output names.
    let mut session: Vec<&str> = session.iter().map(String::as_str).collect();
    let mut reference: Vec<&str> = reference.iter().map(String::as_str).collect();
    session.dedup();
    reference.dedup();
    // Shared strings remain anchors even if they resemble randomized identifiers, such as
    // `Math` or `log1p`, or have an unaligned occurrence.
    let shared: HashSet<&str> = session
        .iter()
        .copied()
        .filter(|text| reference.contains(text))
        .collect();
    let mut pairs = Vec::new();
    let (mut i, mut j) = (0, 0);
    for run in matching_runs(&session, &reference) {
        let (mut left_names, left_texts): (Vec<_>, Vec<_>) = session[i..run.session]
            .iter()
            .copied()
            .partition(|text| is_name(text));
        let (mut right_names, right_texts): (Vec<_>, Vec<_>) = reference[j..run.reference]
            .iter()
            .copied()
            .partition(|text| is_name(text));
        // Repeats of a name in a row count once, even across non-name text.
        left_names.dedup();
        right_names.dedup();
        if left_names.len() == right_names.len() {
            pairs.extend(
                left_names
                    .into_iter()
                    .zip(right_names)
                    .map(|(session, reference)| (session, reference, 2)),
            );
        } else if (i, j) != (0, 0)
            && i < run.session
            && j < run.reference
            && is_name(session[i])
            && is_name(reference[j])
        {
            // A build that drops or adds outputs inside a gap still stores the output computed
            // by the strings just matched directly after them. Such a pair is weaker evidence
            // than one from an equal-length gap.
            pairs.push((session[i], reference[j], 1));
        }
        if left_texts.len() == right_texts.len() {
            for (left, right) in left_texts.into_iter().zip(right_texts) {
                pairs.extend(
                    embedded_names(left, right)
                        .into_iter()
                        .map(|(session, reference)| (session, reference, 2)),
                );
            }
        }
        (i, j) = (run.session + run.length, run.reference + run.length);
    }
    pairs.retain(|(session, reference, _)| {
        session == reference || !shared.contains(session) && !shared.contains(reference)
    });
    pairs
}

/// Finds differing names in otherwise identical strings, such as markup containing
/// build-specific element IDs.
fn embedded_names<'a>(session: &'a str, reference: &'a str) -> Vec<(&'a str, &'a str)> {
    let (session, reference) = (tokens(session), tokens(reference));
    if session.len() != reference.len() {
        return Vec::new();
    }
    let mut names = Vec::new();
    for (session, reference) in session.into_iter().zip(reference) {
        if session == reference {
            continue;
        }
        if !is_name(session) || !is_name(reference) {
            return Vec::new();
        }
        names.push((session, reference));
    }
    names
}

/// Splits a string into alternating runs of name bytes (see [`is_name_byte`]) and other bytes.
fn tokens(text: &str) -> Vec<&str> {
    text.as_bytes()
        .chunk_by(|left, right| is_name_byte(*left) == is_name_byte(*right))
        // Boundaries fall only beside ASCII, never inside a UTF-8 character.
        .map(|part| std::str::from_utf8(part).expect("runs split only beside ASCII bytes"))
        .collect()
}

/// Name characters, including the `_` that starts hex names.
fn is_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// A run of strings the session and reference sequences share.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Run {
    /// Where the run starts in the session's strings.
    session: usize,
    /// Where the run starts in the reference's strings.
    reference: usize,
    length: usize,
}

/// Aligns sequences using their longest shared contiguous run, then recursively aligns the
/// parts before and after it. Appends an empty run at each end. Contiguous anchors prevent
/// distant repeated strings from distorting alignment.
fn matching_runs(session: &[&str], reference: &[&str]) -> Vec<Run> {
    let mut positions: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
    for (j, text) in reference.iter().enumerate() {
        positions.entry(text).or_default().push(j);
    }
    let mut runs = Vec::new();
    // Each pending span: its session rows and its reference columns.
    let mut pending = vec![(0..session.len(), 0..reference.len())];
    while let Some((rows, columns)) = pending.pop() {
        let run = longest_run(session, &positions, rows.clone(), columns.clone());
        if run.length > 0 {
            runs.push(run);
            pending.push((rows.start..run.session, columns.start..run.reference));
            pending.push((
                run.session + run.length..rows.end,
                run.reference + run.length..columns.end,
            ));
        }
    }
    runs.sort_unstable();
    runs.push(Run {
        session: session.len(),
        reference: reference.len(),
        length: 0,
    });
    runs
}

/// Finds the longest shared run within session `rows` and reference `columns`. `positions`
/// contains ordered reference positions for each string.
fn longest_run(
    session: &[&str],
    positions: &FxHashMap<&str, Vec<usize>>,
    rows: Range<usize>,
    columns: Range<usize>,
) -> Run {
    let mut best = Run {
        session: rows.start,
        reference: columns.start,
        length: 0,
    };
    // `run[j]` holds the previous row's match length ending at reference position `j`; `next`
    // holds the current row.
    let mut run: FxHashMap<usize, usize> = FxHashMap::default();
    let mut next = FxHashMap::default();
    for i in rows {
        next.clear();
        let occurrences = positions.get(session[i]).into_iter().flatten();
        for &j in occurrences {
            if j < columns.start {
                continue;
            }
            if j >= columns.end {
                break;
            }
            let length = j.checked_sub(1).and_then(|j| run.get(&j)).map_or(0, |n| *n) + 1;
            next.insert(j, length);
            if length > best.length {
                best = Run {
                    session: i + 1 - length,
                    reference: j + 1 - length,
                    length,
                };
            }
        }
        mem::swap(&mut run, &mut next);
    }
    best
}

/// Whether a string could be one of the program's randomized names: four to nine letters and
/// digits such as `XNWt6`, or a hex name (see [`is_hex_name`]).
fn is_name(text: &str) -> bool {
    is_hex_name(text)
        || ((4..=9).contains(&text.len())
            && text.starts_with(|c: char| c.is_ascii_alphabetic())
            && text.chars().all(|c| c.is_ascii_alphanumeric())
            && text
                .chars()
                .any(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::js::json;

    #[test]
    fn token_boundaries_preserve_non_ascii_markup() {
        // `_` belongs to names, as in hex names.
        assert_eq!(tokens("é😀Aa12-中_foo"), ["é😀", "Aa12", "-中", "_foo"]);
    }

    #[test]
    fn renames_names_inside_longer_strings() {
        let name = |digit: &str| format!("_{}", digit.repeat(24));
        let (a, b, c, x, y) = (name("a"), name("b"), name("c"), name("1"), name("2"));
        let rename = |name: &str| match name {
            name if name == a => Some(&x),
            name if name == b => Some(&y),
            _ => None,
        };
        let mut value = json!({
            "list": format!("{a}, {b}, or {c}"),
            "rule": format!(".{a} {{ color: red; }}"),
            "joined": format!("{a}c52d060a{b}"),
            "whole": a.clone(),
        });
        rewrite(&mut value, &rename);
        assert_eq!(
            value,
            json!({
                "list": format!("{x}, {y}, or {c}"),
                "rule": format!(".{x} {{ color: red; }}"),
                "joined": format!("{x}c52d060a{y}"),
                "whole": x.clone(),
            }),
            "names without a pair stay, and names adjoining hex digits are renamed"
        );
    }

    fn strings(text: &str) -> Vec<String> {
        text.split(' ').map(str::to_owned).collect()
    }

    #[test]
    fn pairs_names_between_shared_strings() {
        let session = [strings(
            "pop length OfJgC4 OfJgC4 DgGDH1 :n.platform, Vaqi1 Zxcv3 <b_id=\"Qwer1\">",
        )];
        let reference = [strings(
            "pop length IOca9 DIEq4 :n.platform, Ijda0 <b_id=\"Asdf2\">",
        )];
        let vocabulary = Vocabulary::between(&session, &reference, None);
        assert_eq!(vocabulary.to_reference(0, "OfJgC4"), "IOca9");
        assert_eq!(vocabulary.to_reference(0, "DgGDH1"), "DIEq4");
        assert_eq!(vocabulary.to_reference(0, "Qwer1"), "Asdf2");
        // An uneven gap pairs only the names directly after the matched run: the output the
        // matched strings compute. A build that adds outputs leaves the rest unpaired.
        assert_eq!(vocabulary.to_reference(0, "Vaqi1"), "Ijda0");
        assert_eq!(
            vocabulary.to_reference(0, "Zxcv3"),
            "Zxcv3",
            "only the leading name of an uneven gap pairs"
        );
        let mut object = JsObject::from_iter([("IOca9".into(), json!(["DIEq4", "length"]))]);
        vocabulary.rewrite_to_session(0, &mut object);
        assert_eq!(
            JsValue::Object(object),
            json!({"OfJgC4": ["DgGDH1", "length"]})
        );
    }

    /// Checks that repeated API loads do not shift output-field mappings. A shared API string
    /// such as `Math` remains an anchor.
    #[test]
    fn aligned_names_pair_only_output_fields() {
        let cases = [
            (
                "String String Cmfg1 String String then Abcd2 String String then then catch catch Efgh3",
                "String Qrst1 String then Uvwx2 String then catch Yzab3",
                vec![("Cmfg1", "Qrst1"), ("Abcd2", "Uvwx2"), ("Efgh3", "Yzab3")],
            ),
            (
                "sqrt Math acosh Abcd1 toString",
                "Math sqrt log1p acosh Qrst1 toString",
                vec![("Abcd1", "Qrst1")],
            ),
        ];
        for (session, reference, expected) in cases {
            let session = strings(session);
            let reference = strings(reference);
            let got: Vec<_> = aligned_names(&session, &reference)
                .into_iter()
                .map(|(session, reference, _)| (session, reference))
                .collect();
            assert_eq!(got, expected);
        }
    }

    /// A probe that shares only three of seven stable strings with its reference still pairs,
    /// as the devtools probe must when a program never names `document`.
    #[test]
    fn pairs_a_probe_below_half_similarity() {
        let session = [
            strings("debug stack console"),
            strings("fetch then"),
            strings("now floor"),
        ];
        let reference = [
            strings("debug stack console document create remove append"),
            strings("fetch then"),
            strings("now floor"),
        ];
        let (pairs, _) = pair_probes(&session, &reference);
        assert_eq!(pairs, [Some(1), Some(2), Some(3)]);
    }

    #[test]
    fn prefers_a_probes_own_pairs_over_the_global_map() {
        // The reference reuses one name where the session has two.
        let session = [strings("a:b Abcd1 c:d"), strings("e:f Wxyz2 g:h")];
        let reference = [strings("a:b Qrst1 c:d"), strings("e:f Qrst1 g:h")];
        let vocabulary = Vocabulary::between(&session, &reference, None);
        assert_eq!(vocabulary.to_reference(0, "Abcd1"), "Qrst1");
        assert_eq!(vocabulary.to_reference(1, "Wxyz2"), "Qrst1");
        let mut object = JsObject::from_iter([("Qrst1".into(), json!("Qrst1"))]);
        vocabulary.rewrite_to_session(1, &mut object);
        assert_eq!(JsValue::Object(object), json!({"Wxyz2": "Wxyz2"}));
        assert_eq!(vocabulary.global.to_session.len(), 1);
    }

    #[test]
    fn pinned_names_replace_aligned_pairs_in_their_probe() {
        let session = [strings("a:b Abcd1 c:d"), strings("e:f Wxyz2 g:h")];
        let reference = [strings("a:b Qrst1 c:d"), strings("e:f Uvwx2 g:h")];
        let mut vocabulary = Vocabulary::between(&session, &reference, None);
        vocabulary.pin(0, [("Efgh3".into(), "Qrst1"), ("Ijkl4".into(), "Ijkl4")]);
        assert_eq!(vocabulary.to_reference(0, "Efgh3"), "Qrst1");
        assert_eq!(vocabulary.to_session(0, "Qrst1"), "Efgh3");
        assert_eq!(vocabulary.to_session(0, "Ijkl4"), "Ijkl4");
        let mut object = JsObject::from_iter([("Qrst1".into(), json!(1))]);
        vocabulary.rewrite_to_session(0, &mut object);
        assert_eq!(JsValue::Object(object), json!({"Efgh3": 1}));
        assert_eq!(vocabulary.to_session(1, "Uvwx2"), "Wxyz2");
    }
}

#[cfg(test)]
mod permutation_tests {
    use super::*;
    use crate::js::json;

    #[test]
    fn applies_recorded_and_current_permutations_to_an_array() {
        let recorded = vec![vec![2, 0, 1]];
        let current = vec![vec![1, 2, 0]];
        let mut fields = JsObject::from_iter([("result".into(), json!(["a", "b", "c"]))]);
        permute_arrays(&recorded, &current, &mut fields);
        assert_eq!(JsValue::Object(fields), json!({"result": ["c", "a", "b"]}));
    }

    #[test]
    fn leaves_a_leading_element_in_place_when_reordering_the_tail() {
        let recorded = vec![vec![1, 0]];
        let current = vec![vec![1, 0]];
        let mut fields = JsObject::from_iter([("result".into(), json!(["_root", "a", "b"]))]);
        permute_arrays(&[vec![0, 1]], &[vec![1, 0]], &mut fields);
        assert_eq!(
            JsValue::Object(fields),
            json!({"result": ["_root", "b", "a"]})
        );
        let _ = (recorded, current);
    }

    #[test]
    fn parses_permutation_tables_from_feature_strings() {
        let feature = "\u{3}1[[1,0],[2,0,1]]\u{0}\u{0}".to_owned();
        assert_eq!(
            permutation_tables(&[feature]),
            vec![vec![1, 0], vec![2, 0, 1]]
        );
    }
}

#[cfg(test)]
mod anchored_tests {
    use super::*;
    use crate::js::json;

    fn token(digit: char) -> String {
        format!("_{}", digit.to_string().repeat(24))
    }

    #[test]
    fn bridge_pairs_blocks_by_adjacent_literals() {
        let fresh = vec![
            "serverTiming".to_owned(),
            token('a'),
            "contentDocument".to_owned(),
            token('b'),
            "isSecureContext".to_owned(),
            token('c'),
            token('d'),
            token('e'),
            token('f'),
            "name".to_owned(),
        ];
        let live = vec![
            "duration".to_owned(),
            token('1'),
            "contentDocument".to_owned(),
            token('2'),
            "isSecureContext".to_owned(),
            token('3'),
            token('4'),
            token('5'),
            token('6'),
            "length".to_owned(),
            "serverTiming".to_owned(),
        ];
        let targets: HashSet<&str> = fresh
            .iter()
            .filter(|text| is_hex_name(text))
            .map(String::as_str)
            .collect();
        let available: HashSet<&str> = live
            .iter()
            .filter(|text| is_hex_name(text))
            .map(String::as_str)
            .collect();
        let mapped = anchored_tokens(&fresh, &live, &targets, &available);
        let expected = HashMap::from([
            (token('a'), token('1')),
            (token('b'), token('2')),
            (token('c'), token('3')),
            (token('d'), token('4')),
            (token('e'), token('5')),
            (token('f'), token('6')),
        ]);
        assert_eq!(
            mapped
                .into_iter()
                .map(|(fresh, live)| (fresh.to_owned(), live.to_owned()))
                .collect::<HashMap<_, _>>(),
            expected
        );
    }
    #[test]
    fn bridge_breaks_anchored_ties_with_shared_context() {
        let fresh = vec![
            "number".to_owned(),
            token('a'),
            "TypeError".to_owned(),
            "isFinite".to_owned(),
        ];
        let live = vec![
            "createElement".to_owned(),
            token('1'),
            "function".to_owned(),
            "number".to_owned(),
            token('2'),
            "length".to_owned(),
            "toString".to_owned(),
            token('3'),
            "TypeError".to_owned(),
            "isFinite".to_owned(),
        ];
        let targets: HashSet<&str> = fresh[1..2].iter().map(String::as_str).collect();
        let available: HashSet<&str> = live
            .iter()
            .filter(|text| is_hex_name(text))
            .map(String::as_str)
            .collect();
        let mapped = anchored_tokens(&fresh, &live, &targets, &available);
        let expected = token('3');
        assert_eq!(mapped.get(token('a').as_str()), Some(&expected.as_str()));
    }
    #[test]
    fn removing_a_session_clears_all_reference_aliases() {
        let mut names = Names::default();
        names.to_session.insert("first".into(), "live".into());
        names.to_session.insert("second".into(), "live".into());
        names.to_reference.insert("live".into(), "first".into());
        names.remove_session("live");
        assert_eq!(names.to_session.get("first"), None);
        assert_eq!(names.to_session.get("second"), None);
        assert_eq!(names.to_reference.get("live"), None);
    }
    #[test]
    fn forgetting_a_reference_clears_both_directions() {
        let mut global = Names::default();
        global.pair("live_global".into(), "ref_global".into());
        let mut local = Names::default();
        local.pair("live".into(), "ref".into());
        let mut vocabulary = Vocabulary {
            global,
            probes: vec![local],
            partners: vec![Some(4)],
            candidates: vec![None],
        };
        vocabulary.forget_references(0, &["ref", "ref_global"]);
        assert_eq!(vocabulary.to_session(0, "ref"), "ref");
        assert_eq!(vocabulary.to_reference(0, "live"), "live");
        assert_eq!(vocabulary.to_session(0, "ref_global"), "ref_global");
        assert_eq!(vocabulary.to_reference(0, "live_global"), "live_global");
    }
    #[test]
    fn hex_names_finds_embedded_rule_names() {
        let name = format!("_{}", "a".repeat(24));
        let rule = format!(".{name} {{ color: red; }}");
        assert_eq!(hex_names(&rule), [name.as_str()]);
        assert_eq!(hex_names(&name), [name.as_str()]);
    }

    #[test]
    fn bridge_maps_embedded_selector_names() {
        let old = "_c806a4f4b4a918ebf8b90c67";
        let fresh = "_4bc6651cb532610e598c54ca";
        let live = "_1234567890abcdef12345678";
        let fresh_features = &BRIDGE.fresh_probes[&31];
        let live_features: Vec<String> = fresh_features
            .iter()
            .map(|text| text.replace(fresh, live))
            .collect();
        let session = [live_features, Vec::new(), Vec::new()];
        let mut vocabulary = Vocabulary {
            global: Names::default(),
            probes: vec![Names::default(), Names::default(), Names::default()],
            partners: vec![Some(31), None, None],
            candidates: vec![None; 3],
        };
        vocabulary.apply_bridge(&session, None);
        assert_eq!(vocabulary.to_session(0, old), live);
        let mut object = JsObject::from_iter([("rule".into(), json!(format!(".{old} {{}}")))]);
        vocabulary.rewrite_to_session(0, &mut object);
        assert_eq!(
            JsValue::Object(object),
            json!({"rule": format!(".{live} {{}}")})
        );
    }
}
