//! Reduces `performance.getEntries()` results to rows with type-specific formats.

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::ops::ControlFlow;

use anyhow::{Result, bail};
use oxc::syntax::operator::{BinaryOperator, UnaryOperator};
use serde::{Deserialize, Serialize};

use crate::engine::Engine;
use crate::js::{JsObject, JsValue, json};
use crate::listing::fold::{self, Frame, Known};
use crate::listing::query;
use crate::resource_timing::{LoadTiming, NEXT_HOP_PROTOCOL, Reported, Timeline};
use crate::stage2::analysis::recognize::ProbeView;
use crate::stage2::records::ProbePlan;
use crate::stage2::registry::Operation;
use crate::vm::{Constant, Effect, Exit, Instruction, Listing, Term, dataflow};

/// How the probe writes the row of one entry type.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Format {
    pub marker: String,
    /// The row's fields in the order the program writes them.
    pub columns: Vec<(String, Column)>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Column {
    Property(String),
    /// `responseEnd - requestStart`.
    Duration,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Fields {
    pub entries: String,
    pub discriminator: String,
    pub formats: BTreeMap<String, Format>,
    /// The marker of an entry whose type has no format.
    pub unknown: String,
    /// Field receiving the raw entry or its type when it has no row format.
    pub raw: String,
    /// Whether the raw field receives only `entryType` instead of the whole entry.
    #[serde(default)]
    pub raw_entry_type: bool,
    /// Prefix combined with the session ray to name the probe's initial mark.
    pub mark_prefix: String,
}

/// API entries sampled after the probe calls `performance.mark`.
pub struct Measurement {
    pub entries: Vec<JsValue>,
}

impl Measurement {
    /// Builds `performance.getEntries()` for probe `index`. Includes the iframe's `navigation`,
    /// Chromium visibility, startup frame and paints, first POST and response frame, earlier
    /// probe loads, and this probe's mark at `marked_ms`. Reports times on the iframe's
    /// `timeline`, as its first payload does.
    #[must_use]
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn observed(
        plan: &ProbePlan,
        index: usize,
        timeline: &Timeline,
        navigation: &Reported,
        first_post: &LoadTiming,
        fetches: &[LoadTiming],
        mark_name: &str,
        marked_ms: i64,
        engine: Engine,
    ) -> Self {
        let resource = |reported: &Reported, initiator: &str| {
            json!({"entryType": "resource", "name": reported.name, "initiatorType": initiator,
                "startTime": reported.start, "duration": reported.duration,
                "requestStart": reported.request_start,
                "responseStart": reported.response_start,
                "responseEnd": reported.response_end, "nextHopProtocol": NEXT_HOP_PROTOCOL,
                "transferSize": reported.transfer_size,
                "encodedBodySize": reported.body_size})
        };
        let long_animation_frame = |start: f64| {
            json!({"entryType": "long-animation-frame", "name": "long-animation-frame",
                "startTime": start})
        };
        let chromium = engine == Engine::Chromium;
        // iOS Safari reports no protocol for the iframe's navigation; Chrome reports the
        // connection's.
        let protocol = if chromium { NEXT_HOP_PROTOCOL } else { "" };
        let mut entries = vec![json!({"entryType": "navigation", "name": navigation.name,
            "type": "navigate", "startTime": navigation.start,
            "duration": navigation.duration, "requestStart": navigation.request_start,
            "responseStart": navigation.response_start,
            "responseEnd": navigation.response_end, "nextHopProtocol": protocol,
            "transferSize": navigation.transfer_size,
            "encodedBodySize": navigation.body_size, "workerStart": 0})];
        let post = timeline.resource(first_post);
        if chromium {
            // Chrome captures list the startup's long animation frame, then the first paints,
            // between the load event and the first POST.
            let (loaded, posted) = (navigation.duration, post.start);
            let between = |share: f64| timeline.at(loaded + (posted - loaded) * share);
            let painted = between(0.5);
            entries.extend([
                json!({"entryType": "visibility-state", "name": "visible", "startTime": 0,
                    "duration": 0}),
                long_animation_frame(between(0.25)),
                json!({"entryType": "paint", "name": "first-paint", "startTime": painted}),
                json!({"entryType": "paint", "name": "first-contentful-paint",
                    "startTime": painted}),
            ]);
        }
        entries.push(resource(&post, "xmlhttprequest"));
        if chromium {
            // Running the response's program takes a long animation frame.
            entries.push(long_animation_frame(post.response_end));
        }
        // The image probe preloads its image with a link before loading it.
        let image_before = plan.probes().iter().any(|probe| {
            probe.index < index && matches!(probe.operation, Some(Operation::Image { .. }))
        });
        if image_before && let Some(image) = fetches.first() {
            entries.push(resource(&timeline.resource(image), "link"));
        }
        entries.push(json!({"entryType": "mark", "name": mark_name,
            "startTime": timeline.stamp(marked_ms as f64), "duration": 0}));
        Self { entries }
    }
}

impl Fields {
    #[must_use]
    pub fn mark_name(&self, ray: &str) -> String {
        format!("{}{ray}", self.mark_prefix)
    }

    /// Converts entries to rows by type, copying entries of unknown types whole.
    pub fn collect(&self, measurement: &Measurement) -> Result<JsObject> {
        let mut projected = Vec::new();
        for entry in &measurement.entries {
            let kind = entry.get("entryType").and_then(JsValue::as_str);
            let format = kind.and_then(|kind| self.formats.get(kind));
            let marker = format.map_or(&self.unknown, |format| &format.marker);
            let mut row = JsObject::from_iter([(self.discriminator.clone(), json!(marker))]);
            let Some(format) = format else {
                let value = if self.raw_entry_type {
                    entry.get("entryType").cloned().unwrap_or(JsValue::Null)
                } else {
                    entry.clone()
                };
                row.insert(self.raw.clone(), value);
                projected.push(JsValue::Object(row));
                continue;
            };
            for (field, column) in &format.columns {
                let value = match column {
                    Column::Property(property) => entry.get(property).cloned(),
                    // Serialize NaN as null, including differences using missing timestamps.
                    // Preserve negative differences.
                    Column::Duration => {
                        let end = number(entry.get("responseEnd"))?;
                        Some(json!(end - number(entry.get("requestStart"))?))
                    }
                };
                if let Some(value) = value {
                    row.insert(field.clone(), value);
                }
            }
            projected.push(JsValue::Object(row));
        }
        Ok(JsObject::from_iter([(
            self.entries.clone(),
            JsValue::Array(projected),
        )]))
    }
}

fn number(value: Option<&JsValue>) -> Result<f64> {
    match value {
        None => Ok(f64::NAN),
        Some(JsValue::Null) => Ok(0.0),
        Some(JsValue::Number(value)) => Ok(*value),
        Some(_) => bail!("performance resource timestamp is not a number"),
    }
}

/// Additional values tracked while analyzing performance-probe code.
#[derive(Clone, Debug, PartialEq)]
enum Held {
    /// Result of `getEntries()`.
    Entries,
    /// One of those entries.
    Entry,
    EntryType,
    Property(String),
    /// `responseEnd - requestStart` of an entry.
    Duration,
    /// A property of another object, such as the record holding the output list.
    Field(String),
    /// A property of such a property, such as `performance.mark` read from the global object.
    Member(String),
    /// A method read from an object, before the obfuscator's call wrapper invokes it.
    Method(String),
    /// A comparison between an entry's type and `entryType`-like string.
    Match(String),
    /// A string starting with this text.
    Prefixed(String),
}

/// A row's destination list and columns in insertion order.
#[derive(Default)]
struct Row {
    list: String,
    columns: Vec<RowWrite>,
}

struct RowWrite {
    field: String,
    value: Known<Held>,
}

/// Recovers row formats from `entryType` comparisons and the row blocks they branch to.
pub(crate) fn recognize(probe: &ProbeView<'_>) -> Option<Fields> {
    let index = probe.index;
    let listing = index.listing();
    let code = index.reachable(probe.entry);
    // Registers are reused across branches. At each instruction, keep only facts shared by every
    // incoming path. The probe and its nested functions start with no known values. Ignore paths
    // ruled out by known values.
    let mut entries = vec![probe.entry];
    for pc in &code {
        for effect in listing.instructions[pc].effects() {
            effect.visit_terms(&mut |term| {
                if let Term::Closure { pc, .. } = term {
                    entries.push(*pc);
                }
            });
        }
    }
    // Some builds read a property name from a register that an earlier block of the same
    // function loaded. Registers every assignment in a function's own code sets to the same
    // string hold it wherever that function reads them.
    let fixed = |entry: u32| {
        let mut assigned: BTreeMap<u8, Option<String>> = BTreeMap::new();
        let assign = |_, instruction: &Instruction, pending: &mut Vec<u32>| {
            pending.extend(instruction.exits());
            for effect in instruction.effects() {
                if let Effect::Set(register, value) = effect {
                    let text = value.string().map(str::to_owned);
                    let known = assigned.entry(*register).or_insert_with(|| text.clone());
                    if *known != text {
                        *known = None;
                    }
                }
            }
        };
        query::walk(listing, entry, |_| true, assign);
        let fixed: BTreeMap<u8, String> = assigned
            .into_iter()
            .filter_map(|(register, text)| Some((register, text?)))
            .collect();
        Frame::seeded(&fixed)
    };
    let starts = entries.into_iter().map(|pc| (pc, fixed(pc)));
    let ControlFlow::Continue(incoming) = dataflow::forward(listing, starts, |pc, path, frame| {
        frame.begin();
        let runs = fold::feasible(path, |term| frame.resolve(term));
        if runs {
            frame.follow(pc, &path.effects, evaluate, |_, _| {});
        }
        ControlFlow::<Infallible, bool>::Continue(runs)
    });
    let mut targets: Vec<(String, u32)> = Vec::new();
    let mut matches: Vec<(String, u32, u8)> = Vec::new();
    let mut mark_prefix = None;
    // Index rows by the program counter where their objects were created.
    let mut rows: BTreeMap<u32, Row> = BTreeMap::new();
    for &pc in &code {
        for path in &listing.instructions[&pc].paths {
            let mut frame: Frame<Held> = incoming.get(&pc).cloned().unwrap_or_default();
            frame.begin();
            if !fold::feasible(path, |term| frame.resolve(term)) {
                continue;
            }
            // A comparison against a type string leads to that type's block.
            if let Exit::Next { pc: target, .. } = path.exit
                && let [(condition, holds)] = path.conditions.as_slice()
            {
                if let Some(Known::Ext(Held::Match(kind))) = frame.resolve(condition) {
                    if *holds {
                        targets.push((kind.clone(), target));
                    }
                } else if let Some((left, right)) = equality(condition, *holds) {
                    match (frame.resolve(left), frame.resolve(right)) {
                        (
                            Some(Known::Ext(Held::EntryType)),
                            Some(Known::Literal(JsValue::String(kind))),
                        )
                        | (
                            Some(Known::Literal(JsValue::String(kind))),
                            Some(Known::Ext(Held::EntryType)),
                        ) => targets.push((kind, target)),
                        _ => {}
                    }
                }
            }
            for effect in &path.effects {
                if let Effect::Set(register, term) = effect
                    && let Some(Known::Ext(Held::Match(kind))) = evaluate(&frame, term)
                    && let Some(next) = path.exit.continues_at()
                {
                    matches.push((kind.clone(), next.pc, *register));
                }
            }
            frame.follow(pc, &path.effects, evaluate, |frame, effect| {
                // The probe creates its mark with `performance.mark(prefix + ray)`. Some builds
                // load the method well before calling it with its receiver.
                if let Some((callee, [Term::Reg(argument)])) = effect.call()
                    && match callee {
                        Term::Get(_, key) => is_text(frame, key, "mark"),
                        callee => matches!(
                            frame.resolve(callee),
                            Some(Known::Ext(Held::Member(name) | Held::Method(name)))
                                if name == "mark"
                        ),
                    }
                    && let Some(Known::Ext(Held::Prefixed(prefix))) = frame.register(*argument)
                {
                    mark_prefix = Some(prefix.clone());
                }
                let Effect::SetProperty { object, key, value } = effect else {
                    return;
                };
                // Columns contain string markers and entry values. Other constants would change
                // which value is identified as the first-column marker.
                if let Some(Known::Object(row)) = frame.resolve(object)
                    && let Some(Known::Literal(JsValue::String(field))) = frame.resolve(key)
                    && let Some(value) = frame.resolve(value)
                    && matches!(
                        value,
                        Known::Literal(JsValue::String(_)) | Known::Object(_) | Known::Ext(_)
                    )
                {
                    rows.entry(row)
                        .or_default()
                        .columns
                        .push(RowWrite { field, value });
                }
                if let Some(Known::Ext(Held::Field(list))) = frame.resolve(object)
                    && let Some(Known::Object(row)) = frame.resolve(value)
                {
                    rows.entry(row).or_default().list = list;
                }
            });
        }
    }

    for (kind, start, register) in matches {
        if let Some(target) = match_branch(listing, start, register, &kind) {
            targets.push((kind, target));
        }
    }
    // Every row starts with the same discriminator and its type's marker.
    let discriminator = rows.values().find_map(|row| {
        let first = row.columns.first()?;
        let literal = matches!(first.value, Known::Literal(JsValue::String(_)));
        literal.then(|| first.field.clone())
    })?;
    let entries = rows
        .values()
        .find_map(|row| (!row.list.is_empty()).then(|| row.list.clone()))
        .unwrap_or_else(|| discriminator.clone());
    let mut formats = BTreeMap::new();
    let mut claimed = BTreeSet::new();
    for (kind, target) in targets {
        let Some(pc) = block_row(listing, &rows, target) else {
            continue;
        };
        let row = &rows[&pc];
        claimed.insert(pc);
        let (marker, rest) = marked(&row.columns)?;
        let columns: Vec<(String, Column)> = rest
            .iter()
            .filter_map(|write| match &write.value {
                Known::Ext(Held::Property(property)) => {
                    Some((write.field.clone(), Column::Property(property.clone())))
                }
                Known::Ext(Held::EntryType) => Some((
                    write.field.clone(),
                    Column::Property("entryType".to_owned()),
                )),
                Known::Ext(Held::Duration) => Some((write.field.clone(), Column::Duration)),
                _ => None,
            })
            .collect();
        let marker = marker.to_owned();
        formats.insert(kind, Format { marker, columns });
    }
    // The row with no incoming type branch is the fallback. It copies the whole entry or
    // just its type, depending on the build.
    let mut unclaimed = rows.iter().filter(|&(pc, _)| !claimed.contains(pc));
    let (unknown, raw, raw_entry_type) = unclaimed.find_map(|(_, row)| {
        let (marker, rest) = marked(&row.columns)?;
        if let Some(raw) = rest
            .iter()
            .find(|write| write.value == Known::Ext(Held::Entry))
        {
            return Some((marker.to_owned(), raw.field.clone(), false));
        }
        let raw = rest
            .iter()
            .find(|write| write.value == Known::Ext(Held::EntryType))?;
        Some((marker.to_owned(), raw.field.clone(), true))
    })?;
    let mark_prefix = mark_prefix?;
    (!formats.is_empty()).then_some(Fields {
        entries,
        discriminator,
        formats,
        unknown,
        raw,
        raw_entry_type,
        mark_prefix,
    })
}

/// Finds the first row created by a type's block, following short linear or branching paths from
/// `target`. Returns a row only when one branch reaches it first.
fn block_row(listing: &Listing, rows: &BTreeMap<u32, Row>, target: u32) -> Option<u32> {
    let mut level = vec![target];
    let mut visited = BTreeSet::new();
    loop {
        let mut found = BTreeSet::new();
        for &pc in &level {
            if rows.contains_key(&pc) {
                found.insert(pc);
            }
        }
        if found.len() == 1 {
            return found.into_iter().next();
        }
        if !found.is_empty() {
            return None;
        }
        let mut next = Vec::new();
        for pc in level {
            if !visited.insert(pc) {
                continue;
            }
            let Some(instruction) = listing.instructions.get(&pc) else {
                continue;
            };
            for path in &instruction.paths {
                if let Some(exit) = path.exit.continues_at()
                    && exit.pc > pc
                {
                    next.push(exit.pc);
                }
            }
        }
        level = next;
        if level.is_empty() {
            return None;
        }
    }
}

/// Follows a register holding an equality with an entry type to the branch that uses it.
fn match_branch(listing: &Listing, start: u32, register: u8, kind: &str) -> Option<u32> {
    let mut aliases = BTreeMap::from([(register, kind.to_owned())]);
    let mut pc = start;
    for _ in 0..32 {
        let instruction = listing.instructions.get(&pc)?;
        for path in &instruction.paths {
            if let [(Term::Reg(check), true)] = path.conditions.as_slice()
                && aliases.get(check).is_some_and(|known| known == kind)
                && let Some(next) = path.exit.continues_at()
            {
                return Some(next.pc);
            }
        }
        if instruction.paths.len() != 1 || !instruction.paths[0].conditions.is_empty() {
            return None;
        }
        let path = &instruction.paths[0];
        for effect in &path.effects {
            if let Effect::Set(destination, Term::Reg(source)) = effect {
                if let Some(known) = aliases.get(source).cloned() {
                    aliases.insert(*destination, known);
                } else {
                    aliases.remove(destination);
                }
            } else if let Effect::Set(destination, _) = effect {
                aliases.remove(destination);
            }
        }
        pc = path.exit.continues_at()?.pc;
    }
    None
}

/// The row's marker and columns, with its first column stored separately.
fn marked(columns: &[RowWrite]) -> Option<(&str, &[RowWrite])> {
    let (first, rest) = columns.split_first()?;
    match &first.value {
        Known::Literal(JsValue::String(marker)) => Some((marker.as_str(), rest)),
        _ => None,
    }
}

/// Finds terms known to be equal when `condition` evaluates to `holds`. Looks through
/// negations.
fn equality(condition: &Term, holds: bool) -> Option<(&Term, &Term)> {
    match condition {
        Term::Unary(UnaryOperator::LogicalNot, inner) => equality(inner, !holds),
        Term::Binary(BinaryOperator::StrictEquality | BinaryOperator::Equality, left, right)
            if holds =>
        {
            Some((left, right))
        }
        Term::Binary(
            BinaryOperator::StrictInequality | BinaryOperator::Inequality,
            left,
            right,
        ) if !holds => Some((left, right)),
        _ => None,
    }
}

fn is_text(frame: &Frame<Held>, term: &Term, text: &str) -> bool {
    frame
        .resolve(term)
        .is_some_and(|known| known.text() == Some(text))
}

fn evaluate(frame: &Frame<Held>, term: &Term) -> Option<Known<Held>> {
    Some(match term {
        Term::Call {
            callee, arguments, ..
        } => match &**callee {
            Term::Get(_, key) if is_text(frame, key, "getEntries") => Known::Ext(Held::Entries),
            Term::Get(object, key)
                if arguments.is_empty()
                    && matches!(&**object, Term::Field(field) if field == "l")
                    && matches!(&**key, Term::Const(Constant::Number(number)) if *number == 2.0) =>
            {
                Known::Ext(Held::Entries)
            }
            Term::Global(_) if arguments.len() == 1 => match &arguments[0] {
                Term::Get(_, key) => match frame.resolve(key)? {
                    Known::Literal(JsValue::String(name)) => Known::Ext(Held::Method(name.clone())),
                    _ => return None,
                },
                argument => frame.resolve(argument)?,
            },
            _ => match frame.resolve(callee)? {
                Known::Ext(Held::Method(name)) if name == "getEntries" => Known::Ext(Held::Entries),
                _ => return None,
            },
        },
        // If `getEntries` is missing, the probe uses an empty list, which also has no entries.
        Term::Array(elements) if elements.is_empty() => Known::Ext(Held::Entries),
        Term::Get(object, key) => match (frame.resolve(object), frame.resolve(key)) {
            (Some(Known::Ext(Held::Entries)), _) => Known::Ext(Held::Entry),
            (Some(Known::Ext(Held::Entry)), Some(Known::Literal(JsValue::String(name))))
                if name == "entryType" =>
            {
                Known::Ext(Held::EntryType)
            }
            (Some(Known::Ext(Held::Entry)), Some(Known::Literal(JsValue::String(name)))) => {
                Known::Ext(Held::Property(name))
            }
            (Some(Known::Ext(Held::Field(_))), Some(Known::Literal(JsValue::String(name))))
                if name == "getEntries" || name == "mark" =>
            {
                Known::Ext(Held::Method(name))
            }
            (None, Some(Known::Literal(JsValue::String(name)))) => Known::Ext(Held::Field(name)),
            (Some(Known::Ext(Held::Field(_))), Some(Known::Literal(JsValue::String(name)))) => {
                Known::Ext(Held::Member(name))
            }
            _ => return None,
        },
        Term::Binary(BinaryOperator::StrictEquality | BinaryOperator::Equality, left, right) => {
            let (left, right) = (frame.resolve(left)?, frame.resolve(right)?);
            let kind = match (&left, &right) {
                (Known::Ext(Held::EntryType), Known::Literal(JsValue::String(kind)))
                | (Known::Literal(JsValue::String(kind)), Known::Ext(Held::EntryType)) => {
                    kind.clone()
                }
                _ => return None,
            };
            Known::Ext(Held::Match(kind))
        }
        Term::Binary(BinaryOperator::Addition, left, _) => match frame.resolve(left)? {
            Known::Literal(JsValue::String(prefix)) => Known::Ext(Held::Prefixed(prefix)),
            _ => return None,
        },
        Term::Binary(BinaryOperator::Subtraction, left, right) => {
            match (frame.resolve(left)?, frame.resolve(right)?) {
                (Known::Ext(Held::Property(end)), Known::Ext(Held::Property(start)))
                    if end == "responseEnd" && start == "requestStart" =>
                {
                    Known::Ext(Held::Duration)
                }
                _ => return None,
            }
        }
        term => frame.resolve(term)?,
    })
}
