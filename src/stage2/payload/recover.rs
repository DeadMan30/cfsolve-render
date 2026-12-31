//! Recovers payload layouts by folding literal object construction without executing calls or
//! control flow.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use anyhow::{Context, Result, anyhow, bail, ensure};
use indexmap::IndexMap;
use oxc::syntax::operator::BinaryOperator;

use super::{Expression, Layout, RecordTemplate, Scope, Template};
use crate::candidates;
use crate::js::{JsValue, json};
use crate::listing::Index;
use crate::listing::fold::{self, Frame, Known, PAYLOAD_CELL};
use crate::vm::dataflow::Facts as _;
use crate::vm::{Constant, Effect, Term};

/// Minimum length of a record's opaque token and input values. Field names run five or six
/// characters, and short enums and sitekeys stay well below this, while record values run
/// sixty characters and up.
const OPAQUE_LENGTH: usize = 32;

/// Additional values tracked during payload folding. Treats decoded literals as ordinary
/// literals because only their values matter here.
#[derive(Clone, PartialEq, Debug)]
enum Held {
    /// A nonliteral expression that reads session state.
    Expression(Expression),
    /// The global object, including its `window` property.
    Global,
    Json,
    Date,
    /// Result of `Date.now()`.
    Now,
    /// A `Date.now()` result minus another value.
    Elapsed,
    /// One of the program's functions.
    Function,
    /// `RegExp(pattern)`, without flags.
    Pattern(String),
    /// The pattern's `exec` method.
    Exec(String),
    /// Result of `RegExp(pattern).exec(value)`.
    Matched {
        pattern: String,
        value: Expression,
    },
    /// A cell read whose role has not been determined.
    Cell(u32),
}

fn read(scope: Scope, path: Vec<String>) -> Known<Held> {
    Known::Ext(Held::Expression(Expression::Read { scope, path }))
}

/// Converts a known value, including a literal, to a session-state expression.
fn expression(known: Known<Held>) -> Option<Expression> {
    match known {
        Known::Literal(value) | Known::Decoded(value) => Some(Expression::Literal { value }),
        Known::Ext(Held::Expression(expression)) => Some(expression),
        _ => None,
    }
}

fn is_payload(cell: u32, payload_cells: &BTreeSet<u32>) -> bool {
    payload_cells.contains(&cell) || matches!(cell, PAYLOAD_CELL | 20)
}

fn looks_descriptor(text: &str) -> bool {
    let units: Vec<u16> = text.encode_utf16().collect();
    let [high @ 0..=255, low @ 0..=255, ..] = units.as_slice() else {
        return false;
    };
    let length = usize::from(*high) * 256 + usize::from(*low);
    if length == 65535 {
        return units.len() >= 12;
    }
    length <= units.len().saturating_sub(2)
}

fn resolve(
    term: &Term,
    frame: &Frame<Held>,
    pool: &str,
    payload_cells: &BTreeSet<u32>,
) -> Option<Known<Held>> {
    let resolve = |term: &Term| resolve(term, frame, pool, payload_cells);
    // Whether `callee` is the method `name` of the global `object`.
    let method = |callee: &Term, object: Held, name: &str| {
        let object = Some(Known::Ext(object));
        matches!(callee, Term::Get(receiver, key)
            if resolve(receiver) == object
                && matches!(&**key, Term::Const(Constant::String(text)) if text == name))
    };
    let known = match term {
        Term::Cell(cell) if is_payload(*cell, payload_cells) => read(Scope::Input, Vec::new()),
        Term::Cell(3) => Known::Decoder,
        Term::Cell(cell) => Known::Ext(Held::Cell(*cell)),
        Term::Closure { .. } => Known::Ext(Held::Function),
        Term::Call {
            callee, arguments, ..
        } if matches!(&**callee, Term::Global(name) if name == "RegExp") => {
            let flagless = match arguments.get(1) {
                None | Some(Term::Const(Constant::Undefined)) => true,
                Some(Term::Const(Constant::String(flags))) => flags.is_empty(),
                Some(_) => false,
            };
            match arguments.first()? {
                Term::Const(Constant::String(pattern)) if flagless => {
                    Known::Ext(Held::Pattern(pattern.clone()))
                }
                _ => return None,
            }
        }
        Term::Get(object, key) => match (resolve(object)?, resolve(key)?) {
            (Known::Ext(Held::Global), key) => match key.text()? {
                "JSON" => Known::Ext(Held::Json),
                "Date" => Known::Ext(Held::Date),
                "window" => read(Scope::Window, Vec::new()),
                _ => return None,
            },
            (
                Known::Ext(Held::Expression(Expression::Read {
                    mut scope,
                    mut path,
                })),
                Known::Literal(JsValue::String(key)),
            ) => {
                if scope == Scope::Window && path.is_empty() && key == "_cf_chl_opt" {
                    scope = Scope::Options;
                } else {
                    path.push(key);
                }
                read(scope, path)
            }
            (Known::Ext(Held::Pattern(pattern)), Known::Literal(JsValue::String(key)))
                if key == "exec" =>
            {
                Known::Ext(Held::Exec(pattern))
            }
            (
                Known::Ext(Held::Matched { pattern, value }),
                Known::Literal(JsValue::Number(group)),
            ) => {
                // Program numbers are doubles, so the index arrives as one.
                let group = Some(group).filter(|group| group.fract() == 0.0 && *group >= 0.0)?;
                Known::Ext(Held::Expression(Expression::Match {
                    value: Box::new(value),
                    pattern,
                    group: group as usize,
                }))
            }
            _ => return None,
        },
        Term::Binary(BinaryOperator::Subtraction, left, right) => match resolve(left)? {
            Known::Ext(Held::Now) => Known::Ext(Held::Elapsed),
            left => Known::Ext(Held::Expression(Expression::Subtract {
                left: Box::new(expression(left)?),
                right: Box::new(expression(resolve(right)?)?),
            })),
        },
        Term::Call {
            callee, arguments, ..
        } if matches!(&**callee, Term::Global(_)) && arguments.len() == 1 => {
            match resolve(&arguments[0])? {
                setup @ (Known::Decoder | Known::Ext(Held::Cell(_) | Held::Function)) => setup,
                _ => return None,
            }
        }
        Term::Call {
            callee, arguments, ..
        } if arguments.is_empty() => {
            if method(callee, Held::Date, "now") {
                Known::Ext(Held::Now)
            } else if let Some(Known::Ext(Held::Expression(Expression::Read {
                scope: Scope::Window,
                path,
            }))) = resolve(callee)
                && let [name] = path.as_slice()
            {
                Known::Ext(Held::Expression(Expression::Call { name: name.clone() }))
            } else {
                return None;
            }
        }
        Term::Call {
            callee, arguments, ..
        } => {
            let argument = resolve(arguments.first()?)?;
            match resolve(callee) {
                Some(Known::Decoder) => {
                    let call_pool = arguments
                        .get(1)
                        .and_then(resolve)
                        .and_then(|known| known.text().map(str::to_owned));
                    fold::decode(&argument, call_pool.as_deref().unwrap_or(pool))?.forget_decoding()
                }
                Some(Known::Ext(Held::Cell(_)))
                    if argument.text().is_some_and(looks_descriptor) =>
                {
                    let call_pool = arguments
                        .get(1)
                        .and_then(resolve)
                        .and_then(|known| known.text().map(str::to_owned));
                    fold::decode(&argument, call_pool.as_deref().unwrap_or(pool))?.forget_decoding()
                }
                Some(Known::Ext(Held::Exec(pattern))) if arguments.len() == 1 => {
                    Known::Ext(Held::Matched {
                        pattern,
                        value: expression(argument)?,
                    })
                }
                _ if method(callee, Held::Json, "parse") => fold::parse(&argument)?,
                _ => return None,
            }
        }
        term => frame.resolve(term)?,
    };
    Some(match known {
        Known::Ext(Held::Cell(cell)) if is_payload(cell, payload_cells) => {
            read(Scope::Input, Vec::new())
        }
        known => known,
    })
}

/// Recovered payload layout, record counter, checkbox record, and literal field assignments.
pub(in crate::stage2) struct Recovered<'listing> {
    pub pool: &'listing str,
    /// The record counter, which the template starts at zero.
    pub counter: String,
    pub layout: Layout,
    pub record: RecordTemplate,
    pub literals: Vec<RecordLiteral>,
}

/// Recovers the payload and any checkbox record. Tries unique header names as record-counter
/// candidates, then, for programs whose header holds no names, the fields published objects
/// start at zero. Uses `program` to identify errors.
pub(in crate::stage2) fn recover_unique<'listing>(
    index: &Index<'listing>,
    program: &str,
) -> Result<Recovered<'listing>> {
    let (_, pool) = index
        .pool()
        .with_context(|| format!("{program} has no string pool"))?;
    let scan = scan(index, pool);
    let mut layouts = Vec::new();
    let mut failure = None;
    for candidates in [
        index.header().values().cloned().collect(),
        scan.zeroed_fields(),
    ] {
        for counter in candidates {
            match scan.layout(index, &counter) {
                Ok(layout) => layouts.push((counter, layout)),
                Err(error) => failure = Some(error),
            }
        }
        if !layouts.is_empty() {
            break;
        }
    }
    ensure!(layouts.len() <= 1, "ambiguous {program} payload counter");
    let Some((counter, layout)) = layouts.pop() else {
        // Keep the last counter-candidate error to explain which required structure was
        // missing.
        let missing = format!("{program} has no payload template");
        return Err(match failure {
            Some(error) => error.context(missing),
            None => anyhow!(missing),
        });
    };
    Ok(Recovered {
        pool,
        counter,
        layout,
        record: scan.interaction_record()?,
        literals: scan.literals(),
    })
}

/// A recovered literal field assignment.
pub(in crate::stage2) struct RecordLiteral {
    pub pc: u32,
    pub field: String,
    pub value: JsValue,
    /// Whether the field belongs to a newly created object, such as a record, rather than the
    /// payload or an existing object.
    pub created: bool,
}

/// Whether `to` is reachable from `from` through normal control flow or hidden string branches.
fn reaches(index: &Index<'_>, from: u32, to: u32) -> bool {
    if from == to {
        return true;
    }
    let listing = index.listing();
    let mut hidden: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for branch in &listing.hidden {
        hidden
            .entry(branch.compare)
            .or_default()
            .push(branch.target.pc);
    }
    let mut seen = BTreeSet::new();
    let mut pending = vec![from];
    while let Some(pc) = pending.pop() {
        if !seen.insert(pc) {
            continue;
        }
        let Some(instruction) = listing.instructions.get(&pc) else {
            continue;
        };
        for next in instruction.exits() {
            if next == to {
                return true;
            }
            pending.push(next);
        }
        for &target in hidden.get(&pc).into_iter().flatten() {
            if target == to {
                return true;
            }
            pending.push(target);
        }
    }
    false
}

/// Every function's writes, folded once and shared by the readers of one listing.
pub(in crate::stage2) struct Scan(Vec<FunctionWrites>);

impl Scan {
    /// Fields a published object starts at zero that the program also writes to the payload as
    /// a computed value, as it does when it increments the record counter. Other zeroed fields,
    /// such as the probe count, are published as literals.
    fn zeroed_fields(&self) -> Vec<String> {
        let incremented = |field: &str| {
            let mut payload_writes = self.0.iter().flat_map(FunctionWrites::payload_writes);
            payload_writes.any(|write| {
                write.key == field
                    && !matches!(write.value, Written::Expression(Expression::Literal { .. }))
            })
        };
        let mut fields: Vec<String> = Vec::new();
        for function in &self.0 {
            let Some(publication) = function.published else {
                continue;
            };
            for write in &function.writes {
                if write.is_zero()
                    && write.target == WriteTarget::Object(publication.object)
                    && !fields.contains(&write.key)
                    && incremented(&write.key)
                {
                    fields.push(write.key.clone());
                }
            }
        }
        fields
    }

    /// Recovers field sources for the second payload. Identifies the replacement template as the
    /// object published to the payload cell with its record `counter` initialized to zero.
    pub(in crate::stage2) fn layout(&self, index: &Index<'_>, counter: &str) -> Result<Layout> {
        let functions = &self.0;
        // The template consists of fields assigned before publication, with the record counter
        // set to zero.
        let is_template = |function: &FunctionWrites, publication: &Publication| {
            let fields: Vec<&Write> = function
                .writes
                .iter()
                .filter(|write| {
                    write.target == WriteTarget::Object(publication.object)
                        && reaches(index, write.pc, publication.pc)
                        && !reaches(index, publication.pc, write.pc)
                })
                .collect();
            fields.len() > 20
                && fields
                    .iter()
                    .any(|write| write.key == counter && write.is_zero())
        };
        let templates = functions
            .iter()
            .enumerate()
            .filter_map(|(position, function)| {
                let publication = function
                    .published
                    .filter(|publication| is_template(function, publication))?;
                Some((position, function, publication))
            });
        let (template_position, template_function, publication) =
            candidates::exactly_one(templates, "counter-zero replacement template")?;
        let payload_writes = || functions.iter().flat_map(FunctionWrites::payload_writes);
        // Fields the program clears before it sends, such as a worker it keeps on the payload.
        let removed: BTreeSet<&str> = payload_writes()
            .filter(|write| matches!(write.value, Written::Removed))
            .map(|write| write.key.as_str())
            .collect();
        let mut template = IndexMap::new();
        let mut published = Vec::new();
        for write in &template_function.writes {
            let before_publication = reaches(index, write.pc, publication.pc)
                && !reaches(index, publication.pc, write.pc);
            match write.target {
                WriteTarget::Object(id) if id == publication.object && before_publication => {
                    let Some(expression) = write.value.expression() else {
                        bail!(
                            "template field {} at pc {} is not a projection of session state: {}",
                            write.key,
                            write.pc,
                            write.value.describe()
                        );
                    };
                    template.insert(write.key.clone(), expression.clone());
                }
                WriteTarget::Object(id) if id == publication.object && !before_publication => {
                    published.push((write.key.clone(), write.value.expression().cloned()));
                }
                WriteTarget::Payload if !removed.contains(write.key.as_str()) => {
                    published.push((write.key.clone(), write.value.expression().cloned()));
                }
                _ => {}
            }
        }

        // The footer function writes the most decoded literals and copies to the payload. On a
        // tie, `max_by_key` chooses the later function. Other writers handle paths outside a
        // successful run.
        let payload_fields = |function: &FunctionWrites| -> IndexMap<String, Expression> {
            function
                .payload_writes()
                .filter_map(|write| Some((write.key.clone(), write.value.expression()?.clone())))
                .collect()
        };
        let footer = functions
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != template_position)
            .map(|(_, function)| payload_fields(function))
            .max_by_key(IndexMap::len)
            .unwrap_or_default();
        let pending = payload_writes()
            .find(|write| matches!(write.value, Written::Elapsed))
            .map(|write| write.key.clone());
        // The function that clears fields before sending may write more fields after the call.
        // Ignore writes that restore cleared fields: those fields are never set on payloads built
        // by this crate.
        let mut sent = IndexMap::new();
        for function in functions {
            let Some(call) = function.sent else {
                continue;
            };
            if !function
                .payload_writes()
                .any(|write| matches!(write.value, Written::Removed))
            {
                continue;
            }
            for write in function.payload_writes() {
                if write.pc > call
                    && let Some(expression) = write.value.expression()
                    && !removed.contains(write.key.as_str())
                {
                    sent.insert(write.key.clone(), expression.clone());
                }
            }
        }
        Ok(Layout {
            template: Template { fields: template },
            published,
            footer,
            pending,
            sent,
        })
    }

    /// Literal field assignments, in program order.
    pub(in crate::stage2) fn literals(&self) -> Vec<RecordLiteral> {
        self.writes()
            .filter_map(|write| match &write.value {
                Written::Expression(Expression::Literal { value }) => Some(RecordLiteral {
                    pc: write.pc,
                    field: write.key.clone(),
                    value: value.clone(),
                    created: matches!(write.target, WriteTarget::Object(_)),
                }),
                _ => None,
            })
            .collect()
    }

    fn writes(&self) -> impl Iterator<Item = &Write> {
        self.0.iter().flat_map(|function| &function.writes)
    }

    /// The checkbox program's record construction: its literal token and input, and its start
    /// mark.
    fn interaction_record(&self) -> Result<RecordTemplate> {
        let mut objects: BTreeMap<u32, Vec<&Write>> = BTreeMap::new();
        for write in self.writes() {
            if let WriteTarget::Object(id) = write.target {
                objects.entry(id).or_default().push(write);
            }
        }
        let records = objects
            .into_values()
            .filter_map(|fields| Self::record_template(&fields));
        candidates::exactly_one(records, "checkbox program token/input record construction")
    }

    /// The record template held by one object's fields, if those fields carry a start mark
    /// and exactly two opaque string values.
    fn record_template(fields: &[&Write]) -> Option<RecordTemplate> {
        let started = fields
            .iter()
            .find(|write| matches!(write.value, Written::Now))?;
        // The record's opaque values run long; field names and enums stay short. The old
        // `-1.2.1.1-`/`-1.3.1.1-` version markers are gone in new builds, so the token is
        // the shorter opaque value and the input the longer one.
        let mut opaque_values: Vec<(&str, &str)> = Vec::new();
        for write in fields {
            if let Written::Expression(Expression::Literal {
                value: JsValue::String(text),
            }) = &write.value
                && text.len() >= OPAQUE_LENGTH
            {
                opaque_values.push((write.key.as_str(), text.as_str()));
            }
        }
        opaque_values.sort_by_key(|(_, text)| text.len());
        let [(token_field, token), (input_field, input)] = opaque_values.as_slice() else {
            return None;
        };
        Some(RecordTemplate {
            token_field: (*token_field).to_owned(),
            token: (*token).to_owned(),
            input_field: (*input_field).to_owned(),
            input: json!(*input),
            started_field: started.key.clone(),
        })
    }
}

/// A function's writes, its published object, and the first call receiving the payload, if any.
#[derive(Default)]
struct FunctionWrites {
    writes: Vec<Write>,
    published: Option<Publication>,
    sent: Option<u32>,
}

impl FunctionWrites {
    fn payload_writes(&self) -> impl Iterator<Item = &Write> {
        self.writes
            .iter()
            .filter(|write| write.target == WriteTarget::Payload)
    }
}

/// An object a function published into the payload cell.
#[derive(Clone, Copy)]
struct Publication {
    /// Where the object was created, which identifies it.
    object: u32,
    /// Where it was published.
    pc: u32,
}

/// One write into the replacement object or the payload.
struct Write {
    pc: u32,
    target: WriteTarget,
    key: String,
    value: Written,
}

impl Write {
    /// Whether the write stores a literal zero, as for the record counter in the template.
    fn is_zero(&self) -> bool {
        matches!(&self.value, Written::Expression(Expression::Literal { value })
            if value.as_f64() == Some(0.0))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum WriteTarget {
    /// A new object, identified by where it was created.
    Object(u32),
    /// The payload cell's object.
    Payload,
    /// A probe record or another object outside the replacement template.
    Other,
}

enum Written {
    Expression(Expression),
    /// `Date.now()` less an earlier mark.
    Elapsed,
    Now,
    /// `undefined`, which removes the field from the serialized payload.
    Removed,
    /// A value that this analysis cannot recover and a browser must supply.
    Browser(String),
}

impl Written {
    fn expression(&self) -> Option<&Expression> {
        match self {
            Self::Expression(expression) => Some(expression),
            _ => None,
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Expression(_) => "expression".to_owned(),
            Self::Elapsed => "elapsed".to_owned(),
            Self::Now => "now".to_owned(),
            Self::Removed => "removed".to_owned(),
            Self::Browser(reason) => reason.clone(),
        }
    }
}

/// Computes entry frames through normal control flow and hidden string branches, together
/// with the predecessor instructions that reach each position.
fn frames_by_pc(
    index: &Index<'_>,
    setup: &Frame<Held>,
    pool: &str,
    payload_cells: &BTreeSet<u32>,
) -> (BTreeMap<u32, Frame<Held>>, BTreeMap<u32, Vec<u32>>) {
    let listing = index.listing();
    let mut hidden: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for branch in &listing.hidden {
        hidden
            .entry(branch.compare)
            .or_default()
            .push(branch.target.pc);
    }
    let mut predecessors: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&pc, instruction) in &listing.instructions {
        for next in instruction.exits() {
            predecessors.entry(next).or_default().push(pc);
        }
        for &target in hidden.get(&pc).into_iter().flatten() {
            predecessors.entry(target).or_default().push(pc);
        }
    }
    let mut incoming: BTreeMap<u32, Frame<Held>> = BTreeMap::new();
    let mut pending: VecDeque<u32> = VecDeque::new();
    let reach = |pc: u32,
                 frame: Frame<Held>,
                 incoming: &mut BTreeMap<u32, Frame<Held>>,
                 pending: &mut VecDeque<u32>| {
        match incoming.get_mut(&pc) {
            None => {
                incoming.insert(pc, frame);
                pending.push_back(pc);
            }
            Some(known) => {
                if known.meet(&frame) {
                    pending.push_back(pc);
                }
            }
        }
    };
    for function in &listing.functions {
        reach(function.pc, setup.clone(), &mut incoming, &mut pending);
    }
    while let Some(pc) = pending.pop_front() {
        let Some(instruction) = listing.instructions.get(&pc) else {
            continue;
        };
        let entry = incoming[&pc].clone();
        for path in &instruction.paths {
            let mut frame = entry.clone();
            frame.begin();
            let evaluate =
                |frame: &Frame<Held>, term: &Term| resolve(term, frame, pool, payload_cells);
            if !fold::feasible(path, |term| evaluate(&frame, term)) {
                continue;
            }
            frame.follow(pc, &path.effects, evaluate, |_, _| {});
            if let Some(next) = path.exit.continues_at() {
                reach(next.pc, frame, &mut incoming, &mut pending);
            }
        }
        for &target in hidden.get(&pc).into_iter().flatten() {
            reach(target, entry.clone(), &mut incoming, &mut pending);
        }
    }
    (incoming, predecessors)
}

/// Resolves `term` in a frame, falling back to the post-state of an immediate predecessor
/// when a join merged away a register fact.
fn resolve_near(
    index: &Index<'_>,
    frames: &BTreeMap<u32, Frame<Held>>,
    predecessors: &BTreeMap<u32, Vec<u32>>,
    pc: u32,
    frame: &Frame<Held>,
    term: &Term,
    pool: &str,
    payload_cells: &BTreeSet<u32>,
) -> Option<Known<Held>> {
    if let Some(known) = resolve(term, frame, pool, payload_cells) {
        return Some(known);
    }
    for &pred in predecessors.get(&pc)? {
        let Some(entry) = frames.get(&pred) else {
            continue;
        };
        let instruction = index.listing().instructions.get(&pred)?;
        for path in &instruction.paths {
            let mut post = entry.clone();
            post.begin();
            let evaluate =
                |frame: &Frame<Held>, term: &Term| resolve(term, frame, pool, payload_cells);
            if !fold::feasible(path, |term| evaluate(&post, term)) {
                continue;
            }
            post.follow(pred, &path.effects, evaluate, |_, _| {});
            if let Some(known) = resolve(term, &post, pool, payload_cells) {
                return Some(known);
            }
        }
    }
    None
}

/// Folds each function once using values known after setup: common header values and the
/// global-object register representing `window`.
pub(in crate::stage2) fn scan(index: &Index<'_>, pool: &str) -> Scan {
    let mut setup = Frame::seeded(index.header());
    if let Some(global) = index.global() {
        setup.set(global, Some(Known::Ext(Held::Global)));
    }
    let input = Some(read(Scope::Input, Vec::new()));
    let empty_cells = BTreeSet::new();
    let (mut frames, mut predecessors) = frames_by_pc(index, &setup, pool, &empty_cells);
    // Publication cells hold new object literals; find them before treating their reads as
    // the input payload.
    let mut payload_cells = BTreeSet::new();
    for (&pc, instruction) in &index.listing().instructions {
        let Some(entry) = frames.get(&pc) else {
            continue;
        };
        for path in &instruction.paths {
            let mut frame = entry.clone();
            frame.begin();
            let evaluate =
                |frame: &Frame<Held>, term: &Term| resolve(term, frame, pool, &empty_cells);
            if !fold::feasible(path, |term| evaluate(&frame, term)) {
                continue;
            }
            frame.follow(pc, &path.effects, evaluate, |frame, effect| {
                if let Effect::SetCell(cell, value) = effect
                    && matches!(evaluate(frame, value), Some(Known::Object(_)))
                {
                    payload_cells.insert(*cell);
                }
            });
        }
    }
    if !payload_cells.is_empty() {
        (frames, predecessors) = frames_by_pc(index, &setup, pool, &payload_cells);
    }
    let evaluate = |frame: &Frame<Held>, term: &Term| resolve(term, frame, pool, &payload_cells);
    let mut functions: Vec<FunctionWrites> = Vec::new();
    // Options a branch replaced with zero after reading them.
    let mut zeroed: BTreeSet<Vec<String>> = BTreeSet::new();
    // The object last published into the payload cell.
    let mut publication: Option<Publication> = None;
    for (&pc, instruction) in &index.listing().instructions {
        if index.is_entry(pc) || functions.is_empty() {
            zeroed.clear();
            publication = None;
            functions.push(FunctionWrites::default());
        }
        let Some(entry) = frames.get(&pc) else {
            continue;
        };
        let function = functions
            .last_mut()
            .expect("a function was pushed before the first instruction");
        for path in &instruction.paths {
            let mut frame = entry.clone();
            frame.begin();
            // Handlers expose both forms of a call; a known undefined receiver rules one out.
            if !fold::feasible(path, |term| evaluate(&frame, term)) {
                continue;
            }
            frame.follow(pc, &path.effects, evaluate, |frame, effect| {
                let resolve = |term: &Term| evaluate(frame, term);
                if let Some((_, arguments)) = effect.call()
                    && arguments.iter().any(|argument| resolve(argument) == input)
                {
                    function.sent.get_or_insert(pc);
                }
                match effect {
                    // A branch that replaces an option it read with zero.
                    Effect::Set(register, value) => {
                        if let Some(Known::Ext(Held::Expression(Expression::Read {
                            scope: Scope::Options,
                            path,
                        }))) = frame.register(*register)
                            && let Some(Known::Literal(literal)) = resolve(value)
                            && literal.as_f64() == Some(0.0)
                        {
                            zeroed.insert(path.clone());
                        }
                    }
                    Effect::SetProperty { object, key, value } => {
                        let near = |term: &Term| {
                            resolve_near(
                                index,
                                &frames,
                                &predecessors,
                                pc,
                                frame,
                                term,
                                pool,
                                &payload_cells,
                            )
                        };
                        let target = match near(object) {
                            Some(Known::Object(id)) => WriteTarget::Object(id),
                            known if known == input => WriteTarget::Payload,
                            _ => WriteTarget::Other,
                        };
                        let Some(Known::Literal(JsValue::String(key))) = near(key) else {
                            return;
                        };
                        let resolved = near(value);
                        let mut unresolved = format!("term={value:?} resolved={resolved:?}");
                        if unresolved.len() > 400 {
                            let mut end = 400;
                            while !unresolved.is_char_boundary(end) {
                                end -= 1;
                            }
                            unresolved.truncate(end);
                            unresolved.push('…');
                        }
                        let value = match resolved {
                            Some(Known::Ext(Held::Expression(option)))
                                if matches!(&option, Expression::Read { scope: Scope::Options, path }
                                    if zeroed.contains(path)) =>
                            {
                                Written::Expression(Expression::OrZero {
                                    value: Box::new(option),
                                })
                            }
                            Some(Known::Ext(Held::Elapsed)) => Written::Elapsed,
                            Some(Known::Ext(Held::Now)) => Written::Now,
                            Some(Known::Undefined) => Written::Removed,
                            // Function-valued fields are omitted during serialization.
                            Some(Known::Ext(Held::Function)) => return,
                            known => known
                                .and_then(expression)
                                .map_or(Written::Browser(unresolved), Written::Expression),
                        };
                        function.writes.push(Write {
                            pc,
                            target,
                            key,
                            value,
                        });
                    }
                    Effect::SetCell(cell, value)
                        if is_payload(*cell, &payload_cells) =>
                    {
                        if let Some(Known::Object(id)) = resolve(value) {
                            publication = Some(Publication { object: id, pc });
                        }
                    }
                    _ => {}
                }
            });
        }
        function.published = function.published.or(publication);
    }
    Scan(functions)
}
