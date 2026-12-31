//! Serialises the initial payload in the binary format used by the challenge script.
//!
//! The script writes payload properties through the VM's object interface, then passes the
//! object to a serialiser defined by the initial program. The serialiser emits a fixed schema:
//! a short header, one presence byte and a fixed-width or length-prefixed value for each of 57
//! slots, and a footer containing the page language.

use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexSet;

use crate::challenge::payload::Field;
use crate::challenge::state::ScriptState;
use crate::js::{JsObject, JsValue, Payload};

const PREFIX: [u8; 11] = [1, 0, 0, 0, 0, 0, 0, 0, 161, 0, 0];
const TRAILER: [u8; 47] = [
    242, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const FIELD_COUNT: usize = 51;
const TEMPLATE_FIELD_COUNT: usize = 47;
const LOCALE_FIELD: usize = 21;
const DEFAULT_LOCALE: &str = "en-us";

#[derive(Clone, Copy)]
enum SlotKind {
    String,
    U8,
    U32,
    U64,
    Dynamic,
}

use SlotKind::{Dynamic, String as Text, U8, U32, U64};

/// The payload's fixed wire slots, in order. Each entry names the payload field index and
/// encoding stored in that slot; `None` slots are always zero.
const SLOTS: [Option<(usize, SlotKind)>; 57] = [
    Some((37, U32)),
    None,
    Some((41, U64)),
    Some((38, U32)),
    Some((29, Text)),
    Some((30, Text)),
    Some((16, Text)),
    Some((35, U64)),
    Some((46, Dynamic)),
    Some((39, U32)),
    Some((33, Text)),
    Some((9, Text)),
    Some((0, Text)),
    Some((28, Text)),
    None,
    Some((4, Text)),
    Some((7, U64)),
    Some((5, U64)),
    Some((24, Text)),
    Some((49, U64)),
    None,
    None,
    Some((36, U32)),
    Some((22, Text)),
    None,
    Some((43, U64)),
    None,
    Some((47, Dynamic)),
    Some((31, Text)),
    Some((42, U64)),
    None,
    Some((48, Dynamic)),
    Some((8, U8)),
    None,
    Some((40, U64)),
    None,
    Some((11, U8)),
    None,
    Some((50, Dynamic)),
    Some((2, U8)),
    Some((44, U64)),
    Some((23, Text)),
    Some((6, U64)),
    None,
    None,
    Some((32, Text)),
    Some((1, Text)),
    Some((25, Text)),
    Some((10, Text)),
    Some((15, Text)),
    None,
    None,
    None,
    Some((34, U64)),
    None,
    Some((45, Text)),
    Some((3, U8)),
];

/// Maps each wire field index to the payload property holding it.
pub(crate) struct FieldSlots {
    names: [Option<String>; FIELD_COUNT],
    known: IndexSet<String>,
}

impl FieldSlots {
    /// Assigns the template fields their script positions and the sender's fields their
    /// appended positions.
    pub(crate) fn from_parts(fields: &[Field], state: &ScriptState) -> Result<Self> {
        ensure!(
            fields.len() <= TEMPLATE_FIELD_COUNT,
            "binary payload template has {} fields, expected at most {TEMPLATE_FIELD_COUNT}",
            fields.len()
        );
        let mut names: [Option<String>; FIELD_COUNT] = std::array::from_fn(|_| None);
        for (index, field) in fields.iter().enumerate() {
            names[index] = Some(field.name.clone());
        }
        if let Some(timing) = &state.timing {
            names[47] = Some(timing.option.clone());
        }
        if let Some(log) = &state.post_log {
            names[48] = Some(log.option.clone());
        }
        if let Some(elapsed) = &state.elapsed {
            names[49] = Some(elapsed.key.clone());
        }

        let log_key = state.post_log.as_ref().map(|log| log.option.as_str());
        let mut forwarded = state
            .forwarded
            .iter()
            .filter(|key| Some(key.as_str()) != log_key);
        if let Some(key) = forwarded.next() {
            ensure!(
                forwarded.next().is_none(),
                "the binary payload schema holds one forwarded option"
            );
            names[50] = Some(key.clone());
        }

        let known = names.iter().flatten().cloned().collect();
        Ok(Self { names, known })
    }

    fn name(&self, index: usize) -> Option<&str> {
        self.names[index].as_deref()
    }

    /// Field names by wire index, for diagnostics.
    pub(crate) fn debug_names(&self) -> [Option<String>; FIELD_COUNT] {
        self.names.clone()
    }
}

/// Serialises `payload` into the binary representation the challenge script's serialiser emits.
pub(crate) fn serialize(payload: &Payload, slots: &FieldSlots) -> Result<Vec<u8>> {
    for key in payload.keys() {
        ensure!(
            slots.known.contains(key),
            "payload field {key} is not in the binary payload schema"
        );
    }

    let locale = slots
        .name(LOCALE_FIELD)
        .and_then(|name| payload.get(name))
        .and_then(JsValue::as_str)
        .unwrap_or(DEFAULT_LOCALE);

    let mut out = Vec::new();
    out.extend_from_slice(&PREFIX);
    for slot in SLOTS {
        let value = slot.and_then(|(field, kind)| {
            let name = slots.name(field)?;
            let value = payload.get(name)?;
            (!value.is_undefined()).then_some((kind, value))
        });
        let Some((kind, value)) = value else {
            out.push(0);
            continue;
        };
        out.push(1);
        match kind {
            Text => write_string(
                &mut out,
                value
                    .as_str()
                    .context("binary string field is not a string")?,
            )?,
            U8 => out.push(byte(value)?),
            U32 => out.extend_from_slice(&u32::try_from(unsigned(value)?)?.to_le_bytes()),
            U64 => out.extend_from_slice(&unsigned(value)?.to_le_bytes()),
            Dynamic => write_dynamic(&mut out, value)?,
        }
    }
    out.extend_from_slice(&TRAILER);
    write_string(&mut out, locale)?;
    out.extend_from_slice(&[0, 0, 0]);
    Ok(out)
}

fn write_string(out: &mut Vec<u8>, text: &str) -> Result<()> {
    let length = u16::try_from(text.len()).context("binary payload string is too long")?;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    Ok(())
}

fn byte(value: &JsValue) -> Result<u8> {
    match value {
        JsValue::Bool(value) => Ok(u8::from(*value)),
        JsValue::Number(_) => {
            u8::try_from(unsigned(value)?).context("binary byte field is out of range")
        }
        _ => bail!("binary byte field is not a number or boolean"),
    }
}

fn unsigned(value: &JsValue) -> Result<u64> {
    value
        .as_u64()
        .context("binary integer field is not a nonnegative integer")
}

fn write_dynamic(out: &mut Vec<u8>, value: &JsValue) -> Result<()> {
    match value {
        JsValue::String(text) => {
            out.push(5);
            write_string(out, text)
        }
        JsValue::Number(number) if number.fract() == 0.0 => {
            let integer = i32::try_from(*number as i64).ok();
            if let (Some(integer), true) = (
                integer,
                (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(number),
            ) {
                out.push(3);
                out.extend_from_slice(&integer.to_le_bytes());
                Ok(())
            } else {
                write_double(out, *number)
            }
        }
        JsValue::Number(number) => write_double(out, *number),
        JsValue::Array(values) => {
            let count = u16::try_from(values.len()).context("binary payload array is too long")?;
            out.push(8);
            out.extend_from_slice(&count.to_le_bytes());
            for value in values {
                write_dynamic(out, value)?;
            }
            Ok(())
        }
        JsValue::Object(properties) => {
            out.push(10);
            write_object(out, properties)
        }
        JsValue::Undefined => bail!("undefined dynamic payload value"),
        JsValue::Null => bail!("null dynamic payload value"),
        JsValue::Bool(_) => bail!("boolean dynamic payload value"),
    }
}

fn write_double(out: &mut Vec<u8>, number: f64) -> Result<()> {
    ensure!(number.is_finite(), "binary payload number is not finite");
    out.push(4);
    out.extend_from_slice(&number.to_le_bytes());
    Ok(())
}

fn write_object(out: &mut Vec<u8>, properties: &JsObject) -> Result<()> {
    for value in properties.values() {
        if value.is_undefined() {
            out.push(0);
            continue;
        }
        out.push(1);
        write_dynamic(out, value)?;
    }
    Ok(())
}

/// A parsed serializer schema and the slot order used for a payload.
#[derive(Clone, Debug)]
pub(crate) struct SecondSchema {
    pub schema: JsonValue,
    pub tag: u8,
}

/// The per-session second-stage serializer configuration recovered from a response program.
#[derive(Clone, Debug)]
pub(crate) struct SecondSerialization {
    pub probes: Vec<SecondSchema>,
    pub main: TaggedOrder,
    pub metadata: TaggedOrder,
    pub prefix: [u8; 8],
}

/// A root tag and the order in which schema slot keys are serialized.
#[derive(Clone, Debug)]
pub(crate) struct TaggedOrder {
    pub tag: u8,
    pub order: Vec<usize>,
}

/// The initial program's binary schemas and declaration name table.
#[derive(Clone, Debug)]
pub(crate) struct InitialSerialization {
    pub main: JsonValue,
    pub metadata: JsonValue,
    pub fields: Vec<String>,
    /// Partial field-name tables that can fill slots the primary table overloads.
    pub alternates: Vec<Vec<Option<String>>>,
    pub main_order: TaggedOrder,
    pub metadata_order: TaggedOrder,
    pub prefix: [u8; 8],
}

/// Verified first-stage framing used when the initial program does not expose its config maps.
const FALLBACK_PREFIX: [u8; 8] = [1, 0, 0, 0, 0, 0, 0, 0];
const FALLBACK_MAIN_TAG: u8 = 0xa1;
const FALLBACK_META_TAG: u8 = 0xf2;
const FALLBACK_MAIN_ORDER: [usize; 58] = [
    7, 35, 25, 19, 28, 31, 17, 36, 55, 33, 38, 32, 22, 8, 14, 15, 13, 50, 2, 4, 16, 5, 42, 56,
    24, 40, 18, 30, 6, 1, 20, 27, 10, 0, 11, 9, 26, 41, 47, 46, 51, 12, 29, 34, 3, 57, 21, 44,
    39, 48, 54, 53, 43, 52, 23, 45, 37, 49,
];
const FALLBACK_META_ORDER: [usize; 7] = [2, 4, 1, 0, 5, 3, 6];

use std::collections::HashMap;

use serde_json::Value as JsonValue;

use crate::vm::{Constant, Effect, Listing, Term};

#[derive(Clone, Debug)]
enum SimpleValue {
    Scalar(JsValue),
    Container(u32),
    Unknown(String),
}

impl SimpleValue {
    fn unknown(term: &Term) -> Self {
        let mut text = format!("{term:?}");
        if text.len() > 240 {
            let mut end = 240;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            text.truncate(end);
            text.push('…');
        }
        Self::Unknown(text)
    }
}

struct Containers {
    values: HashMap<u32, std::collections::BTreeMap<String, SimpleValue>>,
    cells: HashMap<u32, SimpleValue>,
    header_containers: Vec<u32>,
    reg_origins: HashMap<u8, String>,
    creation_pc: HashMap<u32, u32>,
    assignments: HashMap<u32, Vec<String>>,
    unresolved_properties: Vec<String>,
    current_pc: u32,
    next: u32,
}

impl Containers {
    fn new() -> Self {
        Self {
            values: HashMap::new(),
            cells: HashMap::new(),
            header_containers: Vec::new(),
            reg_origins: HashMap::new(),
            creation_pc: HashMap::new(),
            assignments: HashMap::new(),
            unresolved_properties: Vec::new(),
            current_pc: 0,
            next: 0,
        }
    }

    fn create(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        self.values.insert(id, std::collections::BTreeMap::new());
        self.creation_pc.insert(id, self.current_pc);
        id
    }

    fn set(&mut self, id: u32, key: String, value: SimpleValue) {
        if let Some(map) = self.values.get_mut(&id) {
            map.insert(key, value);
        }
    }
}

fn key_string(value: &SimpleValue) -> Option<String> {
    let SimpleValue::Scalar(value) = value else {
        return None;
    };
    match value {
        JsValue::String(text) => Some(text.clone()),
        JsValue::Number(number) if number.fract() == 0.0 && *number >= 0.0 => {
            Some((*number as u64).to_string())
        }
        JsValue::Bool(value) => Some(value.to_string()),
        _ => None,
    }
}

fn eval_simple(
    term: &Term,
    registers: &HashMap<u8, SimpleValue>,
    temps: &[SimpleValue],
    containers: &mut Containers,
) -> SimpleValue {
    match term {
        Term::Const(Constant::Number(number)) => SimpleValue::Scalar(JsValue::Number(*number)),
        Term::Const(Constant::String(text)) => SimpleValue::Scalar(JsValue::String(text.clone())),
        Term::Const(Constant::Bool(value)) => SimpleValue::Scalar(JsValue::Bool(*value)),
        Term::Const(Constant::Null) => SimpleValue::Scalar(JsValue::Null),
        Term::Const(Constant::Undefined) => SimpleValue::Scalar(JsValue::Undefined),
        Term::Reg(register) => registers
            .get(register)
            .cloned()
            .unwrap_or_else(|| SimpleValue::Unknown(format!("missing register {register}"))),
        Term::Temp(index) => temps
            .get(*index)
            .cloned()
            .unwrap_or_else(|| SimpleValue::Unknown(format!("missing temp {index}"))),
        Term::Cell(cell) => containers
            .cells
            .get(cell)
            .cloned()
            .unwrap_or_else(|| SimpleValue::Unknown(format!("missing cell {cell}"))),
        Term::Get(receiver, key) => {
            let receiver = eval_simple(receiver, registers, temps, containers);
            let key = eval_simple(key, registers, temps, containers);
            match (receiver, key_string(&key)) {
                (SimpleValue::Container(id), Some(key)) if key == "length" => containers
                    .values
                    .get(&id)
                    .map(|map| SimpleValue::Scalar(JsValue::Number(map.len() as f64)))
                    .unwrap_or_else(|| SimpleValue::unknown(term)),
                (SimpleValue::Container(id), Some(key)) => containers
                    .values
                    .get(&id)
                    .and_then(|map| map.get(&key))
                    .cloned()
                    .unwrap_or_else(|| SimpleValue::Unknown(format!("missing property {key}"))),
                (SimpleValue::Scalar(JsValue::String(text)), Some(key)) if key == "length" => {
                    SimpleValue::Scalar(JsValue::Number(text.len() as f64))
                }
                (SimpleValue::Scalar(JsValue::String(text)), Some(key)) => key
                    .parse::<usize>()
                    .ok()
                    .and_then(|index| text.get(index..index + 1).map(str::to_owned))
                    .map(|text| SimpleValue::Scalar(JsValue::String(text)))
                    .unwrap_or_else(|| SimpleValue::unknown(term)),
                _ => SimpleValue::unknown(term),
            }
        }
        Term::Call {
            callee,
            this: None,
            arguments,
        } if arguments.is_empty()
            && matches!(
                callee.as_ref(),
                Term::Get(receiver, key)
                    if matches!(receiver.as_ref(), Term::Field(field) if field == "l")
                        && matches!(key.as_ref(), Term::Const(Constant::Number(number)) if *number == 2.0)
            ) =>
        {
            SimpleValue::Container(containers.create())
        }
        Term::Call {
            callee,
            this: None,
            arguments,
        } if arguments.is_empty() => {
            let _ = callee;
            SimpleValue::unknown(term)
        }
        Term::Array(elements) => {
            let id = containers.create();
            for (index, element) in elements.iter().enumerate() {
                let value = eval_simple(element, registers, temps, containers);
                containers.set(id, index.to_string(), value);
            }
            SimpleValue::Container(id)
        }
        Term::Binary(oxc::syntax::operator::BinaryOperator::Addition, left, right) => {
            let (left, right) = (
                eval_simple(left, registers, temps, containers),
                eval_simple(right, registers, temps, containers),
            );
            match (left, right) {
                (
                    SimpleValue::Scalar(JsValue::Number(a)),
                    SimpleValue::Scalar(JsValue::Number(b)),
                ) => SimpleValue::Scalar(JsValue::Number(a + b)),
                (
                    SimpleValue::Scalar(JsValue::String(a)),
                    SimpleValue::Scalar(JsValue::String(b)),
                ) => SimpleValue::Scalar(JsValue::String(a + &b)),
                (
                    SimpleValue::Scalar(JsValue::String(a)),
                    SimpleValue::Scalar(JsValue::Number(b)),
                ) => SimpleValue::Scalar(JsValue::String(format!("{a}{b}"))),
                (
                    SimpleValue::Scalar(JsValue::Number(a)),
                    SimpleValue::Scalar(JsValue::String(b)),
                ) => SimpleValue::Scalar(JsValue::String(format!("{a}{b}"))),
                _ => SimpleValue::unknown(term),
            }
        }
        _ => SimpleValue::unknown(term),
    }
}

fn scan_containers(listing: &Listing) -> Containers {
    scan_containers_preferring(listing, false)
}

fn scan_containers_preferring(listing: &Listing, prefer_property: bool) -> Containers {
    let mut registers: HashMap<u8, SimpleValue> = HashMap::new();
    let mut temps: Vec<SimpleValue> = Vec::new();
    let mut containers = Containers::new();
    for instruction in listing.instructions.values() {
        containers.current_pc = instruction.pc;
        let property_path = instruction
            .paths
            .iter()
            .find(|path| path.effects.iter().any(|effect| matches!(effect, Effect::SetProperty { .. })));
        let assignment_path = instruction.paths.iter().find(|path| {
            path.effects.iter().any(|effect| {
                matches!(
                    effect,
                    Effect::Set(_, _)
                        | Effect::Let(_, _)
                        | Effect::SetProperty { .. }
                        | Effect::SetCell(_, _)
                        | Effect::NewCell(_)
                )
            })
        });
        let Some(path) = (if prefer_property {
            property_path.or(assignment_path)
        } else {
            assignment_path.or(property_path)
        })
        .or_else(|| instruction.paths.first())
        else {
            continue;
        };
        for effect in &path.effects {
            effect.visit_terms(&mut |term| {
                let Term::Call {
                    callee,
                    this: None,
                    arguments,
                } = term
                else {
                    return;
                };
                let is_header_write = matches!(
                    callee.as_ref(),
                    Term::Get(receiver, key)
                        if matches!(receiver.as_ref(), Term::Field(field) if field == "l")
                            && matches!(key.as_ref(), Term::Const(Constant::Number(number)) if *number == 35.0)
                );
                if !is_header_write
                    || arguments.len() < 3
                    || !matches!(
                        arguments.get(1),
                        Some(Term::Const(Constant::Number(number))) if *number == 9.0
                    )
                {
                    return;
                }
                let container = match arguments.get(2) {
                    Some(Term::Reg(register)) => registers.get(register),
                    Some(Term::Temp(index)) => temps.get(*index),
                    _ => None,
                };
                if let Some(SimpleValue::Container(id)) = container
                    && !containers.header_containers.contains(id)
                {
                    containers.header_containers.push(*id);
                }
            });
            match effect {
                Effect::Let(index, term) => {
                    let value = eval_simple(term, &registers, &temps, &mut containers);
                    if temps.len() <= *index {
                        temps.resize(index + 1, SimpleValue::Unknown("unset temp".to_owned()));
                    }
                    temps[*index] = value;
                }
                Effect::Set(register, term) => {
                    let value = eval_simple(term, &registers, &temps, &mut containers);
                    let mut origin = format!("pc {} term {term:?} => {value:?}", instruction.pc);
                    if origin.len() > 400 {
                        let mut end = 400;
                        while !origin.is_char_boundary(end) {
                            end -= 1;
                        }
                        origin.truncate(end);
                        origin.push('…');
                    }
                    containers.reg_origins.insert(*register, origin);
                    registers.insert(*register, value);
                }
                Effect::SetCell(cell, term) => {
                    let value = eval_simple(term, &registers, &temps, &mut containers);
                    containers.cells.insert(*cell, value);
                }
                Effect::NewCell(cell) => {
                    containers.cells.insert(
                        *cell,
                        SimpleValue::Unknown(format!("new cell {cell} at pc {}", instruction.pc)),
                    );
                }
                Effect::SetProperty { object, key, value } => {
                    let object = eval_simple(object, &registers, &temps, &mut containers);
                    let SimpleValue::Container(id) = object else {
                        if containers.unresolved_properties.len() < 60 {
                            let mut summary = format!(
                                "pc {} object {:?} key {:?} value {:?}",
                                instruction.pc, object, key, value
                            );
                            if summary.len() > 300 {
                                let mut end = 300;
                                while !summary.is_char_boundary(end) {
                                    end -= 1;
                                }
                                summary.truncate(end);
                                summary.push('…');
                            }
                            containers.unresolved_properties.push(summary);
                        }
                        continue;
                    };
                    let key = eval_simple(key, &registers, &temps, &mut containers);
                    let key_text = key_string(&key);
                    let value = eval_simple(value, &registers, &temps, &mut containers);
                    let mut summary = format!(
                        "pc {} key {:?} value {:?}",
                        instruction.pc, key, value
                    );
                    if summary.len() > 300 {
                        let mut end = 300;
                        while !summary.is_char_boundary(end) {
                            end -= 1;
                        }
                        summary.truncate(end);
                        summary.push('…');
                    }
                    let list = containers.assignments.entry(id).or_default();
                    if list.len() < 200 {
                        list.push(summary);
                    }
                    let Some(key) = key_text else {
                        continue;
                    };
                    containers.set(id, key, value);
                }
                _ => {}
            }
        }
    }
    containers
}

fn config_candidate(containers: &Containers, id: u32, size: usize) -> Option<TaggedOrder> {
    let map = containers.values.get(&id)?;
    let Some(SimpleValue::Scalar(JsValue::Number(tag))) = map.get("0") else {
        return None;
    };
    let tag = u8::try_from(*tag as i64).ok()?;
    let Some(SimpleValue::Container(order_id)) = map.get("1") else {
        return None;
    };
    let order_map = containers.values.get(order_id)?;
    if order_map.len() != size {
        return None;
    }
    let mut order = Vec::with_capacity(size);
    for index in 0..size {
        let Some(SimpleValue::Scalar(JsValue::Number(value))) = order_map.get(&index.to_string())
        else {
            return None;
        };
        if *value < 0.0 || value.fract() != 0.0 {
            return None;
        }
        let value = *value as usize;
        order.push(value);
    }
    let mut sorted = order.clone();
    sorted.sort_unstable();
    (sorted == (0..size).collect::<Vec<_>>()).then_some(TaggedOrder { tag, order })
}

fn find_config(containers: &Containers, size: usize) -> Option<TaggedOrder> {
    let mut found = None;
    for &id in containers.values.keys() {
        if let Some(config) = config_candidate(containers, id, size) {
            if found.is_some() {
                return None;
            }
            found = Some(config);
        }
    }
    found
}

fn json_entries(schema: &JsonValue) -> Option<&Vec<JsonValue>> {
    let values = schema.as_array()?;
    (values.first()?.as_u64()? == 16).then_some(())?;
    values.get(1)?.as_array()
}

fn register_origins(reason: &str, origins: &HashMap<u8, String>) -> String {
    let mut seen = Vec::new();
    let mut notes = Vec::new();
    for part in reason.split("Reg(").skip(1) {
        let digits: String = part
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let Ok(register) = digits.parse::<u8>() else {
            continue;
        };
        if seen.contains(&register) {
            continue;
        }
        seen.push(register);
        if let Some(origin) = origins.get(&register) {
            if notes.len() < 3 {
                notes.push(format!("Reg({register}): {origin}"));
            }
        } else {
            if notes.len() < 3 {
                notes.push(format!("Reg({register}): never set"));
            }
        }
    }
    if notes.is_empty() {
        String::new()
    } else {
        format!(" [{}]", notes.join(" | "))
    }
}

/// Recovers the initial binary payload schemas and declaration field table.
pub(crate) fn read_initial(listing: &Listing) -> Result<InitialSerialization> {
    use crate::challenge::is_hex_name;
    let mut main = None;
    let mut metadata = None;
    let mut schema_strings = 0usize;
    for instruction in listing.instructions.values() {
        for path in &instruction.paths {
            for effect in &path.effects {
                let mut texts = Vec::new();
                let term = match effect {
                    Effect::Set(_, term) | Effect::Let(_, term) | Effect::SetCell(_, term) => term,
                    Effect::SetProperty { value, .. } => value.as_ref(),
                    _ => continue,
                };
                term.visit(&mut |term| {
                    if let Term::Const(Constant::String(text)) = term {
                        texts.push(text.clone());
                    }
                });
                for text in texts {
                    if !text.starts_with("[16,") {
                        continue;
                    }
                    schema_strings += 1;
                    let Ok(schema) = serde_json::from_str::<JsonValue>(&text) else {
                        continue;
                    };
                    let Some(entries) = json_entries(&schema) else {
                        continue;
                    };
                    if entries.len() == 58 && main.is_none() {
                        main = Some(schema);
                    } else if entries.len() == 7 && metadata.is_none() {
                        metadata = Some(schema);
                    }
                }
            }
        }
    }
    let containers = scan_containers(listing);
    let preferred = scan_containers_preferring(listing, true);
    let mut tables: Vec<Vec<Option<String>>> = Vec::new();
    let mut table_notes: Vec<String> = Vec::new();
    let mut candidate_maps = 0usize;
    for (label, containers) in [("default", &containers), ("property", &preferred)] {
        for (id, map) in &containers.values {
            if map.len() < 40 {
                continue;
            }
            let mut names = Vec::with_capacity(map.len());
            let mut strings = 0;
            let mut missing = Vec::new();
            let mut ok = true;
            for index in 0..map.len() {
                match map.get(&index.to_string()) {
                    Some(SimpleValue::Scalar(JsValue::String(name))) if is_hex_name(name) => {
                        names.push(Some(name.clone()));
                        strings += 1;
                    }
                    Some(SimpleValue::Unknown(reason)) => {
                        names.push(None);
                        if missing.len() < 8 {
                            let origins = register_origins(reason, &containers.reg_origins);
                            missing.push(format!("{index}={reason}{origins}"));
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && strings >= 40 {
                candidate_maps += 1;
                if !missing.is_empty() {
                    let assignments = containers
                        .assignments
                        .get(id)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let mut suspicious: Vec<&str> = assignments
                        .iter()
                        .map(String::as_str)
                        .filter(|entry| entry.contains("Unknown"))
                        .take(4)
                        .collect();
                    if suspicious.len() < 4 {
                        for entry in assignments.iter().take(2) {
                            if !suspicious.contains(&entry.as_str()) {
                                suspicious.push(entry);
                            }
                        }
                    }
                    let unresolved: Vec<&str> = containers
                        .unresolved_properties
                        .iter()
                        .map(String::as_str)
                        .take(3)
                        .collect();
                    table_notes.push(format!(
                        "{label} table id {id} created pc {:?} len {} strings {} missing [{}] \
                         assignments {} suspicious [{}] unresolved [{}]",
                        containers.creation_pc.get(id),
                        names.len(),
                        strings,
                        missing.join(", "),
                        assignments.len(),
                        suspicious.join(" || "),
                        unresolved.join(" || ")
                    ));
                }
                tables.push(names);
            }
        }
    }
    let fields_table = tables
        .iter()
        .filter(|table| table.iter().all(Option::is_some))
        .max_by_key(|table| table.len())
        .with_context(|| {
            format!(
                "initial listing has no complete field-name table (schema strings {schema_strings}, \
                 candidate tables {candidate_maps}, failures {}, containers {}, notes: {})",
                listing.failures.len(),
                containers.values.len(),
                table_notes.join(" | ")
            )
        })?;
    let fields = fields_table
        .iter()
        .map(|name| name.clone().unwrap_or_default())
        .collect::<Vec<_>>();
    let alternates = tables
        .into_iter()
        .filter(|table| table.iter().any(Option::is_none))
        .collect();
    let main_order = find_config(&containers, 58).unwrap_or_else(|| TaggedOrder {
        tag: FALLBACK_MAIN_TAG,
        order: FALLBACK_MAIN_ORDER.to_vec(),
    });
    let metadata_order = find_config(&containers, 7).unwrap_or_else(|| TaggedOrder {
        tag: FALLBACK_META_TAG,
        order: FALLBACK_META_ORDER.to_vec(),
    });
    let prefix = find_prefix(&containers).unwrap_or(FALLBACK_PREFIX);
    Ok(InitialSerialization {
        main: main.with_context(|| {
            format!(
                "initial listing has no 58-entry main schema (schema strings {schema_strings}, \
                 failures {})",
                listing.failures.len()
            )
        })?,
        metadata: metadata.with_context(|| {
            format!(
                "initial listing has no 7-entry metadata schema (schema strings {schema_strings}, \
                 failures {})",
                listing.failures.len()
            )
        })?,
        fields,
        alternates,
        main_order,
        metadata_order,
        prefix,
    })
}

/// Serializes the first payload using the initial program's recovered schemas and wire layout.
pub(crate) fn serialize_initial(
    initial: &InitialSerialization,
    payload: &Payload,
) -> Result<Vec<u8>> {
    let mut main = JsObject::new();
    for (index, name) in initial.fields.iter().enumerate().take(58) {
        if let Some(value) = payload.get(name) {
            main.insert(index.to_string(), value.clone());
        }
    }
    // The required u16 slot is always numeric on the wire; the template's global fallback can
    // supply a string when the initial program's value was not recovered.
    if main.get("57").and_then(JsValue::as_u64).is_none() {
        main.insert("57".to_owned(), JsValue::Number(0.0));
    }
    let token = [61usize, 59]
        .into_iter()
        .find_map(|index| {
            initial
                .fields
                .get(index)
                .and_then(|name| payload.get(name))
                .and_then(JsValue::as_str)
        })
        .unwrap_or_default();
    let locale = initial
        .fields
        .get(62)
        .and_then(|name| payload.get(name))
        .and_then(JsValue::as_str)
        .unwrap_or("en-us");

    let mut counters = JsObject::new();
    for index in 0..8 {
        counters.insert(index.to_string(), JsValue::Number(0.0));
    }
    let mut metadata = JsObject::new();
    metadata.insert("0".to_owned(), JsValue::Object(counters));
    metadata.insert("1".to_owned(), JsValue::Array(Vec::new()));
    metadata.insert("2".to_owned(), JsValue::Bool(false));
    metadata.insert("3".to_owned(), JsValue::Number(0.0));
    metadata.insert(
        "4".to_owned(),
        JsValue::Array(vec![
            JsValue::Number(1.0),
            JsValue::Object(JsObject::from_iter([(
                "1".to_owned(),
                JsValue::String(token.to_owned()),
            )])),
        ]),
    );
    metadata.insert("5".to_owned(), JsValue::String(locale.to_owned()));
    metadata.insert("6".to_owned(), JsValue::Array(Vec::new()));

    let mut out = initial.prefix.to_vec();
    out.extend(
        serialize_schema(
            &initial.main,
            &JsValue::Object(main),
            Some(&initial.main_order.order),
            Some(initial.main_order.tag),
        )
        .context("serializing initial main binary payload")?,
    );
    out.extend(
        serialize_schema(
            &initial.metadata,
            &JsValue::Object(metadata),
            Some(&initial.metadata_order.order),
            Some(initial.metadata_order.tag),
        )
        .context("serializing initial metadata binary payload")?,
    );
    Ok(out)
}

fn owner_functions(listing: &Listing) -> Vec<u32> {
    let mut functions: Vec<u32> = listing
        .functions
        .iter()
        .map(|function| function.pc)
        .collect();
    functions.sort_unstable();
    functions.dedup();
    functions
}

fn owner_of(functions: &[u32], pc: u32) -> u32 {
    functions
        .iter()
        .rev()
        .find(|&&function| function <= pc)
        .copied()
        .unwrap_or(0)
}

fn string_constants(term: &Term, out: &mut Vec<String>) {
    term.visit(&mut |term| {
        if let Term::Const(Constant::String(text)) = term {
            out.push(text.clone());
        }
    });
}

fn find_prefix(containers: &Containers) -> Option<[u8; 8]> {
    let mut found = None;
    for id in &containers.header_containers {
        let map = containers.values.get(id)?;
        if map.len() != 8 {
            continue;
        }
        let mut bytes = [0u8; 8];
        let mut valid = true;
        for (index, byte) in bytes.iter_mut().enumerate() {
            match map.get(&index.to_string()) {
                Some(SimpleValue::Scalar(JsValue::Number(number)))
                    if number.fract() == 0.0 && *number >= 0.0 && *number <= 255.0 =>
                {
                    *byte = *number as u8;
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            if found.is_some() {
                return None;
            }
            found = Some(bytes);
        }
    }
    found
}

/// Recovers per-probe schemas and the main/metadata serializers from a response program.
pub(crate) fn read_second(
    listing: &Listing,
    probe_count: usize,
) -> Result<Option<SecondSerialization>> {
    let functions = owner_functions(listing);
    let mut wrappers: HashMap<u32, SecondSchema> = HashMap::new();
    for instruction in listing.instructions.values() {
        let owner = owner_of(&functions, instruction.pc);
        for path in &instruction.paths {
            for effect in &path.effects {
                let mut terms = Vec::new();
                let term = match effect {
                    Effect::Set(_, term) | Effect::Let(_, term) | Effect::SetCell(_, term) => term,
                    Effect::SetProperty { value, .. } => value.as_ref(),
                    _ => continue,
                };
                string_constants(term, &mut terms);
                for text in terms {
                    if !text.starts_with("[16,") {
                        continue;
                    }
                    let Ok(schema) = serde_json::from_str::<JsonValue>(&text) else {
                        continue;
                    };
                    let Some(entries) = json_entries(&schema) else {
                        continue;
                    };
                    let values = schema.as_array().expect("schema checked as array");
                    let Some(tag) = values.get(2).and_then(JsonValue::as_u64) else {
                        continue;
                    };
                    if entries.len() <= 30 {
                        wrappers.entry(owner).or_insert(SecondSchema {
                            schema,
                            tag: u8::try_from(tag).context("probe schema tag out of range")?,
                        });
                    }
                }
            }
        }
    }
    if wrappers.is_empty() {
        return Ok(None);
    }
    let mut callers: HashMap<u32, Vec<u32>> = HashMap::new();
    for instruction in listing.instructions.values() {
        let caller = owner_of(&functions, instruction.pc);
        for path in &instruction.paths {
            for effect in &path.effects {
                let mut terms = Vec::new();
                match effect {
                    Effect::Set(_, term) | Effect::Let(_, term) | Effect::SetCell(_, term) => {
                        terms.push(term);
                    }
                    Effect::SetProperty { object, key, value } => {
                        terms.extend([object.as_ref(), key.as_ref(), value.as_ref()]);
                    }
                    _ => {}
                }
                for term in terms {
                    term.visit(&mut |term| {
                        if let Term::Closure { pc, .. } = term {
                            if wrappers.contains_key(pc) {
                                callers.entry(caller).or_default().push(*pc);
                            }
                        }
                    });
                }
            }
        }
    }
    let (_, order) = callers
        .into_iter()
        .map(|(caller, list)| {
            let mut unique = Vec::new();
            for wrapper in list {
                if !unique.contains(&wrapper) {
                    unique.push(wrapper);
                }
            }
            (caller, unique)
        })
        .max_by_key(|(_, unique)| unique.len())
        .context("the response program has no probe serializer calls")?;
    ensure!(
        order.len() == probe_count,
        "the response program serializes {} probe schemas for {probe_count} probes",
        order.len()
    );
    let probes = order
        .into_iter()
        .map(|wrapper| {
            wrappers
                .get(&wrapper)
                .cloned()
                .with_context(|| format!("missing probe schema for wrapper {wrapper}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let containers = scan_containers(listing);
    let main = find_config(&containers, 58)
        .context("the response program has no main binary serializer config")?;
    let metadata = find_config(&containers, 7)
        .context("the response program has no metadata binary serializer config")?;
    let prefix =
        find_prefix(&containers).context("the response program has no eight-byte header prefix")?;
    Ok(Some(SecondSerialization {
        probes,
        main,
        metadata,
        prefix,
    }))
}

fn json_key_string(key: &JsonValue) -> Option<String> {
    match key {
        JsonValue::String(text) => Some(text.clone()),
        JsonValue::Number(number) => number.as_u64().map(|value| value.to_string()),
        _ => None,
    }
}

fn node_tag(node: &JsonValue) -> Result<u64> {
    node.get(0)
        .and_then(JsonValue::as_u64)
        .context("binary schema node has no type")
}

fn number_from(value: &JsValue) -> Result<f64> {
    value
        .as_f64()
        .context("binary payload number field is not a number")
}

fn write_varint(out: &mut Vec<u8>, mut value: usize) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn matches_schema(descriptor: Option<&JsonValue>, value: &JsValue) -> bool {
    if value.is_undefined() {
        return false;
    }
    let Some(descriptor) = descriptor else {
        return true;
    };
    let Some(descriptor) = descriptor.as_array() else {
        return true;
    };
    let Some(tag) = descriptor.first().and_then(JsonValue::as_u64) else {
        return true;
    };
    match tag {
        0..=5 | 11 => matches!(value, JsValue::Number(_)),
        6 => matches!(value, JsValue::Bool(_)),
        7 | 8 | 12 => matches!(value, JsValue::String(_)),
        10 => match descriptor.get(1) {
            Some(JsonValue::Array(kind)) if kind.first().and_then(JsonValue::as_u64) == Some(2) => {
                matches!(value, JsValue::Object(_))
            }
            Some(JsonValue::Array(kind)) if kind.first().and_then(JsonValue::as_u64) == Some(3) => {
                matches!(value, JsValue::Object(_))
            }
            _ => true,
        },
        14 | 19 => matches_schema(descriptor.get(2), value),
        15 => matches!(value, JsValue::Array(_)),
        16 => matches!(value, JsValue::Object(_)),
        18 => matches!(value, JsValue::Array(_) | JsValue::Object(_)),
        _ => true,
    }
}

fn encode_dynamic(
    out: &mut Vec<u8>,
    descriptor: Option<&JsonValue>,
    value: &JsValue,
) -> Result<()> {
    match value {
        JsValue::Undefined => bail!("undefined binary dynamic value"),
        JsValue::Null => {
            out.push(0);
            Ok(())
        }
        JsValue::Bool(value) => {
            out.push(1);
            out.push(u8::from(*value));
            Ok(())
        }
        JsValue::Number(number) => {
            if number.is_finite() && number.fract() == 0.0 {
                if *number >= 0.0 && *number <= f64::from(i32::MAX) {
                    out.push(3);
                    write_varint(out, *number as usize);
                    return Ok(());
                }
                if *number >= 0.0 && *number < 18_446_744_073_709_551_616.0 {
                    out.push(2);
                    out.extend_from_slice(&(*number as u64).to_le_bytes());
                    return Ok(());
                }
                if *number >= -9_223_372_036_854_775_808.0 && *number < 9_223_372_036_854_775_808.0
                {
                    out.push(6);
                    out.extend_from_slice(&(*number as i64).to_le_bytes());
                    return Ok(());
                }
            }
            ensure!(number.is_finite(), "binary payload number is not finite");
            out.push(4);
            out.extend_from_slice(&number.to_le_bytes());
            Ok(())
        }
        JsValue::String(text) => {
            out.push(5);
            write_string(out, text)
        }
        JsValue::Array(values) => {
            let count = u16::try_from(values.len()).context("binary payload array is too long")?;
            out.push(8);
            out.extend_from_slice(&count.to_le_bytes());
            let element: Option<&JsonValue> = match descriptor {
                Some(descriptor) => descriptor.as_array().and_then(|array| {
                    if array.first().and_then(JsonValue::as_u64) == Some(0) {
                        array.get(1).filter(|value| !value.is_null())
                    } else {
                        Some(descriptor)
                    }
                }),
                None => None,
            };
            for value in values {
                encode_dynamic(out, element, value)?;
            }
            Ok(())
        }
        JsValue::Object(properties) => {
            let normalized = match descriptor {
                Some(JsonValue::Array(array))
                    if array.first().and_then(JsonValue::as_u64) == Some(0) =>
                {
                    array.get(1).filter(|value| !value.is_null())
                }
                other => other,
            };
            let typed = normalized
                .and_then(JsonValue::as_array)
                .filter(|array| array.first().and_then(JsonValue::as_u64) == Some(2));
            if let Some(typed) = typed {
                out.push(10);
                let pairs = typed.get(1).and_then(JsonValue::as_array);
                let Some(pairs) = pairs else {
                    bail!("typed object schema has no fields");
                };
                let mut entries: Vec<(String, Option<&JsonValue>)> =
                    Vec::with_capacity(pairs.len());
                for pair in pairs {
                    let Some(pair) = pair.as_array() else {
                        bail!("typed object field is not a pair");
                    };
                    let name = match pair.first() {
                        Some(JsonValue::String(name)) => name.clone(),
                        Some(JsonValue::Number(number)) => number.to_string(),
                        _ => bail!("typed object field has no name"),
                    };
                    let sub = pair.get(1).filter(|value| !value.is_null());
                    entries.push((name, sub));
                }
                let reserved: Vec<String> = entries.iter().map(|(name, _)| name.clone()).collect();
                let mut used: Vec<String> = Vec::new();
                for (name, sub) in entries {
                    if let Some(value) = properties.get(&name).filter(|value| !value.is_undefined())
                    {
                        out.push(1);
                        encode_dynamic(out, sub, value)?;
                        used.push(name);
                        continue;
                    }
                    let candidate = properties.iter().find(|(key, value)| {
                        !used.contains(key)
                            && !reserved.contains(key)
                            && !value.is_undefined()
                            && matches_schema(sub, value)
                    });
                    if let Some((key, value)) = candidate {
                        out.push(1);
                        encode_dynamic(out, sub, value)?;
                        used.push(key.clone());
                    } else {
                        out.push(0);
                    }
                }
                return Ok(());
            }
            out.push(11);
            let count =
                u16::try_from(properties.len()).context("binary payload map is too large")?;
            out.extend_from_slice(&count.to_le_bytes());
            let sub = normalized
                .and_then(JsonValue::as_array)
                .filter(|array| array.first().and_then(JsonValue::as_u64) == Some(3))
                .and_then(|array| array.get(1))
                .filter(|value| !value.is_null());
            for (key, value) in properties {
                encode_dynamic(out, None, &JsValue::String(key.clone()))?;
                encode_dynamic(out, sub, value)?;
            }
            Ok(())
        }
    }
}

fn encode_value(out: &mut Vec<u8>, node: &JsonValue, value: Option<&JsValue>) -> Result<()> {
    let tag = node_tag(node)?;
    if tag == 14 {
        let inner = node
            .get(2)
            .context("optional schema node has no inner type")?;
        let Some(value) = value.filter(|value| !value.is_undefined()) else {
            out.push(0);
            return Ok(());
        };
        if value.is_null() && node_tag(inner)? != 10 {
            out.push(0);
            return Ok(());
        }
        out.push(1);
        return encode_value(out, inner, Some(value));
    }
    if tag == 19 {
        let inner = node
            .get(2)
            .context("transform schema node has no inner type")?;
        return encode_value(out, inner, value);
    }
    if tag == 10 {
        let Some(value) = value.filter(|value| !value.is_undefined()) else {
            bail!("missing dynamic binary value");
        };
        let descriptor = node.get(1).filter(|value| !value.is_null());
        return encode_dynamic(out, descriptor, value);
    }
    if tag == 15 {
        let Some(JsValue::Array(values)) = value else {
            bail!("binary fixed array field is not an array");
        };
        let count = u16::try_from(values.len()).context("binary array is too long")?;
        out.extend_from_slice(&count.to_le_bytes());
        let element = node
            .get(2)
            .context("array schema node has no element type")?;
        for value in values {
            encode_value(out, element, Some(value))?;
        }
        return Ok(());
    }
    if tag == 16 {
        let entries = node
            .get(1)
            .and_then(JsonValue::as_array)
            .context("object schema node has no entries")?;
        let object = value.and_then(JsValue::as_object);
        for entry in entries {
            let Some(entry) = entry.as_array() else {
                bail!("object schema entry is not a pair");
            };
            let key = entry
                .first()
                .and_then(json_key_string)
                .context("object schema entry has no key")?;
            let field = entry.get(1).context("object schema entry has no type")?;
            encode_value(out, field, object.and_then(|object| object.get(&key)))
                .with_context(|| format!("binary object field {key}"))?;
        }
        return Ok(());
    }
    if tag == 18 {
        let Some(value) = value else {
            bail!("missing union value");
        };
        let (discriminant, fields) = match value {
            JsValue::Array(values) if values.len() == 2 => (
                values[0]
                    .as_u64()
                    .context("union discriminant is not an integer")?,
                values[1]
                    .as_object()
                    .context("union fields are not an object")?,
            ),
            JsValue::Object(object) => (
                object
                    .get("0")
                    .and_then(JsValue::as_u64)
                    .context("union object has no discriminant")?,
                object
                    .get("1")
                    .and_then(JsValue::as_object)
                    .context("union object has no fields")?,
            ),
            _ => bail!("union value has an unexpected shape"),
        };
        out.push(u8::try_from(discriminant).context("union discriminant out of range")?);
        let variants = node
            .get(1)
            .and_then(JsonValue::as_array)
            .context("union schema has no variants")?;
        for variant in variants {
            let Some(variant) = variant.as_array() else {
                bail!("union variant is not a pair");
            };
            let key = variant
                .first()
                .and_then(JsonValue::as_u64)
                .context("union variant has no discriminant")?;
            if key != discriminant {
                continue;
            }
            let schema = variant.get(1).context("union variant has no fields")?;
            if schema.is_number() {
                return Ok(());
            }
            let Some(schema) = schema.as_array() else {
                bail!("union variant fields are not an array");
            };
            for field in schema {
                let Some(field) = field.as_array() else {
                    bail!("union field is not a pair");
                };
                let field_key = field
                    .first()
                    .and_then(json_key_string)
                    .context("union field has no key")?;
                let node = field.get(1).context("union field has no type")?;
                encode_value(out, node, fields.get(&field_key))?;
            }
            return Ok(());
        }
        bail!("union discriminant {discriminant} has no schema variant");
    }
    let Some(value) = value.filter(|value| !value.is_undefined()) else {
        bail!("missing binary value for primitive type {tag}");
    };
    match tag {
        0 => {
            let byte = value
                .as_u64()
                .context("binary u8 field is not an integer")?;
            out.push(u8::try_from(byte).context("binary u8 field out of range")?);
        }
        1 => {
            let number = value
                .as_u64()
                .with_context(|| format!("binary u16 field is not an integer: {value:?}"))?;
            out.extend_from_slice(&u16::try_from(number)?.to_le_bytes());
        }
        2 => {
            let number = value
                .as_u64()
                .context("binary u32 field is not an integer")?;
            out.extend_from_slice(&u32::try_from(number)?.to_le_bytes());
        }
        3 => {
            let number = value
                .as_u64()
                .context("binary u64 field is not an integer")?;
            out.extend_from_slice(&number.to_le_bytes());
        }
        4 => {
            let number = number_from(value)?;
            let number = i32::try_from(number as i64).context("binary i32 field out of range")?;
            out.extend_from_slice(&number.to_le_bytes());
        }
        5 => out.extend_from_slice(&number_from(value)?.to_le_bytes()),
        6 => {
            let flag = match value {
                JsValue::Bool(value) => *value,
                JsValue::Number(number) => *number != 0.0,
                _ => bail!("binary bool field is not boolean"),
            };
            out.push(u8::from(flag));
        }
        7 => {
            let text = value
                .as_str()
                .context("binary string field is not a string")?;
            write_string(out, text)?;
        }
        8 | 12 => {
            let text = value
                .as_str()
                .context("binary string field is not a string")?;
            write_varint(out, text.len());
            out.extend_from_slice(text.as_bytes());
        }
        11 => {
            let number = value
                .as_i64()
                .context("binary i64 field is not an integer")?;
            out.extend_from_slice(&number.to_le_bytes());
        }
        _ => bail!("binary schema type {tag} is not supported"),
    }
    Ok(())
}

/// Serializes a JSON-shaped value using one of the binary schemas.
pub(crate) fn serialize_schema(
    schema: &JsonValue,
    value: &JsValue,
    order: Option<&[usize]>,
    tag: Option<u8>,
) -> Result<Vec<u8>> {
    let values = schema
        .as_array()
        .context("binary schema root is not an array")?;
    ensure!(
        values.first().and_then(JsonValue::as_u64) == Some(16),
        "binary schema root is not an object schema"
    );
    let entries = values
        .get(1)
        .and_then(JsonValue::as_array)
        .context("binary schema root has no entries")?;
    let root_tag = match tag {
        Some(tag) => tag,
        None => u8::try_from(
            values
                .get(2)
                .and_then(JsonValue::as_u64)
                .context("binary schema has no root tag")?,
        )?,
    };
    let object = value
        .as_object()
        .context("binary root value is not an object")?;
    let mut out = vec![root_tag];
    if let Some(order) = order {
        let mut lookup: HashMap<u64, &JsonValue> = HashMap::new();
        for entry in entries {
            let entry = entry.as_array().context("schema entry is not a pair")?;
            let key = entry
                .first()
                .and_then(JsonValue::as_u64)
                .context("ordered schema entry has no numeric key")?;
            let node = entry.get(1).context("schema entry has no node")?;
            lookup.insert(key, node);
        }
        for key in order {
            let node = lookup
                .get(&(*key as u64))
                .with_context(|| format!("schema order names missing key {key}"))?;
            encode_value(&mut out, node, object.get(&key.to_string()))
                .with_context(|| format!("binary root slot {key}"))?;
        }
        return Ok(out);
    }
    for entry in entries {
        let entry = entry.as_array().context("schema entry is not a pair")?;
        let key = entry
            .first()
            .and_then(json_key_string)
            .context("schema entry has no key")?;
        let node = entry.get(1).context("schema entry has no node")?;
        encode_value(&mut out, node, object.get(&key))
            .with_context(|| format!("binary root slot {key}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod typed_tests {
    use super::*;
    use crate::js::{JsObject, json};

    #[test]
    fn typed_objects_leave_missing_slots_empty() {
        let descriptor = serde_json::json!([2, [["first", null], ["last", null]]]);
        let mut value = JsObject::new();
        value.insert("last".to_owned(), json!("kept"));
        let mut out = Vec::new();
        encode_dynamic(&mut out, Some(&descriptor), &JsValue::Object(value))
            .expect("serialize object");
        assert_eq!(out, [10, 0, 1, 5, 4, 0, b'k', b'e', b'p', b't']);
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::*;

    #[test]
    fn finds_the_byte_array_written_as_the_header() {
        let mut containers = Containers::new();
        let id = containers.create();
        let bytes = [0xc8, 0x7f, 0xb8, 0x4e, 0xe9, 0x7f, 0x32, 0xde];
        for (index, byte) in bytes.into_iter().enumerate() {
            containers.set(
                id,
                index.to_string(),
                SimpleValue::Scalar(JsValue::Number(f64::from(byte))),
            );
        }
        containers.header_containers.push(id);
        assert_eq!(find_prefix(&containers), Some(bytes));
    }

    #[test]
    fn ignores_byte_arrays_not_written_as_the_header() {
        let mut containers = Containers::new();
        let id = containers.create();
        for index in 0..8 {
            containers.set(
                id,
                index.to_string(),
                SimpleValue::Scalar(JsValue::Number(f64::from(index))),
            );
        }
        assert_eq!(find_prefix(&containers), None);
    }
}
