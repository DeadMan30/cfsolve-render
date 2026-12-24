//! The common record envelope around each native collection operation.

use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use super::payload::{Document, Layout, State};
use super::reference::ERROR_MESSAGE_LENGTH_RESULT;
use super::registry::{Kind, Operation};
use super::vocabulary::Vocabulary;
use crate::engine::Engine;
use crate::js::{self, JsObject, JsValue, Options, Payload, json};

/// Initial status set by the record wrapper before collection.
pub(crate) const INITIAL_STATUS: u8 = 0;
/// The status of a record whose probe completed.
pub(crate) const COMPLETED_STATUS: u8 = 3;

/// Probe-envelope field names for counter, token, input, and completion data.
#[derive(Debug, Deserialize, Serialize)]
pub struct Envelope {
    pub counter: String,
    pub token: String,
    pub input: String,
    #[serde(flatten)]
    pub completion: Completion,
}

/// Completion field names shared by probe and checkbox records: status, message, timestamps,
/// and duration.
#[derive(Debug, Deserialize, Serialize)]
pub struct Completion {
    pub status: String,
    pub message: String,
    pub started: String,
    pub finished: String,
    pub duration: String,
}

impl Envelope {
    #[must_use]
    pub fn names(&self) -> [&str; 8] {
        let completion = &self.completion;
        [
            &self.counter,
            &self.token,
            &self.input,
            &completion.status,
            &completion.message,
            &completion.started,
            &completion.finished,
            &completion.duration,
        ]
    }
}

impl Completion {
    /// Completes a record initialized with `created`, token, and input. Writes success status,
    /// an empty message, early result fields, timestamps, duration, and late callback fields in
    /// that order. Preserves negative durations when the wall clock moves backward. Rejects
    /// writes to envelope fields or `reserved` names.
    pub fn complete(
        &self,
        created: [(String, JsValue); 2],
        fields: ArrangedFields,
        reserved: &[&str],
        started: i64,
        finished: i64,
    ) -> Result<JsObject> {
        let mut record = JsObject::from_iter(created);
        record.insert(self.status.clone(), json!(COMPLETED_STATUS));
        record.insert(self.message.clone(), json!(""));
        let marked = [&self.started, &self.finished, &self.duration];
        let write = |record: &mut JsObject, (field, value): (String, JsValue)| {
            ensure!(
                !record.contains_key(&field)
                    && !marked.contains(&&field)
                    && !reserved.contains(&field.as_str()),
                "collector overwrote record field {field}"
            );
            record.insert(field, value);
            Ok(())
        };
        for field in fields.early {
            write(&mut record, field)?;
        }
        record.insert(self.started.clone(), json!(started));
        record.insert(self.finished.clone(), json!(finished));
        record.insert(self.duration.clone(), json!(finished - started));
        for field in fields.late {
            write(&mut record, field)?;
        }
        Ok(record)
    }
}

/// Result fields grouped by when they reach the record: before or after its timestamps. Late
/// fields come from callbacks that finish after the probe.
#[derive(Debug, Default)]
pub struct ArrangedFields {
    pub early: JsObject,
    pub late: JsObject,
}

impl ArrangedFields {
    /// Splits `fields` into early and late writes according to `late`, preserving order within
    /// each group.
    #[must_use]
    pub fn split(fields: JsObject, late: &[String]) -> Self {
        let (late, early) = fields
            .into_iter()
            .partition(|(name, _)| late.contains(name));
        Self { early, late }
    }
}

/// A probe numbered from one in execution order, with its recognized operation if available.
#[derive(Debug, Deserialize)]
pub struct Probe {
    /// The probe's number, counting from one, which keys its record in the payload.
    pub index: usize,
    pub token: String,
    pub input: JsValue,
    pub operation: Option<Operation>,
    /// The strings the probe's collection function uses, in order.
    pub features: Vec<String>,
    /// Recovered write order used to arrange computed fields. Replayed answers retain the
    /// browser's recorded order.
    #[serde(default)]
    pub writes: WriteOrder,
    /// Session literals recovered from result writes that cannot be replayed unchanged.
    #[serde(default)]
    pub replay_literals: JsObject,
    /// Response-slot literal values recovered from branches that the probe's features do not
    /// contain.
    #[serde(default)]
    pub slot_literals: JsObject,
}

impl Probe {
    /// Where the probe sits among the program's probes, counting from zero.
    #[must_use]
    pub fn position(&self) -> usize {
        self.index - 1
    }
}

/// The order in which a probe's collection function writes its record's fields.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct WriteOrder {
    /// Stored names in execution order: the synchronous body first, then its callbacks.
    pub fields: Vec<String>,
    /// Fields that only callbacks write after the probe has finished. They follow the clock
    /// marks.
    pub late: Vec<String>,
}

impl WriteOrder {
    /// Orders `fields` by recovered write order and separates late writes. If any field has no
    /// known position, keeps the collector's order.
    #[must_use]
    pub fn arrange(&self, mut fields: JsObject) -> ArrangedFields {
        let position = |name: &str| self.fields.iter().position(|field| field == name);
        if fields.keys().all(|name| position(name).is_some()) {
            fields.sort_by_key(|name, _| position(name));
        }
        ArrangedFields::split(fields, &self.late)
    }
}

/// Recovered envelope names, ordered probes, and payload layout.
///
/// Probes are numbered consecutively from one: position `p` has index `p + 1`.
#[derive(Debug, Deserialize)]
pub struct ProbePlan {
    pub record_fields: Envelope,
    pub(crate) probes: Vec<Probe>,
    pub payload: Layout,
    /// Trace frame left by the probe before the environment audit. Replaces the iframe callback
    /// frame in the audit group key. Absent if no such frame is recovered.
    pub controller_trace: Option<String>,
    /// Maps session probe names to reference names. Deserialized plans infer the mapping from
    /// their features on first use.
    #[serde(skip)]
    pub(crate) vocabulary: OnceLock<Vocabulary>,
    /// The response program's binary serializer configuration, when it uses one.
    #[serde(skip)]
    pub(crate) serializer: Option<crate::challenge::binary::SecondSerialization>,
}

impl ProbePlan {
    /// The probes, in the order the program runs them.
    #[must_use]
    pub fn probes(&self) -> &[Probe] {
        &self.probes
    }

    /// Returns the first probe with an operation of `kind`, together with that operation.
    #[must_use]
    pub fn operation(&self, kind: Kind) -> Option<(&Probe, &Operation)> {
        self.probes.iter().find_map(|probe| {
            let operation = probe.operation.as_ref()?;
            (operation.kind() == kind).then_some((probe, operation))
        })
    }

    #[must_use]
    pub fn vocabulary(&self) -> &Vocabulary {
        self.vocabulary.get_or_init(|| {
            let features: Vec<&[String]> = self
                .probes
                .iter()
                .map(|probe| probe.features.as_slice())
                .collect();
            Vocabulary::infer(&features)
        })
    }

    /// The selectors the iframe queries, in order, starting with the program's frame-element
    /// lookup. `options` decide whether the isolation probe queries its CSP nonce.
    #[must_use]
    pub fn selector_log(&self, options: &Options) -> Vec<String> {
        let mut selectors = vec!["window.frameElement".to_owned()];
        for probe in &self.probes {
            let Some(operation) = &probe.operation else {
                continue;
            };
            selectors.extend(operation.selectors());
            // The isolation probe's srcdoc check takes its CSP nonce from an option, falling back
            // to a document query. The option's name follows the last `_cf_chl_opt` before it.
            let features = &probe.features;
            if let Some(query) = features.iter().position(|text| text == "script[nonce]") {
                let supplied = features[..query]
                    .iter()
                    .rposition(|text| text == "_cf_chl_opt")
                    .and_then(|index| features.get(index + 1))
                    .and_then(|name| options.get(name))
                    .is_some_and(js::truthy);
                if !supplied {
                    selectors.push("script[nonce]".into());
                }
            }
        }
        selectors
    }

    /// Collects result fields, arranged around the clock marks, independently for each probe in
    /// order. Any error aborts assembly.
    pub fn collect_records_with(
        &self,
        mut collect: impl FnMut(&Probe) -> Result<ArrangedFields>,
        mut now: impl FnMut() -> i64,
    ) -> Result<JsObject> {
        let mut records = JsObject::new();
        for probe in &self.probes {
            let started = now();
            let fields = collect(probe)?;
            let finished = now();
            let created = [
                (self.record_fields.token.clone(), json!(probe.token)),
                (self.record_fields.input.clone(), probe.input.clone()),
            ];
            let completion = &self.record_fields.completion;
            let record = completion
                .complete(created, fields, &[], started, finished)
                .with_context(|| {
                    format!(
                        "collecting probe {} ({})",
                        probe.index,
                        probe
                            .operation
                            .as_ref()
                            .map_or("unknown", |operation| operation.kind().as_str())
                    )
                })?;
            records.insert(probe.index.to_string(), JsValue::Object(record));
        }
        Ok(records)
    }

    /// Builds the binary body the response program serializes, or `None` for JSON builds.
    pub(crate) fn serialize_second(
        &self,
        initial: &crate::challenge::binary::InitialSerialization,
        payload: &Payload,
        first_payload: &Payload,
        records: &JsObject,
        selector_log: Vec<String>,
        locale: &str,
        shadow_root: &str,
        elapsed_ms: i64,
        trace_id: &str,
        session_id: &str,
        engine: Engine,
    ) -> Result<Option<Vec<u8>>> {
        use crate::challenge::binary::serialize_schema;
        let Some(serializer) = &self.serializer else {
            return Ok(None);
        };

        ensure!(
            serializer.probes.len() == self.probes.len(),
            "binary serializers name {} probes for {} probes",
            serializer.probes.len(),
            self.probes.len()
        );
        let envelope = self.record_fields.names();
        let mut out = serializer.prefix.to_vec();
        for (probe, schema) in self.probes.iter().zip(&serializer.probes) {
            let record = records
                .get(&probe.index.to_string())
                .and_then(JsValue::as_object)
                .with_context(|| format!("missing probe {} record", probe.index))?;
            let fields: Vec<(&str, &JsValue)> = record
                .iter()
                .filter(|(name, value)| !envelope.contains(&name.as_str()) && !value.is_undefined())
                .map(|(name, value)| (name.as_str(), value))
                .collect();
            let value = probe_value(
                schema,
                &fields,
                probe.operation.as_ref(),
                self.vocabulary(),
                probe.position(),
                &probe.slot_literals,
                engine,
            )?;
            let value = rename_nested(value, self.vocabulary(), probe.position());
            let value = align_to_schema(&schema.schema, value);
            out.extend(
                serialize_schema(&schema.schema, &value, None, Some(schema.tag))
                    .with_context(|| format!("serializing probe {} binary record", probe.index))?,
            );
        }
        let main_value = main_value(
            &initial.main,
            &initial.fields,
            &initial.alternates,
            payload,
            first_payload,
            shadow_root,
            elapsed_ms,
            trace_id,
            session_id,
        )?;
        out.extend(
            serialize_schema(
                &initial.main,
                &main_value,
                Some(&serializer.main.order),
                Some(serializer.main.tag),
            )
            .context("serializing main binary payload")?,
        );
        let metadata_value = self.metadata_value(records, selector_log, locale)?;
        out.extend(
            serialize_schema(
                &initial.metadata,
                &metadata_value,
                Some(&serializer.metadata.order),
                Some(serializer.metadata.tag),
            )
            .context("serializing metadata binary payload")?,
        );
        Ok(Some(out))
    }

    fn metadata_value(
        &self,
        records: &JsObject,
        selector_log: Vec<String>,
        locale: &str,
    ) -> Result<JsValue> {
        let mut counters = JsObject::new();
        for index in 0..8 {
            counters.insert(index.to_string(), json!(0));
        }
        let mut metadata = JsObject::new();
        metadata.insert("0".into(), JsValue::Object(counters));
        metadata.insert(
            "1".into(),
            JsValue::Array(selector_log.into_iter().map(JsValue::String).collect()),
        );
        metadata.insert("2".into(), json!(false));
        metadata.insert("3".into(), json!(0));
        metadata.insert(
            "4".into(),
            JsValue::Array(vec![
                json!(0),
                JsValue::Object(JsObject::from_iter([("1".into(), json!(0))])),
            ]),
        );
        metadata.insert("5".into(), json!(locale));
        let mut list = Vec::new();
        let names = &self.record_fields;
        for probe in &self.probes {
            let record = records
                .get(&probe.index.to_string())
                .and_then(JsValue::as_object)
                .with_context(|| format!("missing probe {} record", probe.index))?;
            let mut fields = JsObject::new();
            fields.insert(
                "0".into(),
                record
                    .get(&names.token)
                    .cloned()
                    .context("probe record lacks token")?,
            );
            fields.insert(
                "1".into(),
                record
                    .get(&names.input)
                    .cloned()
                    .context("probe record lacks input")?,
            );
            fields.insert(
                "2".into(),
                record
                    .get(&names.completion.started)
                    .cloned()
                    .context("probe record lacks started")?,
            );
            fields.insert(
                "3".into(),
                record
                    .get(&names.completion.finished)
                    .cloned()
                    .context("probe record lacks finished")?,
            );
            fields.insert(
                "4".into(),
                record
                    .get(&names.completion.duration)
                    .cloned()
                    .context("probe record lacks duration")?,
            );
            fields.insert(
                "5".into(),
                record
                    .get(&names.completion.status)
                    .cloned()
                    .context("probe record lacks status")?,
            );
            fields.insert(
                "6".into(),
                record
                    .get(&names.completion.message)
                    .cloned()
                    .context("probe record lacks message")?,
            );
            fields.insert("7".into(), json!(false));
            fields.insert("8".into(), json!(false));
            list.push(JsValue::Object(fields));
        }
        metadata.insert("6".into(), JsValue::Array(list));
        Ok(JsValue::Object(metadata))
    }

    /// Builds the second POST payload from indexed probe `records`, before the sender appends
    /// its send-time fields (see [`crate::challenge::payload::append_send_time`]). `state` holds
    /// the first payload as input; `pending_ms` is the wait for outstanding work.
    pub(crate) fn assemble(
        &self,
        state: &State<'_>,
        records: JsObject,
        document: &Document,
        pending_ms: i64,
    ) -> Result<Payload> {
        // The error-message probe publishes its length beside its record.
        let mut lengths = JsObject::new();
        for probe in &self.probes {
            if let Some(Operation::ErrorMessageLength {}) = &probe.operation {
                let field = self
                    .vocabulary()
                    .to_session(probe.position(), ERROR_MESSAGE_LENGTH_RESULT);
                let length = records
                    .get(&probe.index.to_string())
                    .and_then(|record| record.get(field))
                    .cloned()
                    .with_context(|| format!("probe {} recorded no length", probe.index))?;
                lengths.insert(field.to_owned(), length);
            }
        }
        let counter = &self.record_fields.counter;
        self.payload
            .assemble(state, document, records, counter, lengths, Some(pending_ms))
    }
}

fn schema_slots(schema: &serde_json::Value) -> Result<Vec<(u64, &serde_json::Value)>> {
    let entries = schema
        .as_array()
        .and_then(|values| values.get(1))
        .and_then(serde_json::Value::as_array)
        .context("binary schema has no entries")?;
    let mut slots = Vec::new();
    for entry in entries {
        let entry = entry
            .as_array()
            .context("binary schema entry is not a pair")?;
        let key = entry
            .first()
            .and_then(serde_json::Value::as_u64)
            .context("probe schema slot key is not numeric")?;
        let node = entry.get(1).context("probe schema slot has no node")?;
        slots.push((key, node));
    }
    slots.sort_unstable_by_key(|(key, _)| *key);
    Ok(slots)
}

fn node_compat(node: &serde_json::Value, value: &JsValue) -> Option<u32> {
    let tag = node.get(0).and_then(serde_json::Value::as_u64)?;
    match tag {
        14 | 19 => node_compat(node.get(2)?, value),
        10 => {
            let descriptor = node.get(1);
            let typed = descriptor
                .and_then(serde_json::Value::as_array)
                .and_then(|array| array.first())
                .and_then(serde_json::Value::as_u64);
            match (value, typed) {
                (JsValue::Null, _) => Some(1),
                (JsValue::Object(_), Some(2 | 3)) => Some(6),
                (JsValue::Object(_), None) => Some(3),
                (JsValue::Object(_), _) => Some(2),
                (JsValue::Array(_), _) => Some(2),
                (_, None) => Some(2),
                _ => Some(1),
            }
        }
        15 => matches!(value, JsValue::Array(_)).then_some(5),
        16 => matches!(value, JsValue::Object(_)).then_some(5),
        0..=5 | 11 => matches!(value, JsValue::Number(_)).then_some(4),
        6 => matches!(value, JsValue::Bool(_)).then_some(4),
        7 | 8 | 12 => matches!(value, JsValue::String(_)).then_some(4),
        18 => matches!(value, JsValue::Array(_) | JsValue::Object(_)).then_some(2),
        _ => Some(1),
    }
}

fn best_assignment(
    fields: &[(&str, &JsValue)],
    slots: &[(u64, &serde_json::Value)],
) -> Vec<Option<usize>> {
    fn recurse(
        index: usize,
        min_slot: usize,
        fields: &[(&str, &JsValue)],
        slots: &[(u64, &serde_json::Value)],
        memo: &mut std::collections::HashMap<(usize, usize), Option<(u32, Vec<Option<usize>>)>>,
    ) -> Option<(u32, Vec<Option<usize>>)> {
        if index == fields.len() {
            return Some((0, Vec::new()));
        }
        if let Some(cached) = memo.get(&(index, min_slot)) {
            return cached.clone();
        }
        let mut best: Option<(u32, Vec<Option<usize>>)> =
            recurse(index + 1, min_slot, fields, slots, memo).map(|(score, mut rest)| {
                rest.insert(0, None);
                (score, rest)
            });
        for slot in min_slot..slots.len() {
            let Some(compat) = node_compat(slots[slot].1, fields[index].1) else {
                continue;
            };
            if let Some((rest_score, mut rest)) = recurse(index + 1, slot + 1, fields, slots, memo)
            {
                let early_bonus = (fields.len() - index) as u32 * 1_000;
                let score = compat + 100_000 + early_bonus + rest_score;
                if best.as_ref().is_none_or(|(current, _)| score > *current) {
                    rest.insert(0, Some(slot));
                    best = Some((score, rest));
                }
            }
        }
        memo.insert((index, min_slot), best.clone());
        best
    }
    let mut memo = std::collections::HashMap::new();
    recurse(0, 0, fields, slots, &mut memo)
        .map(|(_, mapping)| mapping)
        .unwrap_or_else(|| vec![None; fields.len()])
}

/// Maps a replayed reference probe's fields, in write order, to the response program's slots.
fn replay_slots(reference: usize) -> Option<&'static [usize]> {
    Some(match reference {
        2 => &[1, 2],
        3 => &[0],
        9 => &[1, 2, 4],
        11 => &[0, 1, 2, 3, 4],
        12 => &[0],
        13 => &[3, 2],
        14 => &[0, 7, 8, 6, 1, 2, 3, 4, 5, 14, 15],
        15 => &[1, 2, 4, 3],
        16 => &[0, 1, 2, 3, 4],
        17 => &[0],
        19 => &[0],
        20 => &[4, 0, 1, 2, 3],
        22 => &[0, 1, 2, 4, 3, 5],
        23 => &[1, 0],
        26 => &[0, 2, 3, 4],
        27 => &[14, 15, 2, 3, 11, 12, 0, 4, 5, 6, 7, 8, 9, 10],
        29 => &[0],
        31 => &[2, 0],
        34 => &[0, 1, 2, 3],
        35 => &[4, 5, 6, 7, 8, 9, 10, 0, 1, 11, 3, 13, 14, 15, 16],
        36 => &[0, 9, 7, 8, 2, 4, 5, 10, 1, 3, 6],
        37 => &[
            0, 1, 7, 8, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        ],
        38 => &[1, 2, 3, 4],
        _ => return None,
    })
}

fn probe_value(
    schema: &crate::challenge::binary::SecondSchema,
    fields: &[(&str, &JsValue)],
    operation: Option<&crate::stage2::registry::Operation>,
    vocabulary: &Vocabulary,
    position: usize,
    slot_literals: &JsObject,
    engine: Engine,
) -> Result<JsValue> {
    let slots = schema_slots(&schema.schema)?;
    if let Some(crate::stage2::registry::Operation::ParentInfo { fields: parent }) = operation {
        if !parent.slots.is_empty() {
            let mut object = JsObject::new();
            for (name, value) in fields {
                if let Some(slot) = parent.slots.get(*name) {
                    object.insert(slot.to_string(), (*value).clone());
                }
            }
            return Ok(JsValue::Object(object));
        }
    }
    let keys: std::collections::HashSet<u64> = slots.iter().map(|(key, _)| *key).collect();
    let numeric_fields = !fields.is_empty()
        && fields
            .iter()
            .all(|(name, _)| name.parse::<u64>().is_ok_and(|key| keys.contains(&key)));
    if numeric_fields {
        let mut object = JsObject::new();
        for (name, value) in fields {
            object.insert((*name).to_owned(), (*value).clone());
        }
        return Ok(JsValue::Object(object));
    }
    if matches!(
        operation,
        Some(crate::stage2::registry::Operation::Media { .. })
    ) {
        use crate::stage2::reference::{
            MEDIA_CANDIDATES, MEDIA_CODECS, MEDIA_DATA_CHANNEL, MEDIA_ELAPSED,
            MEDIA_FIRST_CANDIDATE, MEDIA_ICE_STATE, MEDIA_PRIOR_COUNT, MEDIA_REUSED, MEDIA_SDP,
            MEDIA_STATE, MEDIA_SUPPORT,
        };
        let mapping = [
            (MEDIA_STATE, 0),
            (MEDIA_CODECS, 2),
            (MEDIA_DATA_CHANNEL, 7),
            (MEDIA_CANDIDATES, 8),
            (MEDIA_SDP, 9),
            (MEDIA_SUPPORT, 10),
            (MEDIA_REUSED, 11),
            (MEDIA_PRIOR_COUNT, 12),
            (MEDIA_FIRST_CANDIDATE, 13),
            (MEDIA_ELAPSED, 14),
            (MEDIA_ICE_STATE, 15),
        ];
        let mut object = JsObject::new();
        for (name, value) in fields {
            if let Some((_, slot)) = mapping.iter().find(|(field, _)| {
                *field == *name || vocabulary.to_session(position, field) == *name
            }) {
                object.insert(slot.to_string(), (*value).clone());
            }
        }
        if engine == Engine::Chromium
            && keys.contains(&7)
            && keys.contains(&11)
            && keys.contains(&16)
        {
            object.entry("16".into()).or_insert_with(|| json!(true));
        }
        return Ok(JsValue::Object(object));
    }
    if matches!(
        operation,
        Some(crate::stage2::registry::Operation::Image { .. })
    ) {
        let mut object = JsObject::new();
        for (name, value) in fields {
            let reference_name = [
                crate::stage2::reference::IMAGE_WIDTH,
                crate::stage2::reference::IMAGE_HEIGHT,
                crate::stage2::reference::IMAGE_TIMESTAMP,
                crate::stage2::probes::image::SERVER_TIMING_FIELD,
            ]
            .into_iter()
            .find(|field| *field == *name || vocabulary.to_session(position, field) == *name);
            let slot = match reference_name {
                Some(crate::stage2::reference::IMAGE_WIDTH) if keys.contains(&0) => Some(0),
                Some(crate::stage2::reference::IMAGE_HEIGHT) if keys.contains(&1) => Some(1),
                Some(crate::stage2::reference::IMAGE_TIMESTAMP) if keys.contains(&2) => Some(2),
                Some(crate::stage2::probes::image::SERVER_TIMING_FIELD) if keys.contains(&3) => {
                    Some(3)
                }
                _ => None,
            };
            if let Some(slot) = slot {
                object.insert(slot.to_string(), (*value).clone());
            }
        }
        if keys.contains(&3) {
            object
                .entry("3".to_owned())
                .or_insert_with(|| JsValue::Array(Vec::new()));
        }
        return Ok(JsValue::Object(object));
    }
    if matches!(
        operation,
        Some(crate::stage2::registry::Operation::PrivateToken { .. })
    ) {
        let order: &[u64] = match fields.len() {
            0 => &[],
            1 => &[2],
            2 => &[2, 3],
            3 => &[2, 3, 4],
            4 => &[2, 3, 4, 1],
            _ => &[2, 3, 4, 5, 1],
        };
        let mut object = JsObject::new();
        for ((_, value), key) in fields.iter().zip(order) {
            if keys.contains(key) {
                object.insert(key.to_string(), (*value).clone());
            }
        }
        return Ok(JsValue::Object(object));
    }
    if matches!(
        operation,
        Some(crate::stage2::registry::Operation::WorkerFetch { .. })
    ) {
        let order: &[u64] = if fields.len() == 1 { &[0] } else { &[1, 0] };
        let mut object = JsObject::new();
        for ((_, value), key) in fields.iter().zip(order) {
            if keys.contains(key) {
                object.insert(key.to_string(), (*value).clone());
            }
        }
        return Ok(JsValue::Object(object));
    }
    if let Some(crate::stage2::registry::Operation::Replay { reference }) = operation
        && let Some(order) = replay_slots(*reference)
    {
        let mut object = JsObject::new();
        for (index, ((_, value), key)) in fields.iter().zip(order).enumerate() {
            let value = if *reference == 35 && index == 11 {
                match value {
                    JsValue::String(text) => {
                        serde_json::from_str::<JsValue>(text).unwrap_or_else(|_| (*value).clone())
                    }
                    other => (*other).clone(),
                }
            } else {
                (*value).clone()
            };
            object.insert(key.to_string(), value);
        }
        for (slot, value) in slot_literals {
            if slot.parse::<u64>().is_ok_and(|key| keys.contains(&key)) {
                if *reference == 35 && slot == "2" && engine == Engine::WebKit {
                    object.insert(slot.clone(), JsValue::Array(Vec::new()));
                } else {
                    object.insert(slot.clone(), value.clone());
                }
            }
        }
        return Ok(JsValue::Object(object));
    }
    let mapping = best_assignment(fields, &slots);
    let mut object = JsObject::new();
    for (field, slot) in fields.iter().zip(mapping) {
        if let Some(slot) = slot {
            object.insert(slots[slot].0.to_string(), field.1.clone());
        }
    }
    Ok(JsValue::Object(object))
}

fn rename_nested(value: JsValue, vocabulary: &Vocabulary, index: usize) -> JsValue {
    match value {
        JsValue::Object(object) => {
            let mut renamed = JsObject::new();
            for (key, value) in object {
                let target = vocabulary.to_session(index, &key).to_owned();
                renamed.insert(target, rename_nested(value, vocabulary, index));
            }
            JsValue::Object(renamed)
        }
        JsValue::Array(values) => JsValue::Array(
            values
                .into_iter()
                .map(|value| rename_nested(value, vocabulary, index))
                .collect(),
        ),
        other => other,
    }
}

fn align_to_schema(schema: &serde_json::Value, value: JsValue) -> JsValue {
    let Some(entries) = schema.get(1).and_then(serde_json::Value::as_array) else {
        return value;
    };
    let Some(object) = value.as_object() else {
        return value;
    };
    let mut nodes = std::collections::HashMap::new();
    for entry in entries {
        if let (Some(key), Some(node)) = (
            entry.get(0).and_then(serde_json::Value::as_u64),
            entry.get(1),
        ) {
            nodes.insert(key.to_string(), node);
        }
    }
    let mut out = JsObject::new();
    for (key, value) in object {
        let aligned = nodes
            .get(key)
            .map_or(value.clone(), |node| align_node(node, value.clone()));
        out.insert(key.clone(), aligned);
    }
    JsValue::Object(out)
}

fn unwrap_node(mut node: &serde_json::Value) -> &serde_json::Value {
    loop {
        let tag = node.get(0).and_then(serde_json::Value::as_u64);
        if !matches!(tag, Some(14 | 19)) {
            return node;
        }
        let Some(inner) = node.get(2) else {
            return node;
        };
        node = inner;
    }
}

fn node_accepts(node: &serde_json::Value, value: &JsValue) -> bool {
    let node = unwrap_node(node);
    let tag = node.get(0).and_then(serde_json::Value::as_u64);
    match tag {
        Some(0..=5 | 11) => matches!(value, JsValue::Number(_)),
        Some(6) => matches!(value, JsValue::Bool(_)),
        Some(7 | 8 | 12) => matches!(value, JsValue::String(_)),
        Some(15) | Some(10)
            if node
                .get(1)
                .and_then(|d| d.get(0))
                .and_then(serde_json::Value::as_u64)
                == Some(0) =>
        {
            matches!(value, JsValue::Array(_))
        }
        Some(10)
            if node
                .get(1)
                .and_then(|d| d.get(0))
                .and_then(serde_json::Value::as_u64)
                == Some(2) =>
        {
            matches!(value, JsValue::Object(_))
        }
        Some(10) => true,
        Some(16 | 18) => matches!(value, JsValue::Object(_) | JsValue::Array(_)),
        _ => true,
    }
}

fn align_node(node: &serde_json::Value, value: JsValue) -> JsValue {
    let node = unwrap_node(node);
    let tag = node.get(0).and_then(serde_json::Value::as_u64);
    match tag {
        Some(0) => align_dynamic(Some(node), value),
        Some(2) => align_dynamic(Some(node), value),
        Some(10) => align_dynamic(node.get(1), value),
        Some(15) => {
            let Some(inner) = node.get(2) else {
                return value;
            };
            match value {
                JsValue::Array(values) => JsValue::Array(
                    values
                        .into_iter()
                        .map(|item| align_node(inner, item))
                        .collect(),
                ),
                other => other,
            }
        }
        Some(16) => {
            let Some(fields) = node.get(1).and_then(serde_json::Value::as_array) else {
                return value;
            };
            match value {
                JsValue::Object(object) => {
                    let mut out = JsObject::new();
                    for (key, item) in object {
                        let aligned = fields
                            .iter()
                            .find(|entry| {
                                entry
                                    .get(0)
                                    .and_then(|k| {
                                        k.as_u64()
                                            .map(|n| n.to_string())
                                            .or_else(|| k.as_str().map(str::to_owned))
                                    })
                                    .is_some_and(|name| name == key)
                            })
                            .and_then(|entry| entry.get(1))
                            .map_or(item.clone(), |inner| align_node(inner, item));
                        out.insert(key, aligned);
                    }
                    JsValue::Object(out)
                }
                other => other,
            }
        }
        _ => value,
    }
}

fn align_dynamic(descriptor: Option<&serde_json::Value>, value: JsValue) -> JsValue {
    let Some(descriptor) = descriptor.and_then(serde_json::Value::as_array) else {
        return value;
    };
    match descriptor.first().and_then(serde_json::Value::as_u64) {
        Some(0) => {
            let Some(inner) = descriptor.get(1) else {
                return value;
            };
            match value {
                JsValue::Array(values) => JsValue::Array(
                    values
                        .into_iter()
                        .map(|item| align_node(inner, item))
                        .collect(),
                ),
                other => other,
            }
        }
        Some(2) => {
            let Some(fields) = descriptor.get(1).and_then(serde_json::Value::as_array) else {
                return value;
            };
            let JsValue::Object(object) = value else {
                return value;
            };
            let field_name = |field: &serde_json::Value| match field.get(0) {
                Some(serde_json::Value::String(name)) => Some(name.clone()),
                Some(serde_json::Value::Number(number)) => Some(number.to_string()),
                _ => None,
            };
            let mut out = JsObject::new();
            if fields.len() == object.len() {
                for (field, (_, item)) in fields.iter().zip(object) {
                    let Some(name) = field_name(field) else {
                        continue;
                    };
                    let aligned = field
                        .get(1)
                        .map_or(item.clone(), |node| align_node(node, item));
                    out.insert(name, aligned);
                }
                return JsValue::Object(out);
            }
            let named: std::collections::HashSet<String> =
                fields.iter().filter_map(field_name).collect();
            if object.keys().all(|key| named.contains(key)) {
                let mut existing = object;
                for field in fields {
                    let Some(name) = field_name(field) else {
                        continue;
                    };
                    if let Some((_, item)) = existing.shift_remove_entry(&name) {
                        let aligned = field
                            .get(1)
                            .map_or(item.clone(), |node| align_node(node, item));
                        out.insert(name, aligned);
                    }
                }
                return JsValue::Object(out);
            }
            let items: Vec<(String, JsValue)> = object.into_iter().collect();
            let mut cursor = 0;
            for field in fields {
                if cursor >= items.len() {
                    break;
                }
                let Some(name) = field_name(field) else {
                    continue;
                };
                let Some(inner) = field.get(1) else {
                    let (_, item) = &items[cursor];
                    out.insert(name, item.clone());
                    cursor += 1;
                    continue;
                };
                if node_accepts(inner, &items[cursor].1) {
                    let (_, item) = items[cursor].clone();
                    out.insert(name, align_node(inner, item));
                    cursor += 1;
                }
            }
            JsValue::Object(out)
        }
        _ => value,
    }
}

fn decode_packed_json(value: &JsValue) -> Option<JsValue> {
    let text = value.as_str()?;
    let bytes = text.as_bytes();
    if bytes.len() < 3 || bytes[0] != 0 {
        return None;
    }
    let length = usize::from(bytes[1]);
    if length == 0 || bytes.len() < 2 + length || bytes[2 + length..].iter().any(|byte| *byte != 0)
    {
        return None;
    }
    let body = std::str::from_utf8(&bytes[2..2 + length]).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(body).ok()?;
    Some(JsValue::from(parsed))
}

fn main_value(
    schema: &serde_json::Value,
    fields: &[String],
    alternates: &[Vec<Option<String>>],
    payload: &Payload,
    first_payload: &Payload,
    shadow_root: &str,
    elapsed_ms: i64,
    trace_id: &str,
    session_id: &str,
) -> Result<JsValue> {
    let slots = schema_slots(schema)?;
    let by_key: std::collections::HashMap<u64, &serde_json::Value> =
        slots.iter().map(|(key, node)| (*key, *node)).collect();
    let mut object = JsObject::new();
    for index in 0..fields.len().min(58) {
        let Some(node) = by_key.get(&(index as u64)) else {
            continue;
        };
        let mut names: Vec<&str> = Vec::new();
        if let Some(name) = fields.get(index) {
            names.push(name.as_str());
        }
        for table in alternates {
            if let Some(Some(name)) = table.get(index) {
                if !names.contains(&name.as_str()) {
                    names.push(name.as_str());
                }
            }
        }
        let mut candidate = None;
        for name in names {
            let payload_value = payload.get(name).and_then(|value| {
                if !value.is_undefined() && node_compat(node, value).is_some() {
                    return Some(value.clone());
                }
                decode_packed_json(value).filter(|decoded| node_compat(node, decoded).is_some())
            });
            let from_payload = payload_value.as_ref();
            let from_first = first_payload
                .get(name)
                .filter(|value| !value.is_undefined() && node_compat(node, value).is_some());
            candidate = if index == 38 || index == 54 {
                from_first.or(from_payload)
            } else if index == 1 {
                from_payload.or(from_first)
            } else {
                from_payload
            }
            .cloned();
            if candidate.is_some() {
                break;
            }
        }
        if index == 55 {
            object.insert(index.to_string(), json!(shadow_root));
        } else if index == 16 {
            if !trace_id.is_empty() {
                object.insert(index.to_string(), json!(trace_id));
            }
        } else if index == 39 {
            if !session_id.is_empty() {
                object.insert(index.to_string(), json!(session_id));
            }
        } else if index == 52 {
            object.insert(index.to_string(), json!(0));
        } else if index == 45 {
            object.insert(index.to_string(), json!(elapsed_ms.max(0)));
        } else if let Some(value) = candidate {
            object.insert(index.to_string(), value.clone());
        } else if node.get(0).and_then(serde_json::Value::as_u64) == Some(1) {
            object.insert(index.to_string(), json!(0));
        } else if node
            .get(2)
            .and_then(|inner| inner.get(0))
            .and_then(serde_json::Value::as_u64)
            == Some(15)
        {
            object.insert(index.to_string(), JsValue::Array(Vec::new()));
        }
    }
    Ok(JsValue::Object(object))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan of `probes` whose envelope fields are named after their roles.
    fn plan(probes: JsValue) -> ProbePlan {
        js::from_value(json!({
            "record_fields":{"counter":"counter", "token":"token", "input":"input",
                "status":"status", "message":"message", "started":"started",
                "finished":"finished", "duration":"duration"},
            "payload":{"template":{"fields":{}}, "published":[], "footer":{}, "pending":null},
            "probes": probes,
        }))
        .unwrap()
    }

    /// Callbacks that outlive a probe write their fields after its clock marks.
    #[test]
    fn records_are_collected_in_order_with_signed_clock_differences() {
        let plan = plan(json!([
            {"index":1,"token":"first","input":[],"operation":{"kind":"empty"},"features":[]},
            {"index":2,"token":"second","input":{},"operation":{"kind":"empty"},"features":[]}
        ]));
        let mut calls = Vec::new();
        let mut clocks = [100, 98, 101, 105].into_iter();
        let records = plan
            .collect_records_with(
                |probe| {
                    calls.push(probe.index);
                    let fields = JsObject::from_iter([
                        ("result".into(), json!(probe.index)),
                        ("callback".into(), json!(true)),
                    ]);
                    Ok(ArrangedFields::split(fields, &["callback".to_owned()]))
                },
                || clocks.next().unwrap(),
            )
            .unwrap();
        assert_eq!(calls, [1, 2]);
        // Compare serialized JSON to check field order too.
        assert_eq!(
            records["1"].to_string(),
            r#"{"token":"first","input":[],"status":3,"message":"","result":1,"started":100,"finished":98,"duration":-2,"callback":true}"#
        );
        assert_eq!(records["2"]["duration"], 4);
        let status = || ArrangedFields {
            early: JsObject::from_iter([("status".into(), json!(0))]),
            ..ArrangedFields::default()
        };
        assert!(
            plan.collect_records_with(|_| Ok(status()), || 0).is_err(),
            "a collector may not overwrite the record's envelope"
        );
    }

    #[test]
    fn replay_maps_name_unique_response_slots_in_write_order() {
        for reference in [
            2, 3, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 23, 26, 27, 29, 31, 34, 35, 36, 37, 38,
        ] {
            let slots = replay_slots(reference).expect("every stored reference has a mapping");
            let unique: std::collections::BTreeSet<usize> = slots.iter().copied().collect();
            assert_eq!(unique.len(), slots.len(), "reference {reference}");
        }
        assert_eq!(
            replay_slots(14),
            Some(&[0, 7, 8, 6, 1, 2, 3, 4, 5, 14, 15][..])
        );
    }

    #[test]
    fn isolation_nonce_lookup_is_logged_only_without_a_supplied_nonce() {
        let plan = plan(json!([{"index":1, "token":"token", "input":null,
            "operation":{"kind":"replay", "reference":35},
            "features":["_cf_chl_opt", "random_nonce_option", "", "script[nonce]",
                "querySelector"]}]));
        let queried = ["window.frameElement", "script[nonce]"];
        for nonce in [JsValue::Null, json!(false), json!(0), json!("")] {
            let options = Options::from_iter([("random_nonce_option".into(), nonce)]);
            assert_eq!(plan.selector_log(&options), queried);
        }
        let supplied = Options::from_iter([("random_nonce_option".into(), json!("supplied"))]);
        assert_eq!(plan.selector_log(&supplied), ["window.frameElement"]);
        assert_eq!(plan.selector_log(&Options::new()), queried);
    }
    #[test]
    fn main_payload_uses_alternate_field_names_when_the_primary_name_is_missing()
    -> anyhow::Result<()> {
        let schema = serde_json::json!([16, [[5, [1]], [6, [7, 65_535]]], 0]);
        let mut fields: Vec<String> = (0..47).map(|_| "unused".to_owned()).collect();
        fields[5] = "locale".to_owned();
        fields[6] = "locale".to_owned();
        let mut alternate: Vec<Option<String>> = vec![None; 47];
        alternate[5] = Some("elapsed".to_owned());
        alternate[6] = Some("footer".to_owned());
        let payload = Payload::from_iter([
            ("elapsed".to_owned(), json!(4430)),
            ("footer".to_owned(), json!("token")),
        ]);
        let first = Payload::new();
        let value = main_value(
            &schema,
            &fields,
            &[alternate],
            &payload,
            &first,
            "",
            0,
            "",
            "",
        )?;
        assert_eq!(
            value.as_object(),
            Some(&JsObject::from_iter([
                ("5".to_owned(), json!(4430)),
                ("6".to_owned(), json!("token")),
            ]))
        );
        Ok(())
    }

    #[test]
    fn main_payload_keeps_the_recorded_error_message_length() -> anyhow::Result<()> {
        let schema = serde_json::json!([16, [[46, [1]]], 0]);
        let mut fields: Vec<String> = (0..47).map(|_| "unused".to_owned()).collect();
        fields[46] = "error_length".to_owned();
        let payload = Payload::from_iter([("error_length".to_owned(), json!(61))]);
        let first = Payload::new();
        let value = main_value(&schema, &fields, &[], &payload, &first, "", 0, "", "")?;
        assert_eq!(
            value.as_object().and_then(|object| object.get("46")),
            Some(&json!(61))
        );
        Ok(())
    }
}
