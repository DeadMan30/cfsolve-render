//! Runs the analysis pipeline described by [`super`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::Result;
use serde::Serialize;

use super::recognize::{ProbeView, Strings};
use super::{audit, controller, discovery, envelope};
use crate::candidates;
use crate::js::{JsObject, JsValue};
use crate::listing::Index;
use crate::script::Source;
use crate::stage2::payload::{self, Layout};
use crate::stage2::probes::worker_fetch;
use crate::stage2::records::{Envelope, Probe, ProbePlan, WriteOrder};
use crate::stage2::reference::ISOLATION_FAILURE_FIELDS;
use crate::stage2::registry::{AUDIT_PROBE, Kind, Operation};
use crate::stage2::trace::Trace;
use crate::stage2::vocabulary::{self, Vocabulary};
use crate::vm::{Constant, Effect, Failure, Listing, Position, Term};

/// A recovered probe plan with supporting analysis evidence.
pub struct Analysis {
    plan: ProbePlan,
    program_bytes: usize,
    instructions: usize,
    /// The program's string pool, and where it is loaded.
    pool_pc: u32,
    pool_text: String,
    /// Positions that do not decode.
    failures: Vec<Failure>,
    /// Each probe's evidence, in the plan's order.
    evidence: Vec<ProbeEvidence>,
}

/// How one probe was found and recognized.
#[derive(Debug)]
pub struct ProbeEvidence {
    /// Dispatcher states for record creation, result collection, and completion.
    pub states: [String; 3],
    /// Where its collection function starts.
    pub function: Position,
    /// The one-based index of the reference probe it was paired with.
    pub reference: Option<usize>,
}

impl Analysis {
    #[must_use]
    pub fn plan(&self) -> &ProbePlan {
        &self.plan
    }

    /// Each probe with its evidence, in the order the program runs them.
    pub fn probes(&self) -> impl Iterator<Item = (&Probe, &ProbeEvidence)> {
        self.plan.probes().iter().zip(&self.evidence)
    }

    #[must_use]
    pub fn artifact(&self) -> Artifact<'_> {
        let failures = self.failures.iter();
        let probes = self.probes().map(|(probe, evidence)| ProbeArtifact {
            index: probe.index,
            states: &evidence.states,
            token: &probe.token,
            input: &probe.input,
            function: (evidence.function.pc, evidence.function.key),
            operation: probe.operation.as_ref(),
            features: &probe.features,
            writes: &probe.writes,
            replay_literals: &probe.replay_literals,
            reference: evidence.reference,
        });
        Artifact {
            payload: &self.plan.payload,
            program_bytes: self.program_bytes,
            instructions: self.instructions,
            pool_pc: self.pool_pc,
            pool_text: &self.pool_text,
            failures: failures
                .map(|failure| (failure.pc, failure.key, failure.to_string()))
                .collect(),
            record_fields: &self.plan.record_fields,
            probes: probes.collect(),
            controller_trace: self.plan.controller_trace.as_deref(),
        }
    }
}

/// `stage2.json`, in its established field order and encodings.
#[derive(Serialize)]
pub struct Artifact<'analysis> {
    payload: &'analysis Layout,
    program_bytes: usize,
    instructions: usize,
    pool_pc: u32,
    pool_text: &'analysis str,
    /// `[pc, key, cause]` arrays.
    failures: Vec<(u32, u8, String)>,
    record_fields: &'analysis Envelope,
    probes: Vec<ProbeArtifact<'analysis>>,
    controller_trace: Option<&'analysis str>,
}

/// A probe in `stage2.json`, with its evidence.
#[derive(Serialize)]
struct ProbeArtifact<'analysis> {
    index: usize,
    states: &'analysis [String; 3],
    token: &'analysis str,
    input: &'analysis JsValue,
    /// The collection function's start, as a `[pc, key]` array.
    function: (u32, u8),
    operation: Option<&'analysis Operation>,
    features: &'analysis [String],
    writes: &'analysis WriteOrder,
    replay_literals: &'analysis JsObject,
    reference: Option<usize>,
}

/// Analyzes a probe program using the VM recovered from its session script.
pub fn analyze(source: &Source, program: &[u8]) -> Result<Analysis> {
    // Include `cf-chl-peek` when resolving hashed comparisons. The worker-fetch probe reads
    // this header but does not store its name as a program string.
    let machine = source.machine()?;
    let listing = machine.disassemble_from(program, &[machine.entry()], &["cf-chl-peek"])?;
    let index = Index::new(&listing);
    let (pool_pc, pool) = index.pool()?;
    let discovery = discovery::discover(&index, pool)?;
    let mut wrapper: BTreeSet<String> = discovery
        .probes
        .first()
        .map(|first| first.features.iter().cloned().collect())
        .unwrap_or_default();
    for probe in &discovery.probes {
        wrapper.retain(|text| probe.features.contains(text));
    }
    // Builds with hex names decode program-wide names, such as the record envelope's, in every
    // probe instead of loading them once in the header. Recognizers treat them as header names.
    let hex_names = wrapper.iter().filter(|text| vocabulary::is_hex_name(&text));
    let header: BTreeSet<String> = index.header().values().chain(hex_names).cloned().collect();
    let session_features: Vec<&[String]> = discovery
        .probes
        .iter()
        .map(|probe| probe.features.as_slice())
        .collect();
    let token_orders: Vec<Vec<String>> = discovery
        .probes
        .iter()
        .map(|probe| token_order(&listing, probe.function.pc))
        .collect();
    let mut vocabulary = Vocabulary::infer_with_orders(&session_features, &token_orders);
    for position in 0..discovery.probes.len() {
        if vocabulary.partner(position) == Some(4) {
            vocabulary.forget_references(position, &worker_fetch::OUTPUTS);
        }
    }
    for (position, raw) in discovery.probes.iter().enumerate() {
        if vocabulary.partner(position) == Some(AUDIT_PROBE)
            && let Some(names) = audit::names(&index, &raw.writes.fields)
        {
            vocabulary.pin(position, names);
        }
    }
    let mut probes = Vec::new();
    let mut evidence = Vec::new();
    for (position, raw) in discovery.probes.into_iter().enumerate() {
        let to_reference = |text: &String| vocabulary.to_reference(position, text).to_owned();
        let features: Vec<String> = raw.features.iter().map(to_reference).collect();
        let outputs: BTreeSet<String> = raw.outputs.iter().map(to_reference).collect();
        let reference = vocabulary.partner(position);
        // Treat an unrecognized computed probe as a device fact and replay its paired reference
        // answer.
        let operation = Operation::recognize(&ProbeView {
            index: &index,
            vocabulary: &vocabulary,
            position,
            header: &header,
            wrapper: &wrapper,
            pool,
            entry: raw.function.pc,
            session_features: &raw.features,
            writes: &raw.writes,
            strings: Strings::new(&features, &outputs),
        })
        .or(reference.map(|reference| Operation::Replay { reference }));
        let mut replay_literals = JsObject::new();
        // The last history result write is its exception branch. The eval callback reports the
        // same failure marker. Both are program literals.
        if reference.and_then(Kind::from_reference) == Some(Kind::Isolation) {
            let marker = isolation_literal(&index, &raw.features).or_else(|| {
                index
                    .stores()
                    .iter()
                    .rev()
                    .filter(|store| {
                        vocabulary.to_reference(position, &store.key) == ISOLATION_FAILURE_FIELDS[1]
                    })
                    .find_map(|store| {
                        index
                            .text(store.pc, &store.value)
                            .filter(|text| vocabulary::is_hex_name(&text))
                    })
            });
            if let Some(marker) = marker {
                for name in ISOLATION_FAILURE_FIELDS {
                    replay_literals.insert(
                        vocabulary.to_session(position, name).to_owned(),
                        JsValue::String(marker.clone()),
                    );
                }
            }
        }
        let mut slot_literals = JsObject::new();
        if reference == Some(35)
            && let Some(token) = environment_literal(&index, &raw.features)
        {
            slot_literals.insert("2".into(), JsValue::String(token));
        }
        probes.push(Probe {
            index: raw.index,
            token: raw.token,
            input: raw.input,
            operation,
            features: raw.features,
            writes: raw.writes,
            replay_literals,
            slot_literals,
        });
        evidence.push(ProbeEvidence {
            states: raw.states,
            function: raw.function,
            reference,
        });
    }
    let scan = payload::scan(&index, pool);
    let record_fields = envelope::recover(
        &index,
        &probes,
        evidence.first().map_or(0, |evidence| evidence.function.pc),
        &discovery.creation,
        &discovery.finish,
        &scan.literals(),
    )?;
    vocabulary.forbid_sessions(&record_fields.names());
    let payload = scan.layout(&index, &record_fields.counter)?;
    let controller_trace = Trace::recover(source)
        .and_then(|trace| controller_frame(&index, &evidence, trace.push.as_deref()?));
    let serializer = crate::challenge::binary::read_second(&listing, probes.len())?;
    Ok(Analysis {
        plan: ProbePlan {
            record_fields,
            probes,
            payload,
            controller_trace,
            vocabulary: OnceLock::from(vocabulary),
            serializer,
        },
        program_bytes: program.len(),
        instructions: listing.instructions.len(),
        pool_pc,
        pool_text: pool.to_owned(),
        failures: listing.failures.clone(),
        evidence,
    })
}

/// Collects a probe's token names in deterministic control-flow traversal order.
fn token_order(listing: &Listing, entry: u32) -> Vec<String> {
    let mut hidden: HashMap<u32, Vec<u32>> = HashMap::new();
    for branch in &listing.hidden {
        hidden
            .entry(branch.compare)
            .or_default()
            .push(branch.target.pc);
    }
    let mut seen = BTreeSet::new();
    let mut seen_tokens = HashSet::new();
    let mut tokens = Vec::new();
    let mut pending = vec![entry];
    while let Some(pc) = pending.pop() {
        if !seen.insert(pc) {
            continue;
        }
        let Some(instruction) = listing.instructions.get(&pc) else {
            continue;
        };
        let text = instruction.to_string();
        for token in hex_tokens(&text) {
            if seen_tokens.insert(token.to_owned()) {
                tokens.push(token.to_owned());
            }
        }
        let mut exits = Vec::new();
        let mut closures = Vec::new();
        for path in &instruction.paths {
            if let Some(next) = path.exit.continues_at() {
                exits.push(next.pc);
            }
            for effect in &path.effects {
                effect.visit_terms(&mut |term| {
                    if let Term::Closure { pc, .. } = term {
                        closures.push(*pc);
                    }
                });
            }
        }
        closures.sort_unstable();
        closures.dedup();
        closures.reverse();
        pending.extend(closures);
        exits.reverse();
        pending.extend(exits);
        if let Some(targets) = hidden.get(&pc) {
            for target in targets.iter().rev() {
                pending.push(*target);
            }
        }
    }
    tokens
}

/// Returns the randomized token names found in `text`, in order.
fn hex_tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    for at in 0..bytes.len() {
        if bytes[at] != b'_' {
            continue;
        }
        if let Some(candidate) = text.get(at..at + 25)
            && vocabulary::is_hex_name(candidate)
        {
            tokens.push(candidate);
        }
    }
    tokens
}

/// Recovers the isolation probe's failure marker from its collection function. The marker is
/// a literal in that function, but not a discovered feature because it sits on a hidden branch.
fn isolation_literal(index: &Index, features: &[String]) -> Option<String> {
    let known: BTreeSet<&str> = features.iter().map(String::as_str).collect();
    let mut owners_by_text: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
    for (&pc, text) in index.strings() {
        if known.contains(text)
            && let Some(owner) = index.entry_at_or_before(pc)
        {
            owners_by_text.entry(text).or_default().insert(owner);
        }
    }
    let mut scores: BTreeMap<u32, usize> = BTreeMap::new();
    for owners in owners_by_text.values() {
        if owners.len() == 1
            && let Some(&owner) = owners.iter().next()
        {
            *scores.entry(owner).or_default() += 1;
        }
    }
    let max = scores.values().copied().max()?;
    let owners: Vec<u32> = scores
        .into_iter()
        .filter_map(|(owner, score)| (score == max).then_some(owner))
        .collect();
    let owner = crate::candidates::exactly_one(owners, "isolation probe function").ok()?;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for (_, effect) in index.effects_in(index.function_at(owner)) {
        effect.visit_terms(&mut |term| {
            if let Some(text) = term.string()
                && vocabulary::is_hex_name(text)
                && !known.contains(text)
            {
                *counts.entry(text.to_owned()).or_default() += 1;
            }
        });
    }
    let fewest = counts.values().copied().min()?;
    let candidates: Vec<String> = counts
        .into_iter()
        .filter_map(|(text, count)| (count == fewest).then_some(text))
        .collect();
    crate::candidates::exactly_one(candidates, "isolation failure marker").ok()
}
/// Recovers the environment probe's hidden gamepads token. The token is loaded only on the
/// SecurityError branch, which normal feature discovery does not walk.
fn environment_literal(index: &Index, features: &[String]) -> Option<String> {
    let mut security = BTreeSet::new();
    let mut gamepads = BTreeSet::new();
    for (pc, effect) in index.effects_in(..) {
        let mut is_security = false;
        let mut is_gamepads = false;
        effect.visit_terms(&mut |term| match term.string() {
            Some("SecurityError") => is_security = true,
            Some("getGamepads") => is_gamepads = true,
            _ => {}
        });
        if !is_security && !is_gamepads {
            continue;
        }
        let Some(entry) = index.entry_at_or_before(pc) else {
            continue;
        };
        if is_security {
            security.insert(entry);
        }
        if is_gamepads {
            gamepads.insert(entry);
        }
    }
    let owners: Vec<u32> = security.intersection(&gamepads).copied().collect();
    let owner = candidates::exactly_one(owners, "environment probe function").ok()?;
    let known: BTreeSet<&str> = features.iter().map(String::as_str).collect();
    let range = index.function_at(owner);
    let mut assignments = Vec::new();
    for (&pc, instruction) in index.listing().instructions.range(range.clone()) {
        for effect in instruction.effects() {
            if let Effect::Set(register, Term::Const(Constant::String(text))) = effect
                && vocabulary::is_hex_name(&text)
            {
                assignments.push((pc, *register, text.clone()));
            }
        }
    }
    let hidden = candidates::exactly_one(
        assignments
            .iter()
            .map(|(_, _, text)| text)
            .filter(|text| !known.contains(text.as_str())),
        "environment probe hidden literal",
    )
    .ok()?
    .clone();

    // The security error branch stores one token; the ordinary branch stores its partner in
    // the same slot. The Safari profile takes the ordinary branch.
    let &(hidden_pc, hidden_register, _) =
        assignments.iter().find(|(_, _, text)| text == &hidden)?;
    let store = environment_store(index, hidden_pc, hidden_register)?;
    let mut partners = BTreeSet::new();
    for (pc, register, text) in assignments {
        if text != hidden
            && known.contains(text.as_str())
            && environment_store(index, pc, register) == Some(store)
        {
            partners.insert(text);
        }
    }
    candidates::exactly_one(partners, "ordinary gamepads token").ok()
}

/// Follows a single continuation path from a token assignment to the store that uses its
/// register as the value, returning that store's program counter.
fn environment_store(index: &Index, mut pc: u32, register: u8) -> Option<u32> {
    let mut seen = BTreeSet::new();
    for step in 0..8 {
        if !seen.insert(pc) {
            return None;
        }
        let instruction = index.listing().instructions.get(&pc)?;
        if step > 0 {
            for effect in instruction.effects() {
                if let Effect::SetProperty { value, .. } = effect
                    && matches!(value.as_ref(), Term::Reg(target) if *target == register)
                {
                    return Some(pc);
                }
                if let Effect::Set(target, _) = effect
                    && *target == register
                {
                    return None;
                }
            }
        }
        let exits: BTreeSet<u32> = instruction.exits().collect();
        if exits.len() != 1 {
            return None;
        }
        pc = *exits.iter().next()?;
    }
    None
}

/// The early audit runs in the worker-navigator continuation if that probe has finished.
/// Synchronous probes between the worker and the audit do not replace that continuation.
/// Without a preceding worker, the iframe callback remains the controller frame.
fn controller_frame(index: &Index<'_>, evidence: &[ProbeEvidence], push: &str) -> Option<String> {
    let audits =
        (0..evidence.len()).filter(|&position| evidence[position].reference == Some(AUDIT_PROBE));
    let position = candidates::exactly_one(audits, "environment audit").ok()?;
    let worker = evidence[..position].iter().rev().find(|probe| {
        probe.reference.and_then(Kind::from_reference) == Some(Kind::WorkerNavigator)
    })?;
    controller::controller_trace(index, push, worker.function.pc)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::vm::{Constant, Effect, Exit, Instruction, Listing, Path, Position, Term};

    fn branch(pc: u32, text: &str, register: u8, next: u32) -> (u32, Instruction) {
        (
            pc,
            Instruction {
                pc,
                key: 0,
                opcode: 0,
                paths: vec![Path {
                    conditions: Vec::new(),
                    effects: vec![Effect::Set(
                        register,
                        Term::Const(Constant::String(text.to_owned())),
                    )],
                    exit: Exit::Next { pc: next, key: 0 },
                }],
            },
        )
    }

    #[test]
    fn environment_uses_the_ordinary_gamepads_token() {
        let mut instructions = BTreeMap::new();
        for (pc, instruction) in [
            branch(100, "SecurityError", 1, 101),
            branch(101, "getGamepads", 2, 102),
            branch(102, "_aaaaaaaaaaaaaaaaaaaaaaaa", 3, 104),
            branch(110, "_bbbbbbbbbbbbbbbbbbbbbbbb", 3, 104),
        ] {
            instructions.insert(pc, instruction);
        }
        instructions.insert(
            104,
            Instruction {
                pc: 104,
                key: 0,
                opcode: 0,
                paths: vec![Path {
                    conditions: Vec::new(),
                    effects: vec![Effect::SetProperty {
                        object: Box::new(Term::Reg(1)),
                        key: Box::new(Term::Reg(2)),
                        value: Box::new(Term::Reg(3)),
                    }],
                    exit: Exit::Return,
                }],
            },
        );
        let listing = Listing {
            instructions,
            functions: vec![Position::new(100, 0)],
            ..Listing::default()
        };
        let index = Index::new(&listing);
        let features = vec!["_bbbbbbbbbbbbbbbbbbbbbbbb".to_owned()];
        assert_eq!(
            environment_literal(&index, &features),
            Some("_bbbbbbbbbbbbbbbbbbbbbbbb".to_owned())
        );
    }
    #[test]
    fn isolation_marker_prefers_the_literal_written_once() {
        let mut instructions = BTreeMap::new();
        for (pc, instruction) in [
            branch(100, "data:,0", 1, 101),
            branch(101, "_aaaaaaaaaaaaaaaaaaaaaaaa", 2, 102),
            branch(102, "_bbbbbbbbbbbbbbbbbbbbbbbb", 2, 103),
            branch(103, "_aaaaaaaaaaaaaaaaaaaaaaaa", 2, 104),
        ] {
            instructions.insert(pc, instruction);
        }
        let listing = Listing {
            instructions,
            functions: vec![Position::new(100, 0)],
            ..Listing::default()
        };
        let index = Index::new(&listing);
        let features = vec!["data:,0".to_owned()];
        assert_eq!(
            isolation_literal(&index, &features),
            Some("_bbbbbbbbbbbbbbbbbbbbbbbb".to_owned())
        );
    }
    #[test]
    fn isolation_marker_uses_the_function_with_its_unique_features() {
        let mut instructions = BTreeMap::new();
        for (pc, instruction) in [
            branch(100, "data:,0", 1, 101),
            branch(101, "_aaaaaaaaaaaaaaaaaaaaaaaa", 2, 102),
        ] {
            instructions.insert(pc, instruction);
        }
        let listing = Listing {
            instructions,
            functions: vec![Position::new(100, 0)],
            ..Listing::default()
        };
        let index = Index::new(&listing);
        let features = vec!["data:,0".to_owned()];
        assert_eq!(
            isolation_literal(&index, &features),
            Some("_aaaaaaaaaaaaaaaaaaaaaaaa".to_owned())
        );
    }
}
