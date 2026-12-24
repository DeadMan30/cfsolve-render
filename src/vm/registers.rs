//! The VM register file, whose reader and writer functions access 256 registers.
//!
//! Each value has a type tag and is masked by a rolling `state`. A digest updated on every write
//! determines the mask. Separate fields hold the program counter and dispatch key. Handlers access
//! registers through the reader and writer, direct tag and value writes, or the counter and key
//! fields.
//!
//! The interpreter keeps the mask and digest at zero. Stored values are therefore unmasked, and
//! changing the mask has no effect. Member names match the build variant.

use std::collections::BTreeSet;

use oxc::ast::ast::Function;
use oxc::ast_visit::{Visit, walk};

use crate::js;

/// Meaning of a field on the register file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Member {
    /// Rolling mask, the digest used to compute it, or the digest's halves.
    Mask,
    /// Flag indicating whether the program counter or dispatch key holds a masked integer.
    Integer,
    Pc,
    Key,
    /// Program counter or dispatch key value when it is not an integer.
    OtherPc,
    OtherKey,
    /// Register indices for the program counter and dispatch key.
    PcIndex,
    KeyIndex,
    Values,
    Tags,
    CacheIndex,
    CacheValue,
    /// Register-file digest halves and combined value, unused with a fixed zero mask.
    DigestLow,
    DigestHigh,
    Digest,
}

/// Field names used by the register-file class in one build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Names {
    /// Older builds, using the field names in [`Member::of`].
    #[default]
    Legacy,
    /// Newer builds, whose register-file class uses single-letter and dollar fields.
    Compact,
}

impl Names {
    /// The meaning of a register-file field in this build.
    #[must_use]
    pub(crate) fn member(self, name: &str) -> Option<Member> {
        match self {
            Self::Legacy => Member::of(name),
            Self::Compact => Member::of_compact(name),
        }
    }

    /// Detects the register-file field names from the reader and writer functions.
    #[must_use]
    pub(crate) fn detect(read: &Function<'_>, write: &Function<'_>) -> Self {
        let mut names = FieldNames(BTreeSet::new());
        names.visit_function(read, oxc::semantic::ScopeFlags::Function);
        names.visit_function(write, oxc::semantic::ScopeFlags::Function);
        let legacy = names
            .0
            .iter()
            .any(|name| matches!(name.as_str(), "j" | "l" | "F" | "J" | "O" | "K" | "L"));
        let compact = names.0.iter().any(|name| {
            matches!(
                name.as_str(),
                "P" | "R" | "G" | "I" | "$" | "aa" | "N" | "C" | "T" | "U" | "V"
            )
        });
        if compact && !legacy {
            Self::Compact
        } else {
            Self::Legacy
        }
    }
}

struct FieldNames(BTreeSet<String>);

impl<'a> Visit<'a> for FieldNames {
    fn visit_member_expression(&mut self, member: &oxc::ast::ast::MemberExpression<'a>) {
        if let Some(name) = crate::js::ast::member_str(member) {
            self.0.insert(name.to_owned());
        }
        walk::walk_member_expression(self, member);
    }
}

impl Member {
    /// The meaning of a field in older builds.
    #[must_use]
    pub(crate) fn of(name: &str) -> Option<Self> {
        Some(match name {
            "h" | "O" | "K" | "L" => Self::Mask,
            "j" | "m" => Self::Integer,
            "i" => Self::Pc,
            "l" => Self::Key,
            "A" => Self::OtherPc,
            "v" => Self::OtherKey,
            "D" => Self::PcIndex,
            "F" => Self::KeyIndex,
            "H" => Self::Values,
            "J" => Self::Tags,
            _ => return None,
        })
    }

    /// The meaning of a field in newer builds.
    #[must_use]
    pub(crate) fn of_compact(name: &str) -> Option<Self> {
        Some(match name {
            "m" => Self::Mask,
            "P" | "R" => Self::Integer,
            "v" => Self::Pc,
            "A" => Self::Key,
            "$" => Self::OtherPc,
            "aa" => Self::OtherKey,
            "G" => Self::PcIndex,
            "I" => Self::KeyIndex,
            "H" => Self::Values,
            "D" => Self::Tags,
            "N" => Self::CacheIndex,
            "C" => Self::CacheValue,
            "U" => Self::DigestLow,
            "T" => Self::DigestHigh,
            "V" => Self::Digest,
            _ => return None,
        })
    }
}

/// Arrays storing register values and tags at matching indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slots {
    Values,
    Tags,
}

/// Decoding rule used by the reader for a value with `tag`, assuming a zero mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stored {
    /// Tag 1 stores an integer XORed with the tag's upper bits.
    Integer(i32),
    /// Tag 2 stores a boolean as a comparison with the tag's upper bits.
    Boolean(i32),
    /// Tag -4 stores an encrypted string record, decrypted by the reader.
    Record,
    /// All other tags store the value directly.
    Plain,
}

impl Stored {
    #[must_use]
    pub(crate) fn of(tag: f64) -> Self {
        let tag = js::int32(tag);
        if tag == -4 {
            return Self::Record;
        }
        match tag & 3 {
            1 => Self::Integer(tag >> 2),
            2 => Self::Boolean(tag >> 2),
            _ => Self::Plain,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::js::ast::ParsedScript;

    #[test]
    fn maps_legacy_and_compact_field_names() {
        assert_eq!(Names::Legacy.member("m"), Some(Member::Integer));
        assert_eq!(Names::Legacy.member("D"), Some(Member::PcIndex));
        assert_eq!(Names::Legacy.member("v"), Some(Member::OtherKey));
        assert_eq!(Names::Compact.member("m"), Some(Member::Mask));
        assert_eq!(Names::Compact.member("D"), Some(Member::Tags));
        assert_eq!(Names::Compact.member("v"), Some(Member::Pc));
        assert_eq!(Names::Compact.member("P"), Some(Member::Integer));
    }

    #[test]
    fn detects_compact_field_names_from_accessors() {
        let source = "function read(r, i) { return r.D[i] === -4 ? r.H[i] : r.H[i]; } function write(r, i, v) { if (i === r.G) r.v = v; else r.H[i] = v; }";
        let parsed = ParsedScript::parse("t", source).expect("source parses");
        let script = parsed.script();
        let functions = crate::vm::extract::functions(&script.program.body);
        let read = functions.values().next().expect("one function");
        let write = functions.values().nth(1).expect("two functions");
        assert_eq!(Names::detect(read, write), Names::Compact);
    }
}
