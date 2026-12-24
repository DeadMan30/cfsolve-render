//! Recovered fields for the network information probe.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::stage2::analysis::recognize::ProbeView;
use crate::stage2::reference;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Fields {
    /// Maps output fields to connection properties in the order the probe stores them.
    #[serde(rename = "fields")]
    pub properties: IndexMap<String, String>,
}

/// Recovers `navigator.connection` properties from the strings after their output names.
pub(crate) fn recognize(probe: &ProbeView<'_>) -> Option<Fields> {
    const PROPERTIES: [&str; 6] = [
        "downlink",
        "downlinkMax",
        "effectiveType",
        "rtt",
        "saveData",
        "type",
    ];
    let strings = &probe.strings;
    if !(strings.has("connection") && strings.has("downlinkMax")) {
        return None;
    }
    let mut properties = IndexMap::new();
    for pair in strings.features().windows(2) {
        if PROPERTIES.contains(&pair[1].as_str()) && !PROPERTIES.contains(&pair[0].as_str()) {
            properties.insert(pair[0].clone(), pair[1].clone());
        }
    }
    let named = reference::NETWORK_INFORMATION_OUTPUTS
        .iter()
        .all(|field| strings.has(field));
    if named && !strings.stores_all(&reference::NETWORK_INFORMATION_OUTPUTS) {
        return None;
    }
    if properties.len() != PROPERTIES.len() {
        if !(strings.has("navigator") && strings.has_all(&PROPERTIES)) {
            return None;
        }
        properties = reference::NETWORK_INFORMATION_OUTPUTS
            .into_iter()
            .zip(PROPERTIES)
            .map(|(field, property)| (field.to_owned(), property.to_owned()))
            .collect();
    }
    Some(Fields { properties })
}
