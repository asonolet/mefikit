//! Shared primitives for format-valid provenance manifests.
//!
//! Each format owns its full manifest schema in its own module; only the
//! common JSON envelope helpers and field/step records live here.

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::error::MefikitIOError;

/// Current manifest schema version.
pub(crate) const MANIFEST_VERSION: u32 = 2;

/// Serializes a manifest to JSON.
pub(crate) fn to_json<T: Serialize>(manifest: &T) -> Result<String, MefikitIOError> {
    serde_json::to_string(manifest)
        .map_err(|e| MefikitIOError::Encode(format!("manifest serialization failed: {e}")))
}

/// Parses a manifest JSON document.
pub(crate) fn parse_json<T: DeserializeOwned>(text: &str) -> Result<T, MefikitIOError> {
    serde_json::from_str(text)
        .map_err(|e| MefikitIOError::MalformedFile(format!("invalid manifest: {e}")))
}

/// Validates the common manifest writer/version header.
pub(crate) fn validate_header(writer: &str, version: u32) -> Result<(), MefikitIOError> {
    if writer != "mefikit" {
        return Err(MefikitIOError::MalformedFile(format!(
            "manifest writer {writer:?} is not supported"
        )));
    }
    if version != MANIFEST_VERSION {
        return Err(MefikitIOError::MalformedFile(format!(
            "unsupported manifest version {version} (expected {MANIFEST_VERSION})"
        )));
    }
    Ok(())
}

/// Field support in a manifest.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum SupportRecord {
    /// Cell support at a topological dimension.
    Cells {
        /// Topological dimension.
        dimension: usize,
    },
    /// Node support.
    Nodes,
}

/// One original field step and its position in the standard timeline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct StepRecord {
    /// Original step number.
    pub step: u64,
    /// Original time.
    pub time: f64,
    /// Optional MED substep/order label, omitted when unused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub substep: Option<u64>,
    /// Index in the format manifest's timeline.
    pub timeline_index: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_record_omits_absent_substep() {
        let record = StepRecord {
            step: 2,
            time: 0.5,
            substep: None,
            timeline_index: 1,
        };
        let json = serde_json::to_string(&record).unwrap();
        assert!(!json.contains("substep"));
        let parsed: StepRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.substep, None);

        let record = StepRecord {
            step: 2,
            time: 0.5,
            substep: Some(4),
            timeline_index: 1,
        };
        let json = serde_json::to_string(&record).unwrap();
        assert!(json.contains("\"substep\":4"));
        let parsed: StepRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.substep, Some(4));
    }
}
