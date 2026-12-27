//! Format-valid provenance and conversion manifest.
//!
//! The manifest records the explicit write-time conversions so that mefikit can
//! invert them automatically when reading files it produced. Standard readers
//! ignore it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::error::MefikitIOError;
use super::timeline::TimePoint;
use crate::mesh::ElementType;

/// Current manifest schema version.
pub const MANIFEST_VERSION: u32 = 1;

/// Top-level manifest stored in a file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    /// Schema version.
    pub version: u32,
    /// Writer identifier.
    pub writer: String,
    /// Writer crate version.
    pub writer_version: String,
    /// Per-mesh metadata.
    #[serde(default)]
    pub meshes: BTreeMap<String, MeshManifest>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            version: MANIFEST_VERSION,
            writer: "mefikit".to_string(),
            writer_version: env!("CARGO_PKG_VERSION").to_string(),
            meshes: BTreeMap::new(),
        }
    }
}

impl Manifest {
    /// Serializes the manifest to JSON.
    pub fn to_json(&self) -> Result<String, MefikitIOError> {
        serde_json::to_string(self)
            .map_err(|e| MefikitIOError::Encode(format!("manifest serialization failed: {e}")))
    }

    /// Parses a manifest from JSON.
    pub fn from_json(text: &str) -> Result<Self, MefikitIOError> {
        let manifest: Self = serde_json::from_str(text)
            .map_err(|e| MefikitIOError::MalformedFile(format!("invalid manifest: {e}")))?;
        if manifest.writer != "mefikit" {
            return Err(MefikitIOError::MalformedFile(format!(
                "manifest writer {:?} is not supported",
                manifest.writer
            )));
        }
        if manifest.version != MANIFEST_VERSION {
            return Err(MefikitIOError::MalformedFile(format!(
                "unsupported manifest version {} (expected {MANIFEST_VERSION})",
                manifest.version
            )));
        }
        Ok(manifest)
    }
}

/// Manifest entry for one mesh.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MeshManifest {
    /// Original coordinate space dimension (important for padded VTKHDF points).
    #[serde(default)]
    pub space_dimension: Option<usize>,
    /// Resolved file timeline.
    #[serde(default)]
    pub timeline: Vec<TimePoint>,
    /// Whether an NGON_n face section was synthesized for a PHED-only mesh.
    #[serde(default)]
    pub synthetic_polyhedron_faces: bool,
    /// Group conversions, keyed by original group name.
    #[serde(default)]
    pub groups: BTreeMap<String, GroupRecord>,
    /// Field metadata, keyed by base field name.
    #[serde(default)]
    pub fields: BTreeMap<String, FieldRecord>,
}

/// Field metadata recorded for automatic read-time inversion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldRecord {
    /// Field support.
    pub support: SupportRecord,
    /// Whether the stored field is a time series.
    pub is_series: bool,
    /// Original steps and their resolved timeline index.
    pub steps: Vec<StepRecord>,
    /// Standard scalar array node names, one per field component.
    #[serde(default)]
    pub component_names: Vec<String>,
    /// Original trailing shape of the field values (after the first axis).
    #[serde(default)]
    pub trailing_shape: Vec<usize>,
}

/// Serializable field support.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SupportRecord {
    /// Cell support at a topological dimension.
    Cells { dimension: usize },
    /// Node support.
    Nodes,
}

/// One original field step and its position in the standard timeline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepRecord {
    /// Original step number.
    pub step: u64,
    /// Original time.
    pub time: f64,
    /// Optional MED substep/order label, omitted when unused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub substep: Option<u64>,
    /// Index in `MeshManifest::timeline`.
    pub timeline_index: usize,
}

/// Write-time conversion record for one group.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GroupRecord {
    /// CGNS boundary condition node(s).
    CgnsBoundary {
        /// Standard BC type string.
        bc_type: String,
        /// Standard grid location.
        location: String,
        /// Standard BC node names (one per element dimension if split).
        node_names: Vec<String>,
        /// Optional family name.
        family: Option<String>,
        /// Exact original element membership (canonical element type -> local ids).
        #[serde(default)]
        elements: BTreeMap<ElementType, Vec<usize>>,
    },
    /// CGNS zone subregions.
    CgnsSubRegion {
        /// Standard subregion node descriptors.
        nodes: Vec<SubRegionRecord>,
        /// Standard membership DataArray node name when written as a field target.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field_name: Option<String>,
    },
    /// CGNS separate domains/zones.
    CgnsDomain {
        /// Standard zone names.
        zone_names: Vec<String>,
    },
    /// CGNS family conversion.
    CgnsFamily {
        /// Standard family names.
        family_names: Vec<String>,
        /// Optional standard `FamilyBC` type.
        #[serde(default)]
        bc_type: Option<String>,
        /// Standard subregions carrying family membership.
        nodes: Vec<SubRegionRecord>,
    },
    /// VTKHDF cell mask field.
    VtkhdfCellMask {
        /// Standard CellData field name.
        field_name: String,
    },
    /// VTKHDF point mask field.
    VtkhdfPointMask {
        /// Standard PointData field name.
        field_name: String,
        /// Exact original element membership (canonical element type -> local ids).
        #[serde(default)]
        elements: BTreeMap<ElementType, Vec<usize>>,
    },
}

/// A single CGNS subregion split record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SubRegionRecord {
    /// Standard zone subregion node name.
    pub node_name: String,
    /// Region cell dimension.
    pub dimension: Option<usize>,
}

/// Filename for a manifest JSON payload inside HDF5.
pub const MANIFEST_DATASET: &str = "manifest";

/// Reads a manifest from a JSON string option.
pub fn parse_optional_manifest(text: Option<String>) -> Result<Option<Manifest>, MefikitIOError> {
    text.map(|s| Manifest::from_json(&s)).transpose()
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
