//! CGNS provenance and conversion manifest.
//!
//! The manifest records the explicit write-time CGNS conversions so that mefikit
//! can invert them automatically when reading files it produced. Standard readers
//! ignore it.

use std::collections::BTreeMap;

use hdf5_metno::{File, Group};
use serde::{Deserialize, Serialize};

use super::cgns_io::{cgns_label, cgns_name, read_descriptor, write_descriptor};
use super::error::MefikitIOError;
use super::manifest::{
    MANIFEST_VERSION, StepRecord, SupportRecord, parse_json, to_json, validate_header,
};
use super::timeline::TimePoint;
use crate::mesh::ElementType;

/// CGNS manifest descriptor name.
const CGNS_MANIFEST_DESCRIPTOR: &str = "MefikitManifest";

/// Top-level CGNS manifest stored on each `CGNSBase_t`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct CgnsManifest {
    /// Schema version.
    pub version: u32,
    /// Writer identifier.
    pub writer: String,
    /// Writer crate version.
    pub writer_version: String,
    /// Per-mesh metadata.
    #[serde(default)]
    pub meshes: BTreeMap<String, CgnsMeshManifest>,
}

impl Default for CgnsManifest {
    fn default() -> Self {
        Self {
            version: MANIFEST_VERSION,
            writer: "mefikit".to_string(),
            writer_version: env!("CARGO_PKG_VERSION").to_string(),
            meshes: BTreeMap::new(),
        }
    }
}

impl CgnsManifest {
    /// Serializes the manifest to JSON.
    pub fn to_json(&self) -> Result<String, MefikitIOError> {
        to_json(self)
    }

    /// Parses a manifest from JSON.
    pub fn from_json(text: &str) -> Result<Self, MefikitIOError> {
        let manifest: Self = parse_json(text)?;
        validate_header(&manifest.writer, manifest.version)?;
        Ok(manifest)
    }
}

/// CGNS manifest entry for one mesh.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct CgnsMeshManifest {
    /// Resolved file timeline.
    #[serde(default)]
    pub timeline: Vec<TimePoint>,
    /// Whether an NGON_n face section was synthesized for a PHED-only mesh.
    #[serde(default)]
    pub synthetic_polyhedron_faces: bool,
    /// Group conversions, keyed by original group name.
    #[serde(default)]
    pub groups: BTreeMap<String, CgnsGroupRecord>,
    /// Field metadata, keyed by base field name.
    #[serde(default)]
    pub fields: BTreeMap<String, CgnsFieldRecord>,
}

/// Field metadata recorded for automatic read-time inversion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct CgnsFieldRecord {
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

/// Write-time conversion record for one CGNS group.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum CgnsGroupRecord {
    /// CGNS boundary condition node(s).
    Boundary {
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
    SubRegion {
        /// Standard subregion node descriptors.
        nodes: Vec<SubRegionRecord>,
        /// Standard membership DataArray node name when written as a field target.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field_name: Option<String>,
    },
    /// CGNS separate domains/zones.
    Domain {
        /// Standard zone names.
        zone_names: Vec<String>,
    },
    /// CGNS family conversion.
    Family {
        /// Standard family names.
        family_names: Vec<String>,
        /// Optional standard `FamilyBC` type.
        #[serde(default)]
        bc_type: Option<String>,
        /// Standard subregions carrying family membership.
        nodes: Vec<SubRegionRecord>,
    },
}

/// A single CGNS subregion split record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct SubRegionRecord {
    /// Standard zone subregion node name.
    pub node_name: String,
    /// Region cell dimension.
    pub dimension: Option<usize>,
}

/// Writes the manifest descriptor on a CGNS base.
pub(super) fn write_cgns_manifest(
    base: &Group,
    manifest: &CgnsManifest,
) -> Result<(), MefikitIOError> {
    let text = manifest.to_json()?;
    write_descriptor(base, CGNS_MANIFEST_DESCRIPTOR, &text)
}

/// Reads the manifest from the first CGNS base that carries one.
pub(super) fn read_manifest_from_file(file: &File) -> Result<Option<CgnsManifest>, MefikitIOError> {
    let root = file.as_group()?;
    for name in root.member_names()? {
        let Ok(child) = root.group(&name) else {
            continue;
        };
        if !cgns_label(&child).is_ok_and(|label| label == "CGNSBase_t") {
            continue;
        }
        if let Some(text) = read_descriptor(&child, CGNS_MANIFEST_DESCRIPTOR)? {
            return CgnsManifest::from_json(&text).map(Some);
        }
    }
    Ok(None)
}

/// Reads the manifest entry for one CGNS base.
pub(super) fn read_manifest_for_base(
    base: &Group,
    global: Option<&CgnsManifest>,
) -> Result<Option<CgnsMeshManifest>, MefikitIOError> {
    if let Some(text) = read_descriptor(base, CGNS_MANIFEST_DESCRIPTOR)? {
        let manifest = CgnsManifest::from_json(&text)?;
        let base_name = cgns_name(base)?;
        return Ok(manifest.meshes.get(&base_name).cloned());
    }
    let Some(manifest) = global else {
        return Ok(None);
    };
    let base_name = cgns_name(base)?;
    Ok(manifest.meshes.get(&base_name).cloned())
}
