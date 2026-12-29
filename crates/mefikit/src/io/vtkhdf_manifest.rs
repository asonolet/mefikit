//! VTKHDF provenance and conversion manifest.
//!
//! The manifest records the explicit write-time VTKHDF conversions so that
//! mefikit can invert them automatically when reading files it produced.
//! Standard readers ignore it.

use std::collections::BTreeMap;

use hdf5_metno::{File, Group};
use ndarray::Array1;
use serde::{Deserialize, Serialize};

use super::error::MefikitIOError;
use super::manifest::{
    MANIFEST_VERSION, StepRecord, SupportRecord, parse_json, to_json, validate_header,
};
use super::timeline::TimePoint;

const VTKHDF_MANIFEST_GROUP: &str = "Mefikit";
const MANIFEST_DATASET: &str = "manifest";

/// Top-level VTKHDF manifest stored in the optional `/Mefikit` group.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VtkhdfManifest {
    /// Schema version.
    pub version: u32,
    /// Writer identifier.
    pub writer: String,
    /// Writer crate version.
    pub writer_version: String,
    /// Per-mesh metadata.
    #[serde(default)]
    pub meshes: BTreeMap<String, VtkhdfMeshManifest>,
}

impl Default for VtkhdfManifest {
    fn default() -> Self {
        Self {
            version: MANIFEST_VERSION,
            writer: "mefikit".to_string(),
            writer_version: env!("CARGO_PKG_VERSION").to_string(),
            meshes: BTreeMap::new(),
        }
    }
}

impl VtkhdfManifest {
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

/// VTKHDF manifest entry for one mesh.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct VtkhdfMeshManifest {
    /// Original coordinate space dimension (important for padded VTKHDF points).
    #[serde(default)]
    pub space_dimension: Option<usize>,
    /// Resolved file timeline.
    #[serde(default)]
    pub timeline: Vec<TimePoint>,
    /// Group conversions, keyed by original group name.
    #[serde(default)]
    pub groups: BTreeMap<String, VtkhdfGroupRecord>,
    /// Field metadata, keyed by base field name.
    #[serde(default)]
    pub fields: BTreeMap<String, VtkhdfFieldRecord>,
}

/// Field metadata recorded for automatic read-time inversion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VtkhdfFieldRecord {
    /// Field support.
    pub support: SupportRecord,
    /// Whether the stored field is a time series.
    pub is_series: bool,
    /// Original steps and their resolved timeline index.
    pub steps: Vec<StepRecord>,
    /// Original trailing shape of the field values (after the first axis).
    #[serde(default)]
    pub trailing_shape: Vec<usize>,
}

/// Write-time conversion record for one VTKHDF group.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum VtkhdfGroupRecord {
    /// Cell mask field.
    CellMask {
        /// Standard CellData field name.
        field_name: String,
    },
}

/// Writes the manifest into the optional `/Mefikit` group.
pub(crate) fn write_manifest(file: &File, manifest: &VtkhdfManifest) -> Result<(), MefikitIOError> {
    let text = manifest.to_json()?;
    let group = file.create_group(VTKHDF_MANIFEST_GROUP)?;
    let bytes: Vec<u8> = text.bytes().collect();
    group
        .new_dataset::<u8>()
        .shape([bytes.len()])
        .create(MANIFEST_DATASET)?
        .write(&Array1::from(bytes))?;
    Ok(())
}

/// Reads the optional `/Mefikit` manifest.
pub(crate) fn read_manifest(file: &File) -> Result<Option<VtkhdfManifest>, MefikitIOError> {
    let Ok(group): Result<Group, _> = file.group(VTKHDF_MANIFEST_GROUP) else {
        return Ok(None);
    };
    let Ok(ds) = group.dataset(MANIFEST_DATASET) else {
        return Ok(None);
    };
    let bytes: Vec<u8> = ds.as_reader().read_1d::<u8>()?.to_vec();
    let text = String::from_utf8(bytes)
        .map_err(|e| MefikitIOError::MalformedFile(format!("manifest is not UTF-8: {e}")))?;
    VtkhdfManifest::from_json(&text).map(Some)
}
