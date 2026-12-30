//! Time-series fields.
//!
//! A time series is a set of fields sharing a common `<base>` name, each sample
//! stored as an ordinary field named
//! `<base>_step_<step>_time_<time>[_substep_<substep>]`. [`FieldKey`] turns
//! those names into `(base, step, time, substep)` keys and back.
//!
//! The three concepts stay distinct: `time` is the physical ordering axis
//! (finite and non-decreasing, equal timestamps allowed), `step`/`substep` are
//! sparse persistent identity labels that are never renumbered, and a dense
//! chronological index (`0..len`) is derived on demand. Because the identity is
//! part of the name, timestamps can be changed freely and two samples may share
//! a time without colliding.

use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};

use ndarray as nd;

use crate::mesh::{Dimension, FieldArcD, FieldBase, UMesh, UMeshBase};
use crate::tools::fieldexpr::{self, FieldExpr};

/// The encoded name of one step of a time series field.
///
/// `parse` accepts both the `_step_` convention (used when emitting names) and
/// the historical `_iter_` convention, so existing data keeps working.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldKey {
    /// Base name shared by all the steps of the series.
    pub base: String,
    /// Sparse persistent step label; unique together with `substep`.
    ///
    /// It is not a list position or a chronological rank.
    pub step: u64,
    /// Time stamp of the step, stored with Rust's shortest round-trip form.
    pub time: f64,
    /// Optional MED sub-iteration/order label; omitted when unused.
    pub substep: Option<u64>,
}

impl FieldKey {
    /// Creates a key for the given base, step and time.
    pub fn new(base: impl Into<String>, step: u64, time: f64) -> Self {
        Self {
            base: base.into(),
            step,
            time,
            substep: None,
        }
    }

    /// Adds or clears the optional substep label.
    pub fn with_substep(mut self, substep: Option<u64>) -> Self {
        self.substep = substep;
        self
    }

    /// Parses a field name into a key, or `None` when it is not a time-series
    /// step name.
    pub fn parse(name: &str) -> Option<Self> {
        let (base, rest) = LAST_MARKERS
            .iter()
            .filter_map(|&marker| name.rfind(marker).map(|idx| (idx, marker)))
            .max_by_key(|(idx, _)| *idx)
            .map(|(idx, marker)| (&name[..idx], &name[idx + marker.len()..]))?;
        if base.is_empty() {
            return None;
        }
        let (step, time, substep) = split_step_time(rest)?;
        Some(Self {
            base: base.to_owned(),
            step,
            time,
            substep,
        })
    }

    /// Encodes this key as a field name.
    pub fn name(&self) -> String {
        match self.substep {
            Some(substep) => format!(
                "{}_step_{}_time_{}_substep_{}",
                self.base, self.step, self.time, substep
            ),
            None => format!("{}_step_{}_time_{}", self.base, self.step, self.time),
        }
    }
}

/// Markers accepted when parsing step names; the emitted form is `_step_`.
const LAST_MARKERS: [&str; 2] = ["_step_", "_iter_"];

fn split_step_time(rest: &str) -> Option<(u64, f64, Option<u64>)> {
    let time_idx = rest.rfind("_time_")?;
    let step = rest[..time_idx].parse::<u64>().ok()?;
    let tail = &rest[time_idx + "_time_".len()..];
    let (time_str, substep) = match tail.rfind("_substep_") {
        Some(idx) => (
            &tail[..idx],
            Some(tail[idx + "_substep_".len()..].parse::<u64>().ok()?),
        ),
        None => (tail, None),
    };
    let time = time_str.parse::<f64>().ok()?;
    if !time.is_finite() {
        return None;
    }
    Some((step, time, substep))
}

impl Display for FieldKey {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Metadata derived from a stored field name.
///
/// For a time-series step, `base` is the series base and `step`/`time` are the
/// decoded step number and timestamp. For any other field, `base` is the field
/// name itself and `step`/`time` are `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldNameInfo {
    /// Series base for a time-series step, otherwise the field name itself.
    pub base: String,
    /// Step number when the name encodes a time-series step.
    pub step: Option<u64>,
    /// Time stamp when the name encodes a time-series step.
    pub time: Option<f64>,
    /// Optional substep label when the name encodes one.
    pub substep: Option<u64>,
}

impl FieldNameInfo {
    /// Derives metadata from a stored field name.
    pub fn from_name(name: &str) -> Self {
        match FieldKey::parse(name) {
            Some(key) => Self {
                base: key.base,
                step: Some(key.step),
                time: Some(key.time),
                substep: key.substep,
            },
            None => Self {
                base: name.to_owned(),
                step: None,
                time: None,
                substep: None,
            },
        }
    }
}

/// One step of a resolved time series.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeStep {
    /// Sparse persistent step label of this step.
    pub step: u64,
    /// Time stamp of this step.
    pub time: f64,
    /// Optional substep/order label.
    pub substep: Option<u64>,
    /// Encoded field name holding the step's data.
    pub name: String,
}

/// Outcome of looking up a step by its persistent `(step, substep)` identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepLookupError {
    /// No step matches the requested identity.
    NotFound,
    /// Several steps share the requested step label and no substep was given.
    Ambiguous,
}

/// Returns the chronological index of the step with the given persistent
/// `(step, substep)` identity.
///
/// When `substep` is `None`, a single step with that `step` label is accepted;
/// if several substeps share the label the lookup is ambiguous.
pub fn find_step_index(
    steps: &[TimeStep],
    step: u64,
    substep: Option<u64>,
) -> Result<usize, StepLookupError> {
    let mut matches = steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.step == step && substep.is_none_or(|sub| s.substep == Some(sub)));
    let Some((index, _)) = matches.next() else {
        return Err(StepLookupError::NotFound);
    };
    if matches.next().is_some() {
        return Err(StepLookupError::Ambiguous);
    }
    Ok(index)
}

/// Compares timestamps with signed zero normalized, matching [`TimePoint::same`].
pub(crate) fn time_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    let a = if a == 0.0 { 0.0 } else { a };
    let b = if b == 0.0 { 0.0 } else { b };
    a.total_cmp(&b)
}

/// Returns the step whose time is closest to `time`, preferring the lower
/// `(step, substep)` label when two steps are equidistant.
pub fn nearest_step(steps: &[TimeStep], time: f64) -> Result<&TimeStep, String> {
    if !time.is_finite() {
        return Err(format!("time {time} is not finite"));
    }
    steps
        .iter()
        .min_by(|a, b| {
            (a.time - time)
                .abs()
                .total_cmp(&(b.time - time).abs())
                .then_with(|| a.step.cmp(&b.step))
                .then_with(|| a.substep.cmp(&b.substep))
        })
        .ok_or_else(|| "time series has no steps".to_string())
}

/// Returns the trailing shape shared by every element block of `field`.
///
/// The first axis is the element axis; fields without an element axis are rejected.
pub fn field_trailing_shape<S>(field: &FieldBase<S, nd::IxDyn>) -> Result<Vec<usize>, String>
where
    S: nd::Data<Elem = f64>,
{
    let Some((first_type, first)) = field.0.iter().next() else {
        return Err("field has no element blocks".to_string());
    };
    if first.ndim() == 0 {
        return Err(format!("field block {first_type:?} has no element axis"));
    }
    let trailing = first.shape()[1..].to_vec();
    if let Some((element_type, array)) = field
        .0
        .iter()
        .find(|(_, array)| array.ndim() == 0 || array.shape()[1..] != trailing[..])
    {
        return Err(format!(
            "field blocks {first_type:?} and {element_type:?} have incompatible trailing shapes {:?} and {:?}",
            trailing,
            array.shape().get(1..).unwrap_or(&[])
        ));
    }
    Ok(trailing)
}

impl<N, C, F, G> UMeshBase<N, C, F, G>
where
    N: nd::Data<Elem = f64>,
    C: nd::Data<Elem = usize>,
    F: nd::Data<Elem = f64>,
    G: nd::Data<Elem = usize>,
{
    /// Returns the time-series bases stored on this mesh, with the dimension each
    /// one resolves to.
    pub fn time_series_bases(&self) -> Vec<(String, Dimension)> {
        let mut by_base: BTreeMap<String, u8> = BTreeMap::new();
        for (et, block) in self.blocks() {
            for name in block.fields.keys() {
                if let Some(key) = FieldKey::parse(name) {
                    let dim = u8::from(et.dimension());
                    by_base
                        .entry(key.base)
                        .and_modify(|d| *d = (*d).max(dim))
                        .or_insert(dim);
                }
            }
        }
        by_base
            .into_iter()
            .filter_map(|(base, dim)| {
                let dim = Dimension::try_from(dim).ok()?;
                if self.resolve_steps_at_dim(&base, dim).is_empty() {
                    return None;
                }
                Some((base, dim))
            })
            .collect()
    }

    /// Resolves the steps of a time series, or `None` when the base has no usable
    /// steps on the requested (or highest) dimension.
    pub fn resolve_time_series(
        &self,
        base: &str,
        dim: Option<Dimension>,
    ) -> Option<(Dimension, Vec<TimeStep>)> {
        let dim = match dim {
            Some(d) => d,
            None => self
                .time_series_bases()
                .into_iter()
                .find(|(b, _)| b == base)
                .map(|(_, d)| d)?,
        };
        let steps = self.resolve_steps_at_dim(base, dim);
        if steps.is_empty() {
            return None;
        }
        Some((dim, steps))
    }

    /// Returns the step number to use for the next step of a series (`max + 1`,
    /// or `0` when the series does not exist yet).
    pub fn next_step(&self, base: &str, dim: Option<Dimension>) -> u64 {
        self.resolve_time_series(base, dim)
            .map(|(_, steps)| steps.iter().map(|s| s.step).max().unwrap_or(0) + 1)
            .unwrap_or(0)
    }

    /// Renames a field at the given dimension, moving its data.
    ///
    /// Returns `None` when the old field does not exist.
    pub fn rename_field(
        &mut self,
        old_name: &str,
        new_name: &str,
        dim: Option<Dimension>,
    ) -> Option<FieldBase<F, nd::IxDyn>> {
        let field = self.remove_field(old_name, dim)?;
        self.update_field(new_name, field)
    }

    /// Validates that a new or updated time-series step `name` has the same trailing
    /// shape as all other steps of its series at `dim`.
    pub fn validate_time_series_step_shape(
        &self,
        name: &str,
        dim: Dimension,
        trailing_shape: &[usize],
    ) -> Result<(), String> {
        let Some(key) = FieldKey::parse(name) else {
            return Ok(());
        };
        let Some((_, steps)) = self.resolve_time_series(&key.base, Some(dim)) else {
            return Ok(());
        };
        for step in steps {
            if step.name == name {
                continue;
            }
            let Some(field) = self.field(&step.name, Some(dim)) else {
                continue;
            };
            let sibling_shape = field_trailing_shape(&field)?;
            if sibling_shape != trailing_shape {
                return Err(format!(
                    "step {name:?} has trailing shape {trailing_shape:?}, but step {:?} of time series {:?} has {sibling_shape:?}; all steps must share the same shape",
                    step.name, key.base
                ));
            }
        }
        Ok(())
    }

    /// Validates that a node-field step `name` has the same trailing shape as
    /// all other steps of its series on the node support.
    pub fn validate_node_time_series_step_shape(
        &self,
        name: &str,
        trailing_shape: &[usize],
    ) -> Result<(), String> {
        let Some(key) = FieldKey::parse(name) else {
            return Ok(());
        };
        let Some(block) = self.node_block() else {
            return Ok(());
        };
        for (other_name, other) in &block.fields {
            if other_name == name {
                continue;
            }
            let Some(other_key) = FieldKey::parse(other_name) else {
                continue;
            };
            if other_key.base != key.base {
                continue;
            }
            let other_shape = if other.ndim() == 0 {
                Vec::new()
            } else {
                other.shape()[1..].to_vec()
            };
            if other_shape != trailing_shape {
                return Err(format!(
                    "step {name:?} has trailing shape {trailing_shape:?}, but step {other_name:?} of time series {:?} has {other_shape:?}; all steps must share the same shape",
                    key.base
                ));
            }
        }
        Ok(())
    }

    /// Validates that every time-series field on this mesh has one consistent trailing
    /// shape across all of its steps.
    pub fn validate_time_series_shapes(&self) -> Result<(), String> {
        for (base, dim) in self.time_series_bases() {
            let Some((_, steps)) = self.resolve_time_series(&base, Some(dim)) else {
                continue;
            };
            let mut expected: Option<(Vec<usize>, String)> = None;
            for step in steps {
                let Some(field) = self.field(&step.name, Some(dim)) else {
                    continue;
                };
                let shape = field_trailing_shape(&field)?;
                match &expected {
                    None => expected = Some((shape, step.name)),
                    Some((expected_shape, reference)) if expected_shape != &shape => {
                        return Err(format!(
                            "step {:?} of time series {:?} has trailing shape {shape:?}, but step {reference:?} has {expected_shape:?}; all steps must share the same shape",
                            step.name, base
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        if let Some(block) = self.node_block() {
            let mut expected: BTreeMap<String, (Vec<usize>, String)> = BTreeMap::new();
            for (name, values) in &block.fields {
                let Some(key) = FieldKey::parse(name) else {
                    continue;
                };
                let shape = if values.ndim() == 0 {
                    Vec::new()
                } else {
                    values.shape()[1..].to_vec()
                };
                match expected.get(&key.base) {
                    None => {
                        expected.insert(key.base, (shape, name.clone()));
                    }
                    Some((expected_shape, reference)) if expected_shape != &shape => {
                        return Err(format!(
                            "step {name:?} of time series {:?} has trailing shape {shape:?}, but step {reference:?} has {expected_shape:?}; all steps must share the same shape",
                            key.base
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(())
    }

    fn resolve_steps_at_dim(&self, base: &str, dim: Dimension) -> Vec<TimeStep> {
        let mut found: BTreeMap<String, (u64, f64, Option<u64>)> = BTreeMap::new();
        for (et, block) in self.blocks() {
            if et.dimension() != dim {
                continue;
            }
            for name in block.fields.keys() {
                if let Some(key) = FieldKey::parse(name)
                    && key.base == base
                {
                    found.insert(name.clone(), (key.step, key.time, key.substep));
                }
            }
        }
        let mut steps = Vec::new();
        for (name, (step, time, substep)) in found {
            if self.field(&name, Some(dim)).is_none() {
                continue;
            }
            steps.push(TimeStep {
                step,
                time,
                substep,
                name,
            });
        }
        steps.sort_by(|a, b| {
            time_cmp(a.time, b.time)
                .then_with(|| a.step.cmp(&b.step))
                .then_with(|| a.substep.cmp(&b.substep))
        });
        steps
    }
}

/// Where a new time-series step should be placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeSeriesPlacement {
    /// After existing steps; requires a non-decreasing time.
    Append,
    /// Before existing steps; requires a time not greater than the first one.
    Prepend,
    /// Chronologically by time; equal timestamps are ordered after existing ones.
    Insert,
}

/// Validates a timestamp grid for series initialization (non-empty, finite,
/// non-decreasing).
pub fn validate_time_grid(times: &[f64]) -> Result<(), String> {
    if times.is_empty() {
        return Err("init requires at least one timestamp".to_string());
    }
    if let Some(&t) = times.iter().find(|t| !t.is_finite()) {
        return Err(format!("timestamp {t} is not finite"));
    }
    if times
        .windows(2)
        .any(|w| time_cmp(w[1], w[0]) == std::cmp::Ordering::Less)
    {
        return Err("init timestamps must be non-decreasing".to_string());
    }
    Ok(())
}

/// Validates a retiming operation against the neighbouring chronological steps.
pub fn validate_time_change(steps: &[TimeStep], index: usize, time: f64) -> Result<(), String> {
    if !time.is_finite() {
        return Err("time must be finite".to_string());
    }
    if index >= steps.len() {
        return Err(format!("step index {index} is out of range"));
    }
    if index > 0 && time_cmp(time, steps[index - 1].time) == std::cmp::Ordering::Less {
        return Err(format!(
            "time {time} would decrease below previous time {}",
            steps[index - 1].time
        ));
    }
    if index + 1 < steps.len()
        && time_cmp(time, steps[index + 1].time) == std::cmp::Ordering::Greater
    {
        return Err(format!(
            "time {time} would increase above next time {}",
            steps[index + 1].time
        ));
    }
    Ok(())
}

/// Parameters controlling step labels during [`UMesh::replace_time_series`].
#[derive(Clone, Copy, Debug)]
pub struct InitStepSpec<'a> {
    /// Optional explicit step labels, one per timestamp.
    pub steps: Option<&'a [u64]>,
    /// First consecutive step label when `steps` is `None`.
    pub start_step: u64,
    /// Optional substep label applied to every initialized step.
    pub substep: Option<u64>,
}

impl UMesh {
    /// Updates a cell field while enforcing the shared trailing shape of
    /// time-series steps. This is the core checked mutation path used by
    /// evaluators and bindings.
    pub fn try_update_field(
        &mut self,
        name: &str,
        field: FieldArcD,
    ) -> Result<Option<FieldArcD>, String> {
        if let Some(dim) = field.dimension() {
            let trailing_shape = field_trailing_shape(&field)?;
            self.validate_time_series_step_shape(name, dim, &trailing_shape)?;
        }
        Ok(self.update_field(name, field))
    }

    /// Sets a node field while enforcing the shared trailing shape of
    /// time-series steps.
    pub fn try_set_node_field(
        &mut self,
        name: &str,
        values: nd::ArcArrayD<f64>,
    ) -> Result<(), String> {
        if values.ndim() > 0 {
            let trailing_shape = values.shape()[1..].to_vec();
            self.validate_node_time_series_step_shape(name, &trailing_shape)?;
        }
        self.set_node_field(name, values)
    }

    /// Renames a node field while enforcing the shared trailing shape of
    /// time-series steps.
    pub fn try_rename_node_field(&mut self, old_name: &str, new_name: &str) -> Result<(), String> {
        let trailing_shape = {
            let field = self
                .node_field(old_name)
                .ok_or_else(|| format!("no node field named '{old_name}' available"))?;
            if field.values.ndim() == 0 {
                Vec::new()
            } else {
                field.values.shape()[1..].to_vec()
            }
        };
        self.validate_node_time_series_step_shape(new_name, &trailing_shape)?;
        self.rename_node_field(old_name, new_name)
    }

    /// Copies a node field from another mesh while enforcing the shared
    /// trailing shape of time-series steps.
    pub fn try_copy_node_field_from(
        &mut self,
        name: &str,
        source: &UMesh,
        source_name: &str,
    ) -> Result<(), String> {
        let trailing_shape = {
            let field = source
                .node_field(source_name)
                .ok_or_else(|| format!("no node field named '{source_name}' available"))?;
            if field.values.ndim() == 0 {
                Vec::new()
            } else {
                field.values.shape()[1..].to_vec()
            }
        };
        self.validate_node_time_series_step_shape(name, &trailing_shape)?;
        self.copy_node_field_from(name, source, source_name)
    }

    /// Resolves the dimension of an existing time series, or validates/returns
    /// the requested/default dimension for a new one.
    pub fn time_series_dim(&self, base: &str, dim: Option<Dimension>) -> Result<Dimension, String> {
        if base.is_empty() {
            return Err("time series base name must not be empty".to_string());
        }
        if let Some((existing, _)) = self.resolve_time_series(base, None) {
            if let Some(requested) = dim
                && requested != existing
            {
                return Err(format!(
                    "the time series '{base}' already exists on dimension {}: cannot add a step on dimension {}",
                    u8::from(existing),
                    u8::from(requested)
                ));
            }
            return Ok(existing);
        }
        dim.or_else(|| self.topological_dimension()).ok_or_else(|| {
            format!(
                "cannot infer a dimension for the new time series '{base}': the mesh has no elements"
            )
        })
    }

    /// Replaces the whole time series `base` with pre-evaluated values at
    /// `times`, using consecutive step labels starting at `start_step`.
    pub fn replace_time_series(
        &mut self,
        base: &str,
        dim: Option<Dimension>,
        times: &[f64],
        step_spec: InitStepSpec<'_>,
        values: Vec<FieldArcD>,
    ) -> Result<Dimension, String> {
        validate_time_grid(times)?;
        if values.len() != times.len() {
            return Err("init received a different number of values and timestamps".to_string());
        }
        if let Some(steps) = step_spec.steps
            && steps.len() != times.len()
        {
            return Err(
                "init received a different number of step labels and timestamps".to_string(),
            );
        }
        let dim = self.time_series_dim(base, dim)?;
        let old_steps = self
            .resolve_time_series(base, Some(dim))
            .map(|(_, steps)| steps)
            .unwrap_or_default();
        let old_names: std::collections::BTreeSet<String> =
            old_steps.iter().map(|s| s.name.clone()).collect();
        let mut seen_keys: std::collections::BTreeSet<(u64, Option<u64>)> =
            std::collections::BTreeSet::new();
        let mut expected_shape: Option<Vec<usize>> = None;
        let mut new_fields = Vec::with_capacity(times.len());
        for (i, (&time, value)) in times.iter().zip(values).enumerate() {
            let shape = field_trailing_shape(&value)?;
            if let Some(expected) = &expected_shape {
                if expected != &shape {
                    return Err(format!(
                        "init values at time {time} have trailing shape {shape:?}, but earlier values have {expected:?}; all steps must share the same shape"
                    ));
                }
            } else {
                expected_shape = Some(shape);
            }
            let substep = step_spec.substep;
            let step = match step_spec.steps {
                Some(steps) => steps[i],
                None => step_spec
                    .start_step
                    .checked_add(i as u64)
                    .ok_or_else(|| "step number overflow in init".to_string())?,
            };
            if !seen_keys.insert((step, substep)) {
                return Err(format!(
                    "duplicate step/substep identity ({step}, {substep:?}) in init"
                ));
            }
            let name = FieldKey::new(base, step, time).with_substep(substep).name();
            if value.dimension() != Some(dim) {
                return Err(format!(
                    "init value at time {time} targets dimension {:?}, expected {}",
                    value.dimension().map(u8::from),
                    u8::from(dim)
                ));
            }
            if self.blocks().any(|(et, block)| {
                et.dimension() == dim
                    && block.fields.contains_key(&name)
                    && !old_names.contains(&name)
            }) {
                return Err(format!("a field named '{name}' already exists"));
            }
            if new_fields
                .iter()
                .any(|(existing, _): &(String, FieldArcD)| existing == &name)
            {
                return Err(format!("duplicate field name '{name}' in init"));
            }
            new_fields.push((name, value));
        }
        for name in old_names {
            self.remove_field(&name, Some(dim));
        }
        for (name, value) in new_fields {
            self.update_field(&name, value);
        }
        Ok(dim)
    }

    /// Plans a new time-series step key without mutating the mesh.
    pub fn plan_time_series_step(
        &self,
        base: &str,
        dim: Option<Dimension>,
        time: f64,
        placement: TimeSeriesPlacement,
        step: Option<u64>,
        substep: Option<u64>,
    ) -> Result<(Dimension, FieldKey), String> {
        if !time.is_finite() {
            return Err("time must be finite".to_string());
        }
        let dim = self.time_series_dim(base, dim)?;
        let steps = self
            .resolve_time_series(base, Some(dim))
            .map(|(_, steps)| steps)
            .unwrap_or_default();
        match placement {
            TimeSeriesPlacement::Append => {
                if let Some(last) = steps.last()
                    && time_cmp(time, last.time) == std::cmp::Ordering::Less
                {
                    return Err(format!(
                        "append requires a non-decreasing time: {time} < {}",
                        last.time
                    ));
                }
            }
            TimeSeriesPlacement::Prepend => {
                if let Some(first) = steps.first()
                    && time_cmp(time, first.time) == std::cmp::Ordering::Greater
                {
                    return Err(format!(
                        "prepend requires a non-increasing time relative to the first step: {time} > {}",
                        first.time
                    ));
                }
            }
            TimeSeriesPlacement::Insert => {}
        }
        if let Some(step) = step {
            if steps.iter().any(|s| s.step == step && s.substep == substep) {
                return Err(format!(
                    "a step with step={step} and substep={substep:?} already exists in time series '{base}'"
                ));
            }
            let compare_to = |other: &TimeStep| {
                time_cmp(time, other.time)
                    .then_with(|| step.cmp(&other.step))
                    .then_with(|| substep.cmp(&other.substep))
            };
            match placement {
                TimeSeriesPlacement::Append => {
                    if let Some(last) = steps.last()
                        && compare_to(last) != std::cmp::Ordering::Greater
                    {
                        return Err(format!(
                            "append with step={step} and substep={substep:?} at time {time} would sort before existing step {}",
                            last.step
                        ));
                    }
                }
                TimeSeriesPlacement::Prepend => {
                    if let Some(first) = steps.first()
                        && compare_to(first) != std::cmp::Ordering::Less
                    {
                        return Err(format!(
                            "prepend with step={step} and substep={substep:?} at time {time} would sort after existing step {}",
                            first.step
                        ));
                    }
                }
                TimeSeriesPlacement::Insert => {
                    if let Some(last_equal_time) = steps
                        .iter()
                        .filter(|other| time_cmp(time, other.time) == std::cmp::Ordering::Equal)
                        .max_by(|left, right| {
                            left.step
                                .cmp(&right.step)
                                .then_with(|| left.substep.cmp(&right.substep))
                        })
                        && compare_to(last_equal_time) != std::cmp::Ordering::Greater
                    {
                        return Err(format!(
                            "insert with step={step} and substep={substep:?} at time {time} must sort after existing equal-time step {}",
                            last_equal_time.step
                        ));
                    }
                }
            }
            let key = FieldKey::new(base, step, time).with_substep(substep);
            let name = key.name();
            if self.blocks().any(|(et, block)| {
                et.dimension() == dim && block.fields.contains_key(name.as_str())
            }) {
                return Err(format!("a field named '{name}' already exists"));
            }
            return Ok((dim, key));
        }
        let equal_time_prepend = placement == TimeSeriesPlacement::Prepend
            && steps
                .first()
                .is_some_and(|first| time_cmp(time, first.time) == std::cmp::Ordering::Equal);
        if equal_time_prepend {
            let first_step = steps.first().expect("checked above").step;
            let Some(mut candidate) = first_step.checked_sub(1) else {
                return Err(format!(
                    "cannot prepend at time {time}: no free step label before existing step {first_step}; \
                     pass an explicit step or use append/insert"
                ));
            };
            loop {
                let key = FieldKey::new(base, candidate, time).with_substep(substep);
                let name = key.name();
                let used = steps
                    .iter()
                    .any(|s| s.step == candidate && s.substep == substep);
                let collides = self.blocks().any(|(et, block)| {
                    et.dimension() == dim && block.fields.contains_key(name.as_str())
                });
                if !used && !collides {
                    return Ok((dim, key));
                }
                let Some(previous) = candidate.checked_sub(1) else {
                    return Err(format!(
                        "cannot prepend at time {time}: no free step label before existing step {first_step}; \
                         pass an explicit step or use append/insert"
                    ));
                };
                candidate = previous;
            }
        }
        let mut step = self.next_step(base, Some(dim));
        loop {
            let key = FieldKey::new(base, step, time).with_substep(substep);
            let name = key.name();
            let used = steps.iter().any(|s| s.step == step && s.substep == substep);
            let collides = self.blocks().any(|(et, block)| {
                et.dimension() == dim && block.fields.contains_key(name.as_str())
            });
            if !used && !collides {
                return Ok((dim, key));
            }
            step = step
                .checked_add(1)
                .ok_or_else(|| "step number overflow while allocating a new step".to_string())?;
        }
    }

    /// Copies the steps of `base` whose time lies in `[start, end]` into a new
    /// series called `target`, preserving step labels and substeps.
    pub fn slice_time_series(
        &mut self,
        base: &str,
        target: &str,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<Dimension, String> {
        if start.is_some_and(|v| !v.is_finite()) || end.is_some_and(|v| !v.is_finite()) {
            return Err("slice bounds must be finite".to_string());
        }
        if let (Some(s), Some(e)) = (start, end)
            && s > e
        {
            return Err(format!("slice start {s} is greater than end {e}"));
        }
        if target.is_empty() {
            return Err("slice target name must not be empty".to_string());
        }
        if base == target {
            return Err("slice target must differ from the source series".to_string());
        }
        if self.resolve_time_series(target, None).is_some()
            || self
                .blocks()
                .any(|(_, block)| block.fields.contains_key(target))
        {
            return Err(format!("target name '{target}' already exists"));
        }
        let (dim, steps) = self
            .resolve_time_series(base, None)
            .ok_or_else(|| format!("no time series named '{base}'"))?;
        let selected: Vec<TimeStep> = steps
            .into_iter()
            .filter(|s| start.is_none_or(|v| s.time >= v) && end.is_none_or(|v| s.time <= v))
            .collect();
        if selected.is_empty() {
            return Err("slice selects no steps".to_string());
        }
        let mut copies = Vec::with_capacity(selected.len());
        for step in &selected {
            let field = self
                .field(&step.name, Some(dim))
                .ok_or_else(|| format!("missing field '{}'", step.name))?;
            let name = FieldKey::new(target, step.step, step.time)
                .with_substep(step.substep)
                .name();
            if self
                .blocks()
                .any(|(et, block)| et.dimension() == dim && block.fields.contains_key(&name))
            {
                return Err(format!("a field named '{name}' already exists"));
            }
            copies.push((name, field.to_owned().into_shared()));
        }
        for (name, field) in copies {
            self.update_field(&name, field);
        }
        Ok(dim)
    }
}

/// Supported temporal interpolation methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpolationMethod {
    /// Piecewise linear interpolation.
    Linear,
    /// Nearest sample, ties resolved by the lower step/substep.
    Nearest,
    /// Last sample at or before the requested time.
    Previous,
}

impl InterpolationMethod {
    /// Parses a method name.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "linear" => Ok(Self::Linear),
            "nearest" => Ok(Self::Nearest),
            "previous" => Ok(Self::Previous),
            other => Err(format!(
                "unknown interpolation method {other:?}; expected 'linear', 'nearest' or 'previous'"
            )),
        }
    }
}

/// How to handle times outside the stored series range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrapolation {
    /// Reject out-of-range queries.
    Error,
    /// Use the first/last sample.
    Clamp,
}

impl Extrapolation {
    /// Parses an extrapolation policy name.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "error" => Ok(Self::Error),
            "clamp" => Ok(Self::Clamp),
            other => Err(format!(
                "unknown extrapolation policy {other:?}; expected 'error' or 'clamp'"
            )),
        }
    }
}

/// One source step with its scalar weight in a temporal linear combination.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedStep {
    /// Step label.
    pub step: u64,
    /// Timestamp.
    pub time: f64,
    /// Optional substep label.
    pub substep: Option<u64>,
    /// Stored field name.
    pub name: String,
    /// Weight of this step.
    pub weight: f64,
}

fn ordered_steps(steps: &[TimeStep]) -> Vec<&TimeStep> {
    let mut ordered: Vec<&TimeStep> = steps.iter().collect();
    ordered.sort_by(|a, b| {
        time_cmp(a.time, b.time)
            .then_with(|| a.step.cmp(&b.step))
            .then_with(|| a.substep.cmp(&b.substep))
    });
    ordered
}

fn weighted(step: &TimeStep, weight: f64) -> WeightedStep {
    WeightedStep {
        step: step.step,
        time: step.time,
        substep: step.substep,
        name: step.name.clone(),
        weight,
    }
}

/// Computes the weights of a temporal interpolation at `time`.
pub fn interpolation_weights(
    steps: &[TimeStep],
    time: f64,
    method: InterpolationMethod,
    extrapolate: Extrapolation,
) -> Result<Vec<WeightedStep>, String> {
    if !time.is_finite() {
        return Err("time must be finite".to_string());
    }
    let ordered = ordered_steps(steps);
    let Some(first) = ordered.first() else {
        return Err("time series has no steps".to_string());
    };
    let last = ordered.last().expect("non-empty");
    let min_time = first.time;
    let max_time = last.time;
    if time < min_time || time > max_time {
        return match extrapolate {
            Extrapolation::Error => Err(format!(
                "time {time} is outside the series range [{min_time}, {max_time}]"
            )),
            Extrapolation::Clamp => Ok(vec![weighted(
                if time < min_time { first } else { last },
                1.0,
            )]),
        };
    }
    match method {
        InterpolationMethod::Linear => {
            let idx = ordered.partition_point(|s| s.time < time);
            if idx < ordered.len() && ordered[idx].time == time {
                let equal: Vec<&TimeStep> =
                    ordered.iter().copied().filter(|s| s.time == time).collect();
                if equal.len() > 1 {
                    return Err(format!(
                        "time {time} has multiple steps; select one explicitly with at()"
                    ));
                }
                return Ok(vec![weighted(equal[0], 1.0)]);
            }
            if idx == 0 || idx == ordered.len() {
                return Err(format!("time {time} is outside the series range"));
            }
            let left = ordered[idx - 1];
            let right = ordered[idx];
            let dt = right.time - left.time;
            if dt <= 0.0 {
                return Err(format!("cannot interpolate at repeated time {time}"));
            }
            let alpha = (time - left.time) / dt;
            let mut result = vec![weighted(left, 1.0 - alpha), weighted(right, alpha)];
            result.retain(|w| w.weight != 0.0);
            Ok(result)
        }
        InterpolationMethod::Previous => {
            let idx = ordered.partition_point(|s| s.time <= time);
            if idx == 0 {
                return match extrapolate {
                    Extrapolation::Error => Err(format!(
                        "time {time} is before the first step time {min_time}"
                    )),
                    Extrapolation::Clamp => Ok(vec![weighted(first, 1.0)]),
                };
            }
            Ok(vec![weighted(ordered[idx - 1], 1.0)])
        }
        InterpolationMethod::Nearest => {
            let best = ordered
                .iter()
                .copied()
                .min_by(|a, b| {
                    (a.time - time)
                        .abs()
                        .total_cmp(&(b.time - time).abs())
                        .then_with(|| a.step.cmp(&b.step))
                        .then_with(|| a.substep.cmp(&b.substep))
                })
                .expect("non-empty");
            Ok(vec![weighted(best, 1.0)])
        }
    }
}

fn integration_bounds(
    ordered: &[&TimeStep],
    start: Option<f64>,
    end: Option<f64>,
) -> Result<(f64, f64), String> {
    let Some(first) = ordered.first() else {
        return Err("time series has no steps".to_string());
    };
    let last = ordered.last().expect("non-empty");
    let start = start.unwrap_or(first.time);
    let end = end.unwrap_or(last.time);
    if !start.is_finite() || !end.is_finite() {
        return Err("integration bounds must be finite".to_string());
    }
    if start > end {
        return Err(format!(
            "integration start {start} is greater than end {end}"
        ));
    }
    if start == end {
        return Err("integration interval has zero duration".to_string());
    }
    if start < first.time || end > last.time {
        return Err(format!(
            "integration bounds [{start}, {end}] are outside the series range [{}, {}]",
            first.time, last.time
        ));
    }
    if first.time == last.time {
        return Err("cannot integrate a time series with a single timestamp".to_string());
    }
    Ok((start, end))
}

/// Computes the weights of the exact integral of the piecewise-linear series over
/// `[start, end]`. Equal consecutive timestamps create zero-duration jumps and
/// therefore do not contribute to the integral.
pub fn integral_weights(
    steps: &[TimeStep],
    start: Option<f64>,
    end: Option<f64>,
) -> Result<Vec<WeightedStep>, String> {
    let ordered = ordered_steps(steps);
    let (start, end) = integration_bounds(&ordered, start, end)?;
    let mut accumulated: BTreeMap<String, (TimeStep, f64)> = BTreeMap::new();
    for pair in ordered.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let t0 = a.time;
        let t1 = b.time;
        if t1 <= t0 {
            continue;
        }
        let lo = t0.max(start);
        let hi = t1.min(end);
        if lo >= hi {
            continue;
        }
        let dt = t1 - t0;
        let f0 = (lo - t0) / dt;
        let f1 = (hi - t0) / dt;
        let half = 0.5 * (hi - lo);
        let wa = half * ((1.0 - f0) + (1.0 - f1));
        let wb = half * (f0 + f1);
        accumulated
            .entry(a.name.clone())
            .and_modify(|(_, w)| *w += wa)
            .or_insert_with(|| (a.clone(), wa));
        accumulated
            .entry(b.name.clone())
            .and_modify(|(_, w)| *w += wb)
            .or_insert_with(|| (b.clone(), wb));
    }
    let mut result: Vec<WeightedStep> = accumulated
        .into_values()
        .filter(|(_, w)| *w != 0.0)
        .map(|(step, weight)| WeightedStep {
            step: step.step,
            time: step.time,
            substep: step.substep,
            name: step.name,
            weight,
        })
        .collect();
    result.sort_by(|a, b| {
        time_cmp(a.time, b.time)
            .then_with(|| a.step.cmp(&b.step))
            .then_with(|| a.substep.cmp(&b.substep))
    });
    Ok(result)
}

fn linear_combination(weights: &[WeightedStep], scale: f64) -> FieldExpr {
    let mut expr: Option<FieldExpr> = None;
    for w in weights {
        let weight = w.weight * scale;
        if weight == 0.0 {
            continue;
        }
        let term = fieldexpr::arr(nd::arr0(weight)) * fieldexpr::field(&w.name);
        expr = Some(match expr {
            Some(existing) => existing + term,
            None => term,
        });
    }
    expr.unwrap_or_else(|| fieldexpr::arr(nd::arr0(0.0)))
}

impl UMesh {
    /// Builds a lazy field expression interpolating the series at `time`.
    pub fn time_series_interpolate_expr(
        &self,
        base: &str,
        time: f64,
        method: InterpolationMethod,
        extrapolate: Extrapolation,
    ) -> Result<FieldExpr, String> {
        let (_, steps) = self
            .resolve_time_series(base, None)
            .ok_or_else(|| format!("no time series named '{base}'"))?;
        let weights = interpolation_weights(&steps, time, method, extrapolate)?;
        Ok(linear_combination(&weights, 1.0))
    }

    /// Builds a lazy field expression integrating the series over `[start, end]`.
    pub fn time_series_integral_expr(
        &self,
        base: &str,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<FieldExpr, String> {
        let (_, steps) = self
            .resolve_time_series(base, None)
            .ok_or_else(|| format!("no time series named '{base}'"))?;
        let weights = integral_weights(&steps, start, end)?;
        Ok(linear_combination(&weights, 1.0))
    }

    /// Builds a lazy field expression for the time average over `[start, end]`.
    pub fn time_series_mean_expr(
        &self,
        base: &str,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<FieldExpr, String> {
        let (_, steps) = self
            .resolve_time_series(base, None)
            .ok_or_else(|| format!("no time series named '{base}'"))?;
        let ordered = ordered_steps(&steps);
        let (start, end) = integration_bounds(&ordered, start, end)?;
        let weights = integral_weights(&steps, Some(start), Some(end))?;
        Ok(linear_combination(&weights, 1.0 / (end - start)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{ElementType, FieldArcD};
    use crate::mesh_examples as me;
    use std::collections::BTreeMap;

    #[test]
    fn parse_roundtrip() {
        let key = FieldKey::new("T", 2, 0.25);
        assert_eq!(key.name(), "T_step_2_time_0.25");
        let parsed = FieldKey::parse(&key.name()).unwrap();
        assert_eq!(parsed, key);
    }

    #[test]
    fn parse_substep_roundtrip() {
        let key = FieldKey::new("T", 2, 0.25).with_substep(Some(3));
        assert_eq!(key.name(), "T_step_2_time_0.25_substep_3");
        let parsed = FieldKey::parse(&key.name()).unwrap();
        assert_eq!(parsed, key);

        let key = FieldKey::new("T", 2, 0.25).with_substep(Some(0));
        assert_eq!(key.name(), "T_step_2_time_0.25_substep_0");
        assert_eq!(FieldKey::parse(&key.name()).unwrap(), key);
    }

    #[test]
    fn parse_legacy_iter_convention() {
        let key = FieldKey::parse("temperature_iter_3_time_0.01").unwrap();
        assert_eq!(key.base, "temperature");
        assert_eq!(key.step, 3);
        assert_eq!(key.time, 0.01);
    }

    #[test]
    fn parse_rejects_plain_fields() {
        assert!(FieldKey::parse("T").is_none());
        assert!(FieldKey::parse("T_step_2").is_none());
        assert!(FieldKey::parse("T_iter_x_time_y").is_none());
        assert!(FieldKey::parse("T_step_x_time_y").is_none());
    }

    #[test]
    fn parse_base_with_underscores() {
        let name = "heat_flux_step_0_time_0.1";
        assert_eq!(FieldKey::parse(name).unwrap().base, "heat_flux");
        assert_eq!(FieldKey::new("heat_flux", 0, 0.1).name(), name);
    }

    #[test]
    fn field_name_info_for_plain_fields_uses_the_name_as_base() {
        for name in ["temperature", "heat_flux", "T_step_2", "T_step_x_time_y"] {
            assert_eq!(
                FieldNameInfo::from_name(name),
                FieldNameInfo {
                    base: name.to_owned(),
                    step: None,
                    time: None,
                    substep: None,
                }
            );
        }
    }

    #[test]
    fn field_name_info_for_series_steps() {
        let info = FieldNameInfo::from_name("heat_flux_step_2_time_0.25");
        assert_eq!(info.base, "heat_flux");
        assert_eq!(info.step, Some(2));
        assert_eq!(info.time, Some(0.25));

        let legacy = FieldNameInfo::from_name("T_iter_3_time_0.01");
        assert_eq!(legacy.base, "T");
        assert_eq!(legacy.step, Some(3));
        assert_eq!(legacy.time, Some(0.01));
    }

    #[test]
    fn field_name_info_time_roundtrips() {
        for time in [0.0, 1.0 / 3.0, -1e-5, 1.5] {
            let name = FieldKey::new("T", 7, time).name();
            let info = FieldNameInfo::from_name(&name);
            assert_eq!(info.step, Some(7));
            assert_eq!(info.time, Some(time));
        }
    }

    fn ts_steps() -> Vec<TimeStep> {
        vec![
            TimeStep {
                step: 0,
                time: 0.0,
                substep: None,
                name: "T_step_0_time_0".into(),
            },
            TimeStep {
                step: 1,
                time: 1.0,
                substep: None,
                name: "T_step_1_time_1".into(),
            },
        ]
    }

    #[test]
    fn interpolation_weights_basic_methods() {
        let steps = ts_steps();
        let w = interpolation_weights(
            &steps,
            0.25,
            InterpolationMethod::Linear,
            Extrapolation::Error,
        )
        .unwrap();
        assert_eq!(w.len(), 2);
        assert!((w[0].weight - 0.75).abs() < 1e-12);
        assert!((w[1].weight - 0.25).abs() < 1e-12);

        let exact = interpolation_weights(
            &steps,
            1.0,
            InterpolationMethod::Linear,
            Extrapolation::Error,
        )
        .unwrap();
        assert_eq!(exact.len(), 1);
        assert_eq!(exact[0].name, "T_step_1_time_1");

        let prev = interpolation_weights(
            &steps,
            0.75,
            InterpolationMethod::Previous,
            Extrapolation::Error,
        )
        .unwrap();
        assert_eq!(prev[0].step, 0);
        let nearest = interpolation_weights(
            &steps,
            0.5,
            InterpolationMethod::Nearest,
            Extrapolation::Error,
        )
        .unwrap();
        assert_eq!(nearest[0].step, 0);

        assert!(
            interpolation_weights(
                &steps,
                2.0,
                InterpolationMethod::Linear,
                Extrapolation::Error
            )
            .is_err()
        );
        let clamp = interpolation_weights(
            &steps,
            2.0,
            InterpolationMethod::Linear,
            Extrapolation::Clamp,
        )
        .unwrap();
        assert_eq!(clamp[0].step, 1);
    }

    #[test]
    fn interpolation_rejects_ambiguous_duplicate_time() {
        let mut steps = ts_steps();
        steps.push(TimeStep {
            step: 2,
            time: 1.0,
            substep: Some(2),
            name: "T_step_1_time_1_substep_2".into(),
        });
        assert!(
            interpolation_weights(
                &steps,
                1.0,
                InterpolationMethod::Linear,
                Extrapolation::Error
            )
            .is_err()
        );
    }

    #[test]
    fn integral_weights_integrate_linear_field() {
        let steps = vec![
            TimeStep {
                step: 0,
                time: 0.0,
                substep: None,
                name: "a".into(),
            },
            TimeStep {
                step: 1,
                time: 1.0,
                substep: None,
                name: "b".into(),
            },
            TimeStep {
                step: 2,
                time: 2.0,
                substep: None,
                name: "c".into(),
            },
        ];
        let values = |w: &[WeightedStep]| -> f64 {
            w.iter()
                .map(|s| {
                    let v = match s.name.as_str() {
                        "a" => 2.0,
                        "b" => 4.0,
                        "c" => 6.0,
                        _ => unreachable!(),
                    };
                    s.weight * v
                })
                .sum()
        };
        assert!((values(&integral_weights(&steps, None, None).unwrap()) - 8.0).abs() < 1e-12);
        assert!(
            (values(&integral_weights(&steps, Some(0.5), Some(1.5)).unwrap()) - 4.0).abs() < 1e-12
        );
        assert!(integral_weights(&steps, Some(0.0), Some(0.0)).is_err());
        assert!(integral_weights(&steps, Some(0.0), Some(3.0)).is_err());
    }

    #[test]
    fn integral_weights_ignore_zero_duration_segments() {
        let steps = vec![
            TimeStep {
                step: 0,
                time: 0.0,
                substep: None,
                name: "a".into(),
            },
            TimeStep {
                step: 1,
                time: 0.0,
                substep: Some(1),
                name: "a_dup".into(),
            },
            TimeStep {
                step: 2,
                time: 1.0,
                substep: None,
                name: "b".into(),
            },
        ];
        let weights = integral_weights(&steps, None, None).unwrap();
        let total: f64 = weights.iter().map(|w| w.weight).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn nearest_prefers_the_lower_step_on_ties() {
        let steps = vec![
            TimeStep {
                step: 0,
                time: 0.0,
                substep: None,
                name: "a".into(),
            },
            TimeStep {
                step: 1,
                time: 0.5,
                substep: None,
                name: "b".into(),
            },
            TimeStep {
                step: 2,
                time: 0.25,
                substep: None,
                name: "c".into(),
            },
        ];
        assert_eq!(nearest_step(&steps, 0.26).unwrap().step, 2);
        let steps = vec![
            TimeStep {
                step: 1,
                time: 0.5,
                substep: None,
                name: "b".into(),
            },
            TimeStep {
                step: 3,
                time: 0.4,
                substep: None,
                name: "d".into(),
            },
        ];
        assert_eq!(nearest_step(&steps, 0.45).unwrap().step, 1);
    }

    #[test]
    fn validate_time_series_shapes_checks_node_series() {
        let mut mesh = me::make_mesh_2d_quad();
        let n = mesh.used_nodes().len();
        mesh.set_node_field(
            "N_step_0_time_0",
            nd::Array1::from_elem(n, 1.0).into_dyn().into_shared(),
        )
        .unwrap();
        mesh.set_node_field(
            "N_step_1_time_1",
            nd::Array2::from_elem((n, 2), 2.0).into_dyn().into_shared(),
        )
        .unwrap();
        assert!(mesh.validate_time_series_shapes().is_err());
    }

    #[test]
    fn lookup_step_by_label_and_substep() {
        let steps = vec![
            TimeStep {
                step: 10,
                time: 0.0,
                substep: Some(1),
                name: "a".into(),
            },
            TimeStep {
                step: 10,
                time: 0.5,
                substep: Some(2),
                name: "b".into(),
            },
            TimeStep {
                step: 20,
                time: 1.0,
                substep: None,
                name: "c".into(),
            },
        ];
        assert_eq!(find_step_index(&steps, 20, None), Ok(2));
        assert_eq!(find_step_index(&steps, 10, Some(2)), Ok(1));
        assert_eq!(
            find_step_index(&steps, 10, None),
            Err(StepLookupError::Ambiguous)
        );
        assert_eq!(
            find_step_index(&steps, 10, Some(3)),
            Err(StepLookupError::NotFound)
        );
    }

    #[test]
    fn mesh_series_resolution() {
        let mut mesh = me::make_imesh_2d(2);
        let zeros = nd::ArrayD::<f64>::zeros(nd::IxDyn(&[4, 1]));
        let field = FieldArcD::new(BTreeMap::from([(ElementType::QUAD4, zeros.to_shared())]));
        mesh.update_field("T_step_0_time_0", field.clone());
        mesh.update_field("T_step_1_time_0.5", field);

        assert_eq!(
            mesh.time_series_bases(),
            vec![("T".to_owned(), Dimension::D2)]
        );
        let (dim, steps) = mesh.resolve_time_series("T", None).unwrap();
        assert_eq!(dim, Dimension::D2);
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].step, 0);
        assert_eq!(steps[0].time, 0.0);
        assert_eq!(steps[1].step, 1);
        assert_eq!(mesh.next_step("T", None), 2);
    }
}
