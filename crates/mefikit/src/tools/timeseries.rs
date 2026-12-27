//! Time-series fields.
//!
//! A time series is a set of fields sharing a common `<base>` name, each step
//! stored as an ordinary field named `<base>_step_<n>_time_<t>`. [`FieldKey`]
//! turns those names into `(base, step, time)` triples and back. Because the
//! step is part of the name, timestamps can be changed freely and two steps may
//! share a time without ever colliding.

use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};

use ndarray as nd;

use crate::mesh::{Dimension, FieldBase, UMesh, UMeshBase};

/// The encoded name of one step of a time series field.
///
/// `parse` accepts both the `_step_` convention (used when emitting names) and
/// the historical `_iter_` convention, so existing data keeps working.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldKey {
    /// Base name shared by all the steps of the series.
    pub base: String,
    /// Step number; strictly increasing within a series.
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
    /// Step number of this step.
    pub step: u64,
    /// Time stamp of this step.
    pub time: f64,
    /// Optional substep/order label.
    pub substep: Option<u64>,
    /// Encoded field name holding the step's data.
    pub name: String,
}

/// Returns the step whose time is closest to `time`, prefering the lower step
/// number when two steps are equidistant.
pub fn nearest_step(steps: &[TimeStep], time: f64) -> Option<&TimeStep> {
    steps.iter().min_by(|a, b| {
        (a.time - time)
            .abs()
            .total_cmp(&(b.time - time).abs())
            .then_with(|| a.step.cmp(&b.step))
    })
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
            a.time
                .total_cmp(&b.time)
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

/// Validates a retiming operation against neighbouring steps.
pub fn validate_time_change(steps: &[TimeStep], step: u64, time: f64) -> Result<(), String> {
    if !time.is_finite() {
        return Err("time must be finite".to_string());
    }
    let Some(index) = steps.iter().position(|s| s.step == step) else {
        return Err(format!("no step {step}"));
    };
    if index > 0 && time < steps[index - 1].time {
        return Err(format!(
            "time {time} would decrease below previous time {}",
            steps[index - 1].time
        ));
    }
    if index + 1 < steps.len() && time > steps[index + 1].time {
        return Err(format!(
            "time {time} would increase above next time {}",
            steps[index + 1].time
        ));
    }
    Ok(())
}

impl UMesh {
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
        let existing = self.resolve_time_series(base, None);
        let dim = match existing {
            Some((existing_dim, _)) => {
                if let Some(requested) = dim
                    && requested != existing_dim
                {
                    return Err(format!(
                        "the time series '{base}' already exists on dimension {}: cannot add a step on dimension {}",
                        u8::from(existing_dim),
                        u8::from(requested)
                    ));
                }
                existing_dim
            }
            None => dim.or_else(|| self.topological_dimension()).ok_or_else(|| {
                format!(
                    "cannot infer a dimension for the new time series '{base}': the mesh has no elements"
                )
            })?,
        };
        let steps = self
            .resolve_time_series(base, Some(dim))
            .map(|(_, steps)| steps)
            .unwrap_or_default();
        match placement {
            TimeSeriesPlacement::Append => {
                if let Some(last) = steps.last()
                    && time < last.time
                {
                    return Err(format!(
                        "append requires a non-decreasing time: {time} < {}",
                        last.time
                    ));
                }
            }
            TimeSeriesPlacement::Prepend => {
                if let Some(first) = steps.first()
                    && time > first.time
                {
                    return Err(format!(
                        "prepend requires a non-increasing time relative to the first step: {time} > {}",
                        first.time
                    ));
                }
            }
            TimeSeriesPlacement::Insert => {}
        }
        let step = match step {
            Some(step) => {
                if steps.iter().any(|s| s.step == step && s.substep == substep) {
                    return Err(format!(
                        "a step with step={step} and substep={substep:?} already exists in time series '{base}'"
                    ));
                }
                step
            }
            None => match placement {
                TimeSeriesPlacement::Prepend => match steps.first() {
                    Some(first) if first.step > 0 => first.step - 1,
                    Some(_) => self.next_step(base, Some(dim)),
                    None => 0,
                },
                TimeSeriesPlacement::Append | TimeSeriesPlacement::Insert => {
                    self.next_step(base, Some(dim))
                }
            },
        };
        let key = FieldKey::new(base, step, time).with_substep(substep);
        let name = key.name();
        let collides = self
            .blocks()
            .any(|(et, block)| et.dimension() == dim && block.fields.contains_key(name.as_str()));
        if collides {
            return Err(format!("a field named '{name}' already exists"));
        }
        Ok((dim, key))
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
