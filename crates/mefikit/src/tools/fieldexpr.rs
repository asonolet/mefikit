//! Field expression system for computing derived fields.
//!
//! Provides a domain-specific language for building and evaluating
//! field expressions using mathematical operations.

use ndarray::{self as nd};
use smallvec::SmallVec;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::{Add, Div, Mul, Sub},
    sync::Arc,
};

use super::centroids::{centroids, x_center, y_center, z_center};
use super::measure::measure;
use super::normals::{normals, nx as normal_x, ny as normal_y, nz as normal_z};
use crate::mesh::{
    Dimension, ElementType, FieldArcD, FieldCowD, FieldOwnedD, UMesh, UMeshBase, UMeshView,
};
use crate::tools::gradient::{Gradient, GradientOperator};
use crate::tools::transfer::{FieldNature, Transfer, TransferOperator};

/// Evaluates a field expression on the source mesh, inferring the source dimension.
pub(crate) fn eval_source(source_mesh: &UMesh, source: FieldExpr) -> Result<FieldOwnedD, String> {
    let src_view = source_mesh.view();
    source
        .evaluate(&src_view, None)
        .map(|field| field.to_owned())
}

impl TransferOperator {
    /// Evaluates `source` on `source_mesh` and wraps the transfer as a field expression.
    ///
    /// `nature` distinguishes intensive fields (per-unit-measure) from extensive ones
    /// (total quantities), and `default` is used for source-uncovered target cells.
    pub fn expr(
        self: Arc<Self>,
        source_mesh: &UMesh,
        source: FieldExpr,
        nature: FieldNature,
        default: f64,
    ) -> Result<FieldExpr, String> {
        let source_values = eval_source(source_mesh, source)?;
        Ok(FieldExpr::Transfer {
            source_values,
            op: self,
            default,
            nature,
        })
    }

    /// Evaluates `source` on `source_mesh` and maps it onto the target cells immediately.
    ///
    /// Returns the transferred field defined on the target mesh.
    pub fn eval(
        &self,
        source_mesh: &UMesh,
        source: FieldExpr,
        nature: FieldNature,
        default: f64,
    ) -> Result<FieldOwnedD, String> {
        let source_values = eval_source(source_mesh, source)?;
        Ok(self.apply(&source_values.view(), nature, default))
    }
}

impl GradientOperator {
    /// Evaluates `source` on `source_mesh` and wraps the gradient as a field expression.
    ///
    /// `default` is used for target cells whose sparse row is empty. The result is a vector field
    /// with the space dimension as trailing axis.
    pub fn expr(
        self: Arc<Self>,
        source_mesh: &UMesh,
        source: FieldExpr,
        default: f64,
    ) -> Result<FieldExpr, String> {
        let tgt_dim = self.tgt_dim();
        let source_values = eval_source(source_mesh, source)?;
        Ok(FieldExpr::Gradient {
            source_values,
            op: self,
            tgt_dim,
            default,
        })
    }

    /// Evaluates `source` on `source_mesh` and returns its gradient on the target cells immediately.
    pub fn eval(
        &self,
        source_mesh: &UMesh,
        source: FieldExpr,
        default: f64,
    ) -> Result<FieldOwnedD, String> {
        let source_values = eval_source(source_mesh, source)?;
        Ok(self.apply(&source_values.view(), default))
    }

    /// Evaluates `source` on `source_mesh` and returns its gradient at the evaluation points,
    /// as an `(n_points, d)` array.
    pub fn eval_points(
        &self,
        source_mesh: &UMesh,
        source: FieldExpr,
        default: f64,
    ) -> Result<nd::Array2<f64>, String> {
        let source_values = eval_source(source_mesh, source)?;
        Ok(self.apply_points(&source_values.view(), default))
    }
}

/// An expression tree for field computations.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum FieldExpr {
    /// A broadcastable constant array.
    Array(nd::Array<f64, nd::IxDyn>),
    /// A reference to a named field in the mesh.
    Field(String),
    /// A binary operation between two expressions.
    BinaryExpr {
        operator: BinaryOp,
        left: Arc<FieldExpr>,
        right: Arc<FieldExpr>,
    },
    /// A unary operation on an expression.
    UnaryExpr {
        operator: UnaryOp,
        expr: Arc<FieldExpr>,
    },
    /// Element measure.
    Measure,
    /// Element centroids.
    Centroid,
    /// X coordinate.
    X,
    /// Y coordinate.
    Y,
    /// Z coordinate.
    Z,
    /// Time coordinate (bound when evaluating temporal expressions).
    Time,
    /// Index into a multi-component field.
    Index(Arc<FieldExpr>, SmallVec<[usize; 2]>),
    /// Surface normal (3-vector for 2D cells in 3D, in-plane 2-vector for 1D cells in 2D).
    Normal,
    /// X component of the surface normal.
    Nx,
    /// Y component of the surface normal.
    Ny,
    /// Z component of the surface normal.
    Nz,
    /// A pre-evaluated field transfer: source values have been materialised on the source mesh
    /// and the transfer operator will re-map them onto the target mesh at evaluation time.
    Transfer {
        /// Source field values, pre-evaluated on the source mesh.
        source_values: FieldOwnedD,
        /// The transfer operator, which carries the target support and its dimension.
        op: Arc<TransferOperator>,
        /// Default value for uncovered target cells.
        default: f64,
        /// Nature of the source field, forwarded to the transfer operator.
        nature: FieldNature,
    },
    /// A pre-evaluated field gradient: source values have been materialised on the source mesh and
    /// the gradient operator will compute its gradient on the target cells at evaluation time.
    Gradient {
        /// Source (scalar) field values, pre-evaluated on the source mesh.
        source_values: FieldOwnedD,
        /// The gradient operator.
        op: Arc<GradientOperator>,
        /// Topological dimension of the target cells.
        tgt_dim: Dimension,
        /// Default value for target cells with an empty sparse row.
        default: f64,
    },
}

/// Binary operations available in field expressions.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Addition.
    Add,
    /// Multiplication.
    Mul,
    /// Subtraction.
    Sub,
    /// Division.
    Div,
    /// Power (a^b).
    Pow,
    /// Matrix product (shorthand `@`).
    MatMul,
}

/// Unary operations available in field expressions.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Sine function.
    Sin,
    /// Square root.
    Sqrt,
    /// Squaring (x^2).
    Square,
    /// Cosine function.
    Cos,
    /// Exponential function.
    Exp,
    /// Natural logarithm.
    Ln,
    /// Base-10 logarithm.
    Log10,
    /// Absolute value.
    Abs,
    /// Tangent function.
    Tan,
}

impl FieldExpr {
    /// Applies the sine function to this expression.
    pub fn sin(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Sin,
            expr: Arc::new(self),
        }
    }

    /// Applies the cosine function to this expression.
    pub fn cos(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Cos,
            expr: Arc::new(self),
        }
    }

    /// Applies the square root to this expression.
    pub fn sqrt(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Sqrt,
            expr: Arc::new(self),
        }
    }

    /// Squares this expression.
    pub fn square(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Square,
            expr: Arc::new(self),
        }
    }

    /// Applies the exponential function to this expression.
    pub fn exp(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Exp,
            expr: Arc::new(self),
        }
    }

    /// Applies the natural logarithm to this expression.
    pub fn ln(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Ln,
            expr: Arc::new(self),
        }
    }

    /// Applies the base-10 logarithm to this expression.
    pub fn log10(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Log10,
            expr: Arc::new(self),
        }
    }

    /// Applies the tangent function to this expression.
    pub fn tan(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Tan,
            expr: Arc::new(self),
        }
    }

    /// Applies the absolute value to this expression.
    pub fn abs(self) -> Self {
        Self::UnaryExpr {
            operator: UnaryOp::Abs,
            expr: Arc::new(self),
        }
    }

    /// Raises this expression to the power of `other`.
    pub fn pow(self, other: Self) -> Self {
        Self::BinaryExpr {
            operator: BinaryOp::Pow,
            left: Arc::new(self),
            right: Arc::new(other),
        }
    }

    /// Computes the matrix product (shorthand `@`) of this expression and `other`.
    pub fn matmul(self, other: Self) -> Self {
        Self::BinaryExpr {
            operator: BinaryOp::MatMul,
            left: Arc::new(self),
            right: Arc::new(other),
        }
    }
}

/// Creates a field expression referencing a named field.
pub fn field(name: &str) -> FieldExpr {
    FieldExpr::Field(name.to_owned())
}

/// Creates a field expression from a constant array.
pub fn arr<D: nd::Dimension>(arr: nd::Array<f64, D>) -> FieldExpr {
    FieldExpr::Array(arr.into_dyn())
}

/// Creates a field expression for the time coordinate.
pub fn time() -> FieldExpr {
    FieldExpr::Time
}

/// Creates a field expression for the surface normal (3-vector for 2D cells in 3D,
/// in-plane 2-vector for 1D cells in 2D).
pub fn normal() -> FieldExpr {
    FieldExpr::Normal
}

/// Creates a field expression for the X component of the surface normal.
pub fn nx() -> FieldExpr {
    FieldExpr::Nx
}

/// Creates a field expression for the Y component of the surface normal.
pub fn ny() -> FieldExpr {
    FieldExpr::Ny
}

/// Creates a field expression for the Z component of the surface normal.
pub fn nz() -> FieldExpr {
    FieldExpr::Nz
}

impl Add for FieldExpr {
    type Output = FieldExpr;

    fn add(self, rhs: FieldExpr) -> FieldExpr {
        FieldExpr::BinaryExpr {
            operator: BinaryOp::Add,
            left: Arc::new(self),
            right: Arc::new(rhs),
        }
    }
}

impl Sub for FieldExpr {
    type Output = FieldExpr;

    fn sub(self, rhs: FieldExpr) -> FieldExpr {
        FieldExpr::BinaryExpr {
            operator: BinaryOp::Sub,
            left: Arc::new(self),
            right: Arc::new(rhs),
        }
    }
}

impl Mul for FieldExpr {
    type Output = FieldExpr;

    fn mul(self, rhs: FieldExpr) -> FieldExpr {
        FieldExpr::BinaryExpr {
            operator: BinaryOp::Mul,
            left: Arc::new(self),
            right: Arc::new(rhs),
        }
    }
}

impl Div for FieldExpr {
    type Output = FieldExpr;

    fn div(self, rhs: FieldExpr) -> FieldExpr {
        FieldExpr::BinaryExpr {
            operator: BinaryOp::Div,
            left: Arc::new(self),
            right: Arc::new(rhs),
        }
    }
}

impl FieldExpr {
    /// Selects a component from a multi-component field.
    pub fn index(self, index: &[usize]) -> Self {
        Self::Index(Arc::new(self), index.into())
    }

    /// Appends the names of the fields referenced by this expression.
    ///
    /// Pre-evaluated nodes such as transfers and gradients do not contribute references.
    pub fn field_references<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Self::Field(name) => out.push(name),
            Self::BinaryExpr { left, right, .. } => {
                left.field_references(out);
                right.field_references(out);
            }
            Self::UnaryExpr { expr, .. } | Self::Index(expr, _) => expr.field_references(out),
            _ => {}
        }
    }
}

/// Trait for evaluating field expressions on a mesh.
pub trait Evaluable {
    /// Evaluates the expression on the given mesh and returns the result as a field.
    ///
    /// Returns an error for invalid expressions such as incompatible component shapes,
    /// out-of-range component indices, or `mf.T` without a time context.
    fn evaluate<'a>(
        &'a self,
        mesh: &'a UMeshView<'a>,
        dim: Option<Dimension>,
    ) -> Result<FieldCowD<'a>, String>;
}

/// Handles for a referenced field name, all element types (and thus dimensions) that
/// actually store it.
fn field_storage_dims(mesh: &UMeshView, name: &str) -> BTreeSet<Dimension> {
    mesh.blocks()
        .filter(|(_, b)| b.fields.contains_key(name))
        .map(|(et, _)| et.dimension())
        .collect()
}

/// Collects the dimension hints carried by an expression tree.
fn collect_dim_hints(
    expr: &FieldExpr,
    mesh: &UMeshView,
    found_normal: &mut bool,
    field_dims: &mut BTreeSet<Dimension>,
) {
    match expr {
        FieldExpr::Normal | FieldExpr::Nx | FieldExpr::Ny | FieldExpr::Nz => {
            *found_normal = true;
        }
        FieldExpr::Field(name) => {
            field_dims.extend(field_storage_dims(mesh, name));
        }
        FieldExpr::BinaryExpr { left, right, .. } => {
            collect_dim_hints(left, mesh, found_normal, field_dims);
            collect_dim_hints(right, mesh, found_normal, field_dims);
        }
        FieldExpr::UnaryExpr { expr, .. } | FieldExpr::Index(expr, _) => {
            collect_dim_hints(expr, mesh, found_normal, field_dims);
        }
        FieldExpr::Array(_)
        | FieldExpr::Measure
        | FieldExpr::Centroid
        | FieldExpr::X
        | FieldExpr::Y
        | FieldExpr::Z
        | FieldExpr::Time => {}
        FieldExpr::Transfer { op, .. } => {
            field_dims.insert(op.tgt_dim());
        }
        FieldExpr::Gradient { tgt_dim, .. } => {
            field_dims.insert(*tgt_dim);
        }
    }
}

/// Infers the target evaluation dimension for one or more field expressions evaluated
/// with `dim = None`.
///
/// The expressions advertise the dimension they should be evaluated on:
/// - `Normal`/`Nx`/`Ny`/`Nz` are defined on the hypersurface, `space_dimension() - 1`;
/// - each referenced field is defined on the element types (and hence dimensions) that
///   actually store it;
/// - with no hints, the highest element dimension (the topological dimension) is used.
///
/// Returns an error when the hints disagree or no dimension can be inferred.
pub(crate) fn infer_dim(mesh: &UMeshView, exprs: &[&FieldExpr]) -> Result<Dimension, String> {
    let mut found_normal = false;
    let mut field_dims: BTreeSet<Dimension> = BTreeSet::new();
    for expr in exprs {
        collect_dim_hints(expr, mesh, &mut found_normal, &mut field_dims);
    }

    let mut candidates: BTreeSet<Dimension> = BTreeSet::new();
    if found_normal {
        let hyper = mesh
            .space_dimension()
            .checked_sub(1)
            .and_then(|value| Dimension::try_from(value).ok())
            .ok_or_else(|| {
                format!(
                    "cannot infer a hypersurface dimension for space dimension {}",
                    mesh.space_dimension()
                )
            })?;
        candidates.insert(hyper);
    }
    candidates.extend(field_dims.iter().copied());

    if candidates.len() == 1 {
        return candidates
            .iter()
            .next()
            .copied()
            .ok_or_else(|| "cannot infer a target dimension".to_string());
    }
    if candidates.is_empty() {
        return mesh.topological_dimension().ok_or_else(|| {
            "cannot infer a target dimension: the mesh has no elements".to_string()
        });
    }
    Err(format!(
        "cannot infer a single target dimension for this expression: found mixed dimensions \
         {candidates:?} (normals live on the hypersurface and referenced fields on their \
         storage dimension); pass an explicit dimension"
    ))
}

impl FieldExpr {
    /// Returns `true` when the expression references `mf.T` (or the time symbol).
    pub fn uses_time(&self) -> bool {
        match self {
            FieldExpr::Time => true,
            FieldExpr::BinaryExpr { left, right, .. } => left.uses_time() || right.uses_time(),
            FieldExpr::UnaryExpr { expr, .. } | FieldExpr::Index(expr, _) => expr.uses_time(),
            _ => false,
        }
    }

    fn has_element_axis(&self) -> bool {
        match self {
            FieldExpr::Array(_) | FieldExpr::Time => false,
            FieldExpr::BinaryExpr { left, right, .. } => {
                left.has_element_axis() || right.has_element_axis()
            }
            FieldExpr::UnaryExpr { expr, .. } | FieldExpr::Index(expr, _) => {
                expr.has_element_axis()
            }
            _ => true,
        }
    }

    fn evaluate_with_time<'a>(
        &'a self,
        mesh: &'a UMeshView<'a>,
        dim: Option<Dimension>,
        time: Option<f64>,
    ) -> Result<FieldCowD<'a>, String> {
        let has_element_axis = self.has_element_axis();
        let result = self.evaluate_inner(mesh, dim, time)?;
        if has_element_axis && result.0.values().all(|array| array.ndim() > 0) {
            return Ok(result);
        }
        let mut map = BTreeMap::new();
        for (element_type, array) in result.0 {
            let len = mesh.block(element_type).map_or(0, |block| block.len());
            let array = if has_element_axis {
                if array.ndim() == 0 {
                    let value = array.iter().next().copied().unwrap_or(f64::NAN);
                    nd::ArrayD::from_elem(nd::IxDyn(&[len]), value)
                } else {
                    array.into_owned()
                }
            } else {
                let mut shape = Vec::with_capacity(array.ndim() + 1);
                shape.push(len);
                shape.extend_from_slice(array.shape());
                let shape = nd::IxDyn(&shape);
                array
                    .broadcast(shape)
                    .ok_or_else(|| {
                        format!(
                            "cannot broadcast scalar expression result {:?} over {len} elements",
                            array.shape()
                        )
                    })?
                    .to_owned()
            };
            map.insert(element_type, array);
        }
        Ok(FieldOwnedD::new(map).into())
    }

    fn evaluate_inner<'a>(
        &'a self,
        mesh: &'a UMeshView<'a>,
        dim: Option<Dimension>,
        time: Option<f64>,
    ) -> Result<FieldCowD<'a>, String> {
        let dim = match dim {
            Some(d) => d,
            None => infer_dim(mesh, &[self])?,
        };
        let elems: Vec<_> = mesh
            .element_types()
            .filter(|et| et.dimension() == dim)
            .cloned()
            .collect();
        match self {
            FieldExpr::Array(arr) => Ok(FieldCowD::from_array(arr.view().into(), elems.as_slice())),
            FieldExpr::Field(name) => {
                mesh.field(name, Some(dim)).map(Into::into).ok_or_else(|| {
                    format!(
                        "field {name:?} is not available on dimension {} elements",
                        u8::from(dim)
                    )
                })
            }
            FieldExpr::BinaryExpr {
                operator,
                left,
                right,
            } => {
                let left_has_element_axis = left.has_element_axis();
                let right_has_element_axis = right.has_element_axis();
                let left_eval = left.evaluate_inner(mesh, Some(dim), time)?;
                let right_eval = right.evaluate_inner(mesh, Some(dim), time)?;
                let binary = |op: &dyn Fn(f64, f64) -> f64| {
                    left_eval
                        .map_zip_broadcast_axes(
                            &right_eval,
                            left_has_element_axis,
                            right_has_element_axis,
                            op,
                        )
                        .map(Into::into)
                };
                match operator {
                    BinaryOp::Add => binary(&|a, b| a + b),
                    BinaryOp::Sub => binary(&|a, b| a - b),
                    BinaryOp::Mul => binary(&|a, b| a * b),
                    BinaryOp::Div => binary(&|a, b| a / b),
                    BinaryOp::Pow => binary(&|a, b| a.powf(b)),
                    BinaryOp::MatMul => Ok(left_eval.map_matmul(&right_eval).into()),
                }
            }
            FieldExpr::UnaryExpr { operator, expr } => {
                let expr_eval = expr.evaluate_inner(mesh, Some(dim), time)?;
                Ok(match operator {
                    UnaryOp::Sin => expr_eval.mapv(|x| x.sin()).into(),
                    UnaryOp::Cos => expr_eval.mapv(|x| x.cos()).into(),
                    UnaryOp::Tan => expr_eval.mapv(|x| x.tan()).into(),
                    UnaryOp::Sqrt => expr_eval.mapv(|x| x.sqrt()).into(),
                    UnaryOp::Square => expr_eval.mapv(|x| x.powi(2)).into(),
                    UnaryOp::Exp => expr_eval.mapv(|x| x.exp()).into(),
                    UnaryOp::Ln => expr_eval.mapv(|x| x.ln()).into(),
                    UnaryOp::Log10 => expr_eval.mapv(|x| x.log10()).into(),
                    UnaryOp::Abs => expr_eval.mapv(|x| x.abs()).into(),
                })
            }
            FieldExpr::Measure => Ok(FieldOwnedD::new(
                measure(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Centroid => Ok(FieldOwnedD::new(
                centroids(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::X => Ok(FieldOwnedD::new(
                x_center(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Y => Ok(FieldOwnedD::new(
                y_center(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Z => Ok(FieldOwnedD::new(
                z_center(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Time => {
                let t = time.ok_or_else(|| {
                    "field expression uses the time symbol mf.T but no time context was provided"
                        .to_string()
                })?;
                Ok(FieldOwnedD::new(
                    elems
                        .iter()
                        .map(|et| (*et, nd::arr0(t).into_dyn()))
                        .collect(),
                )
                .into())
            }
            FieldExpr::Index(expr, index) => {
                let eval = expr.evaluate_inner(mesh, Some(dim), time)?;
                let has_element_axis = expr.has_element_axis();
                let mut map = BTreeMap::new();
                for (element_type, v) in &eval.0 {
                    let mut current = v.view().to_owned();
                    for &idx in index.iter() {
                        if current.ndim() == 0 || (has_element_axis && current.ndim() == 1) {
                            return Err(format!(
                                "cannot index scalar field or scalar expression with component index {idx}"
                            ));
                        }
                        let axis = current.ndim() - 1;
                        let len = current.shape()[axis];
                        if idx >= len {
                            return Err(format!(
                                "component index {idx} is out of bounds for component axis of length {len}"
                            ));
                        }
                        current = current.index_axis(nd::Axis(axis), idx).to_owned();
                    }
                    map.insert(*element_type, current);
                }
                Ok(FieldOwnedD::new(map).into())
            }
            FieldExpr::Normal => Ok(FieldOwnedD::new(
                normals(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Nx => Ok(FieldOwnedD::new(
                normal_x(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Ny => Ok(FieldOwnedD::new(
                normal_y(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Nz => Ok(FieldOwnedD::new(
                normal_z(mesh, Some(dim))
                    .into_iter()
                    .map(|(k, v)| (k, v.into_dyn()))
                    .collect(),
            )
            .into()),
            FieldExpr::Transfer {
                source_values,
                op,
                default,
                nature,
            } => Ok(op.apply(&source_values.view(), *nature, *default).into()),
            FieldExpr::Gradient {
                source_values,
                op,
                tgt_dim: _,
                default,
            } => Ok(op.apply(&source_values.view(), *default).into()),
        }
    }
}

impl Evaluable for FieldExpr {
    fn evaluate<'a>(
        &'a self,
        mesh: &'a UMeshView<'a>,
        dim: Option<Dimension>,
    ) -> Result<FieldCowD<'a>, String> {
        self.evaluate_with_time(mesh, dim, None)
    }
}

/// Trait for evaluating field expressions on a mesh.
pub trait MeshEvaluable {
    /// Evaluates an expression and returns the result as a new field.
    fn eval_field(&self, dim: Option<Dimension>, expr: FieldExpr) -> Result<FieldOwnedD, String>;
    /// Evaluates an expression with an optional explicit time for `mf.T`.
    fn eval_field_at(
        &self,
        dim: Option<Dimension>,
        expr: FieldExpr,
        time: Option<f64>,
    ) -> Result<FieldOwnedD, String>;
}

/// Trait for evaluating and storing field expressions.
pub trait MeshEvalUpdatable: MeshEvaluable {
    /// Evaluates an expression and stores the result as a named field in the mesh.
    fn eval_update_field(
        &mut self,
        name: &str,
        dim: Option<Dimension>,
        expr: FieldExpr,
    ) -> Result<Option<FieldArcD>, String>;
    /// Evaluates an expression with a time context and stores it as a named field.
    fn eval_update_field_at(
        &mut self,
        name: &str,
        dim: Option<Dimension>,
        expr: FieldExpr,
        time: Option<f64>,
    ) -> Result<Option<FieldArcD>, String>;
}

impl<N, C, F, G> MeshEvaluable for UMeshBase<N, C, F, G>
where
    N: nd::Data<Elem = f64>,
    C: nd::Data<Elem = usize>,
    F: nd::Data<Elem = f64>,
    G: nd::Data<Elem = usize>,
{
    fn eval_field(&self, dim: Option<Dimension>, expr: FieldExpr) -> Result<FieldOwnedD, String> {
        self.eval_field_at(dim, expr, None)
    }

    fn eval_field_at(
        &self,
        dim: Option<Dimension>,
        expr: FieldExpr,
        time: Option<f64>,
    ) -> Result<FieldOwnedD, String> {
        expr.evaluate_with_time(&self.view(), dim, time)
            .map(|field| field.to_owned())
    }
}

impl MeshEvalUpdatable for UMesh {
    fn eval_update_field(
        &mut self,
        name: &str,
        dim: Option<Dimension>,
        expr: FieldExpr,
    ) -> Result<Option<FieldArcD>, String> {
        self.eval_update_field_at(name, dim, expr, None)
    }

    fn eval_update_field_at(
        &mut self,
        name: &str,
        dim: Option<Dimension>,
        expr: FieldExpr,
        time: Option<f64>,
    ) -> Result<Option<FieldArcD>, String> {
        let field = self.eval_field_at(dim, expr, time)?;
        self.try_update_field(name, field.into_shared())
    }
}

/// Trait for evaluating field expressions on a mesh's node support.
pub trait MeshNodeEvaluable {
    /// Builds the temporary `VERTEX` mesh used to evaluate `expr` on the node support.
    ///
    /// Only the node fields referenced by the expression are copied. When the mesh has no node
    /// support yet, the support ids are derived from [`UMeshBase::node_support_ids`].
    fn node_expression_mesh(&self, expr: &FieldExpr) -> Result<UMesh, String>;

    /// Evaluates an expression on the node support, returning values in support order.
    ///
    /// The expression uses ordinary [`FieldExpr::Field`] references: it is evaluated on a
    /// temporary `VERTEX` mesh built from the support coordinates and node fields, with
    /// [`Dimension::D0`]. When the mesh has no node support yet, the support is derived from
    /// [`UMeshBase::node_support_ids`] for this evaluation only; storing the result creates the
    /// persistent support.
    fn eval_node_field(&self, expr: FieldExpr) -> Result<nd::ArcArrayD<f64>, String>;
}

/// Trait for evaluating and storing node-field expressions.
pub trait MeshNodeEvalUpdatable: MeshNodeEvaluable {
    /// Evaluates an expression on the node support and stores it as a node field.
    ///
    /// Returns the previous value when the field already existed.
    fn eval_update_node_field(
        &mut self,
        name: &str,
        expr: FieldExpr,
    ) -> Result<Option<nd::ArcArrayD<f64>>, String>;
}

impl<N, C, F, G> MeshNodeEvaluable for UMeshBase<N, C, F, G>
where
    N: nd::Data<Elem = f64>,
    C: nd::Data<Elem = usize>,
    F: nd::Data<Elem = f64>,
    G: nd::Data<Elem = usize>,
{
    fn node_expression_mesh(&self, expr: &FieldExpr) -> Result<UMesh, String> {
        let ids = self.node_support_ids();
        let n = ids.len();
        let coords = self
            .coords()
            .select(nd::Axis(0), ids.as_slice())
            .to_owned()
            .into_shared();

        let mut references = Vec::new();
        expr.field_references(&mut references);
        references.sort_unstable();
        references.dedup();

        let mut fields: BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>> = BTreeMap::new();
        for name in &references {
            let field = self.node_field(name).ok_or_else(|| {
                format!(
                    "expression references node field '{name}', which is not available on this \
                     mesh"
                )
            })?;
            fields.insert((*name).to_string(), field.values.to_owned().into_shared());
        }

        let mut temp = UMesh::new(coords);
        let connectivity =
            nd::Array2::from_shape_vec((n, 1), (0..n).collect()).map_err(|e| e.to_string())?;
        temp.add_regular_block(
            ElementType::VERTEX,
            connectivity.into_shared(),
            Some(fields),
        );
        Ok(temp)
    }

    fn eval_node_field(&self, expr: FieldExpr) -> Result<nd::ArcArrayD<f64>, String> {
        if expr.uses_time() {
            return Err(
                "node-field expressions do not have a time context and cannot use mf.T".to_string(),
            );
        }
        let temp = self.node_expression_mesh(&expr)?;
        let view = temp.view();
        let result = expr.evaluate(&view, Some(Dimension::D0))?;
        let values = result
            .0
            .get(&ElementType::VERTEX)
            .ok_or_else(|| "node-field expression produced no VERTEX values".to_string())?;
        Ok(values.to_owned().into_shared())
    }
}

impl MeshNodeEvalUpdatable for UMesh {
    fn eval_update_node_field(
        &mut self,
        name: &str,
        expr: FieldExpr,
    ) -> Result<Option<nd::ArcArrayD<f64>>, String> {
        let values = self.eval_node_field(expr)?;
        let previous = self
            .node_field(name)
            .map(|field| field.values.to_owned().into_shared());
        self.try_set_node_field(name, values)?;
        Ok(previous)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::mesh::{ElementType, FieldArcD};
    use crate::mesh_examples as me;
    use crate::prelude as mf;
    use crate::tools::Measurable;
    use crate::tools::transfer::TransferMethod;
    use approx::*;
    use ndarray as nd;
    use std::collections::BTreeMap;

    fn hex8_quad4_mesh() -> mf::UMesh {
        let coords = nd::Array2::from_shape_vec(
            (9, 3),
            vec![
                0.0, 0.0, 0.0, // 0
                1.0, 0.0, 0.0, // 1
                1.0, 1.0, 0.0, // 2
                0.0, 1.0, 0.0, // 3
                0.0, 0.0, 1.0, // 4
                1.0, 0.0, 1.0, // 5
                1.0, 1.0, 1.0, // 6
                0.0, 1.0, 1.0, // 7
                0.0, 0.0, 2.0, // 8
            ],
        )
        .unwrap();
        let mut mesh = mf::UMesh::new(coords.into());
        mesh.add_regular_block(
            mf::ElementType::HEX8,
            nd::arr2(&[[0, 1, 2, 3, 4, 5, 6, 7]]).to_shared(),
            None,
        );
        mesh.add_regular_block(
            mf::ElementType::QUAD4,
            nd::arr2(&[[4, 5, 6, 7]]).to_shared(),
            None,
        );
        mesh
    }

    #[test]
    fn compose_expr() {
        let a = field("toto");
        let b = field("exponent");
        let c = arr(nd::arr0(1.0));
        let _res = a.pow(b) + c;
    }

    #[test]
    fn measure_squared() {
        let mut m = me::make_imesh_2d(10);
        m.measure_update("M", None);
        let mes_squared5 = field("M").square() * arr(nd::arr0(5.0));
        let _ = m.eval_field(None, mes_squared5).unwrap();
    }

    #[test]
    fn test_field_expr_sin() {
        let expr = arr(nd::arr0(0.0)).sin();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Sin),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_cos() {
        let expr = arr(nd::arr0(0.0)).cos();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Cos),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_sqrt() {
        let expr = arr(nd::arr0(4.0)).sqrt();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Sqrt),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_square() {
        let expr = arr(nd::arr0(3.0)).square();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Square),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_exp() {
        let expr = arr(nd::arr0(1.0)).exp();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Exp),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_ln() {
        let expr = arr(nd::arr0(1.0)).ln();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Ln),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_log10() {
        let expr = arr(nd::arr0(1.0)).log10();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Log10),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_tan() {
        let expr = arr(nd::arr0(0.0)).tan();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Tan),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_field_expr_abs() {
        let expr = arr(nd::arr0(-1.0)).abs();
        match expr {
            FieldExpr::UnaryExpr { operator, .. } => assert_eq!(operator, UnaryOp::Abs),
            _ => panic!("Expected UnaryExpr"),
        }
    }

    #[test]
    fn test_binary_expr_add() {
        let a = field("A");
        let b = field("B");
        let expr = a + b;
        match expr {
            FieldExpr::BinaryExpr { operator, .. } => assert_eq!(operator, BinaryOp::Add),
            _ => panic!("Expected BinaryExpr"),
        }
    }

    #[test]
    fn test_binary_expr_mul() {
        let a = field("A");
        let b = field("B");
        let expr = a * b;
        match expr {
            FieldExpr::BinaryExpr { operator, .. } => assert_eq!(operator, BinaryOp::Mul),
            _ => panic!("Expected BinaryExpr"),
        }
    }

    #[test]
    fn test_binary_expr_sub() {
        let a = field("A");
        let b = field("B");
        let expr = a - b;
        match expr {
            FieldExpr::BinaryExpr { operator, .. } => assert_eq!(operator, BinaryOp::Sub),
            _ => panic!("Expected BinaryExpr"),
        }
    }

    #[test]
    fn test_binary_expr_div() {
        let a = field("A");
        let b = field("B");
        let expr = a / b;
        match expr {
            FieldExpr::BinaryExpr { operator, .. } => assert_eq!(operator, BinaryOp::Div),
            _ => panic!("Expected BinaryExpr"),
        }
    }

    #[test]
    fn test_binary_expr_matmul() {
        let a = field("A");
        let b = field("B");
        let expr = a.matmul(b);
        match expr {
            FieldExpr::BinaryExpr { operator, .. } => assert_eq!(operator, BinaryOp::MatMul),
            _ => panic!("Expected BinaryExpr"),
        }
    }

    #[test]
    fn test_index_expr() {
        let e = field("toto").index(&[0]);
        assert!(matches!(e, FieldExpr::Index(..)));
    }

    #[test]
    fn test_normal_exprs() {
        assert!(matches!(normal(), FieldExpr::Normal));
        assert!(matches!(nx(), FieldExpr::Nx));
        assert!(matches!(ny(), FieldExpr::Ny));
        assert!(matches!(nz(), FieldExpr::Nz));
    }

    #[test]
    fn collects_field_references() {
        let expr = field("a") + field("b").index(&[0]) * arr(nd::arr0(2.0));
        let mut references = Vec::new();
        expr.field_references(&mut references);
        assert_eq!(references, ["a", "b"]);
    }

    #[test]
    fn test_eval_field() {
        let mut mesh = me::make_imesh_2d(5);
        mesh.measure_update("area", None);
        let expr = field("area").square();
        let result = mesh.eval_field(None, expr).unwrap();
        assert!(result.0.contains_key(&ElementType::QUAD4));
    }

    #[test]
    fn test_eval_update_field() {
        let mut mesh = me::make_imesh_2d(5);
        mesh.measure_update("area", None);
        let expr = field("area") * arr(nd::arr0(2.0));
        let _result = mesh.eval_update_field("doubled", None, expr);
        // eval_update_field returns None when the field is new (not replaced)
        assert!(mesh.field("doubled", None).is_some());
    }

    #[test]
    fn eval_field_at_materializes_constant_arrays_over_elements() {
        let mesh = me::make_imesh_2d(2);
        let n = mesh.block(ElementType::QUAD4).unwrap().len();
        let expr = FieldExpr::Time * arr(nd::array![1.0, 2.0, 3.0]);
        let result = mesh.eval_field_at(None, expr, Some(2.0)).unwrap();
        let values = result.0.get(&ElementType::QUAD4).unwrap();
        assert_eq!(values.shape(), &[n, 3]);
        assert_eq!(values[[0, 2]], 6.0);
    }

    #[test]
    fn index_scalar_field_is_rejected() {
        let mut mesh = me::make_imesh_2d(2);
        let n = mesh.block(ElementType::QUAD4).unwrap().len();
        let values = nd::Array1::from_elem(n, 1.0).into_dyn().into_shared();
        mesh.update_field(
            "S",
            FieldArcD::new(BTreeMap::from([(ElementType::QUAD4, values)])),
        );
        let err = mesh.eval_field(None, field("S").index(&[0])).unwrap_err();
        assert!(err.contains("scalar"));
    }

    #[test]
    fn test_eval_node_field() {
        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_node_field("T", nd::array![1.0, 2.0, 3.0, 4.0].into_dyn().into_shared())
            .unwrap();

        let expr = field("T") * arr(nd::arr0(2.0));
        let values = mesh.eval_node_field(expr).unwrap();
        assert_eq!(values, nd::array![2.0, 4.0, 6.0, 8.0].into_dyn().view());

        let expr = field("T") + FieldExpr::X;
        assert_eq!(
            mesh.view().eval_node_field(expr).unwrap(),
            nd::array![1.0, 3.0, 3.0, 5.0].into_dyn().view()
        );

        assert!(mesh.eval_node_field(field("missing")).is_err());

        mesh.eval_update_node_field("squared", FieldExpr::X * FieldExpr::X)
            .unwrap();
        assert_eq!(
            mesh.node_field("squared").unwrap().values,
            nd::array![0.0, 1.0, 0.0, 1.0].into_dyn().view()
        );
        mesh.validate_structure().unwrap();
    }

    #[test]
    fn test_eval_normal() {
        // A planar quad in 3D with unit normal (0, 0, 1).
        let coords = nd::Array2::from_shape_vec(
            (4, 3),
            vec![
                0.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, //
                1.0, 1.0, 0.0, //
            ],
        )
        .unwrap();
        let mut mesh = crate::mesh::UMesh::new(coords.into());
        mesh.add_regular_block(
            crate::mesh::ElementType::QUAD4,
            nd::arr2(&[[0, 1, 3, 2]]).to_shared(),
            None,
        );
        let result = mesh.eval_field(None, normal()).unwrap();
        let block = result.0.get(&ElementType::QUAD4).unwrap();
        assert_eq!(block.shape(), &[1, 3]);
        assert!((block[[0, 2]] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn infer_dim_normal_matches_boundary_field() {
        // A field stored on the QUAD4 boundary combined with Normal must be inferred to
        // the hypersurface dimension (space_dim - 1 = 2), and both evaluated on QUAD4.
        let mut mesh = hex8_quad4_mesh();
        let quad_field: BTreeMap<ElementType, nd::ArcArray<f64, nd::IxDyn>> =
            [(ElementType::QUAD4, nd::arr1(&[2.0]).to_shared().into_dyn())]
                .into_iter()
                .collect();
        mesh.update_field("quad_val", FieldArcD::new(quad_field));

        let expr = normal() * field("quad_val");
        let result = mesh.eval_field(None, expr).unwrap();
        assert!(
            result.0.contains_key(&ElementType::QUAD4),
            "expected a QUAD4 result block"
        );
        assert!(
            !result.0.contains_key(&ElementType::HEX8),
            "volume cells must not appear in a normals expression"
        );
        let block = result.0.get(&ElementType::QUAD4).unwrap();
        assert_eq!(block.shape(), &[1, 3]);
        assert_abs_diff_eq!(block[[0, 0]], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(block[[0, 1]], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(block[[0, 2]], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn infer_dim_mixed_normal_and_volume_field_is_error() {
        // A volume field on HEX8 combined with Normal cannot be evaluated at a single
        // uniform dimension, so inference must error.
        let mut mesh = hex8_quad4_mesh();
        let hex_field: BTreeMap<ElementType, nd::ArcArray<f64, nd::IxDyn>> =
            [(ElementType::HEX8, nd::arr1(&[3.0]).to_shared().into_dyn())]
                .into_iter()
                .collect();
        mesh.update_field("vol_val", FieldArcD::new(hex_field));

        let expr = normal() * field("vol_val");
        let err = mesh.eval_field(None, expr).unwrap_err();
        assert!(err.contains("found mixed dimensions"), "{err}");
        assert!(err.contains("D2") && err.contains("D3"), "{err}");
    }

    #[test]
    fn eval_field_with_time_symbol_without_context_is_error() {
        let mesh = me::make_imesh_2d(2);
        let err = mesh.eval_field(None, FieldExpr::Time).unwrap_err();
        assert!(err.contains("mf.T"), "{err}");
        let err = mesh.eval_field_at(None, FieldExpr::Time, None).unwrap_err();
        assert!(err.contains("mf.T"), "{err}");
    }

    #[test]
    fn explicit_dim_is_strict() {
        // An explicit dimension is honored strictly, without inference.
        let mut mesh = hex8_quad4_mesh();
        let quad_field: BTreeMap<ElementType, nd::ArcArray<f64, nd::IxDyn>> =
            [(ElementType::QUAD4, nd::arr1(&[2.0]).to_shared().into_dyn())]
                .into_iter()
                .collect();
        mesh.update_field("quad_val", FieldArcD::new(quad_field));

        let expr = nz() * field("quad_val");
        let result = mesh.eval_field(Some(Dimension::D2), expr).unwrap();
        assert!(result.0.contains_key(&ElementType::QUAD4));
        assert!(!result.0.contains_key(&ElementType::HEX8));
        assert_abs_diff_eq!(result.0[&ElementType::QUAD4][0], 2.0, epsilon = 1e-12);
    }

    /// A mesh with a single QUAD4 cell carrying a constant intensive field, reused below.
    fn source_with_field(value: f64) -> mf::UMesh {
        let mut source = me::make_imesh_2d(1);
        let values = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::array![value].into_dyn(),
        )]));
        source.update_field("f", values.into_shared());
        source
    }

    /// `expr` wraps a transfer whose evaluation on the target mesh equals `eval`.
    #[test]
    fn transfer_op_expr_matches_eval() {
        let source = source_with_field(7.0);
        let target = me::make_imesh_2d(2);

        let op = Arc::new(TransferOperator::new(
            &source.view(),
            &target.view(),
            TransferMethod::ConservativeP0,
        ));

        let from_expr = target
            .eval_field(
                Some(Dimension::D2),
                Arc::clone(&op)
                    .expr(&source, field("f"), FieldNature::Intensive, 0.0)
                    .unwrap(),
            )
            .unwrap();
        let from_eval = op
            .eval(&source, field("f"), FieldNature::Intensive, 0.0)
            .unwrap();

        assert_eq!(
            from_expr.0[&ElementType::QUAD4],
            from_eval.0[&ElementType::QUAD4]
        );
        assert!(from_eval.0[&ElementType::QUAD4].iter().all(|&v| v == 7.0));
    }

    /// The source expression is evaluated on the source mesh before the transfer applies.
    #[test]
    fn transfer_op_expr_evaluates_source_expression() {
        let source = source_with_field(3.0);
        let target = me::make_imesh_2d(2);

        let op = Arc::new(TransferOperator::new(
            &source.view(),
            &target.view(),
            TransferMethod::ConservativeP0,
        ));

        // rho * 2 is computed on the source mesh, so every target cell receives 6.0.
        let result = target
            .eval_field(
                Some(Dimension::D2),
                Arc::clone(&op)
                    .expr(
                        &source,
                        field("f") * arr(nd::arr0(2.0)),
                        FieldNature::Intensive,
                        0.0,
                    )
                    .unwrap(),
            )
            .unwrap();
        assert!(result.0[&ElementType::QUAD4].iter().all(|&v| v == 6.0));
    }

    /// The field nature is forwarded to the operator: an extensive field sums the overlapped
    /// quantity while an intensive field averages over the target cell.
    #[test]
    fn transfer_op_eval_respects_field_nature() {
        let source = source_with_field(7.0);
        let target = me::make_imesh_2d(2);

        let op = Arc::new(TransferOperator::new(
            &source.view(),
            &target.view(),
            TransferMethod::ConservativeP0,
        ));

        // Each 0.25-measure target cell lies entirely inside the single 1.0-measure source cell.
        let intensive = op
            .eval(&source, field("f"), FieldNature::Intensive, 0.0)
            .unwrap();
        let extensive = op
            .eval(&source, field("f"), FieldNature::Extensive, 0.0)
            .unwrap();
        assert!(
            intensive.0[&ElementType::QUAD4]
                .iter()
                .all(|&v| (v - 7.0).abs() < 1e-12)
        );
        assert!(
            extensive.0[&ElementType::QUAD4]
                .iter()
                .all(|&v| (v - 1.75).abs() < 1e-12)
        );
    }
}
