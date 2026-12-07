//! Generic transfer preparation, application and matrix access for C++.

use mefikit::prelude as mf;
use mefikit::tools::Transfer as _;

use crate::error::boundary;
use crate::ffi::bridge::{
    Dimension, ElementType, FieldNature, SourceBlockInfo, Support, SupportKind, TargetBlockInfo,
    TransferMethod,
};
use crate::ffi::{Error, MeshShape, TransferOperator, UMesh};
use crate::mesh::FieldComponents;

impl Support {
    fn to_core(self) -> Result<mf::Support, Error> {
        match self.kind {
            SupportKind::Cell => Ok(mf::Support::Cell(self.dimension.to_core()?)),
            SupportKind::Node => Ok(mf::Support::Node),
            _ => Err(Error::InvalidArgument(
                "SupportKind discriminant is unknown".to_owned(),
            )),
        }
    }
}

impl TransferOperator {
    /// Precomputes the transfer described by `method`.
    pub fn prepare(src: &UMesh, tgt: &UMesh, method: &TransferMethod) -> Result<Box<Self>, Error> {
        let method = method.to_core()?;
        let src_dim = check_transfer_preconditions(src, tgt, &method)?;

        let operator = boundary(|| {
            Ok(mf::TransferOperator::new(
                &src.mesh.view(),
                &tgt.mesh.view(),
                method,
            ))
        })?;

        Ok(Box::new(Self {
            operator,
            src_dim,
            n_src: src.mesh.num_elements_of_dim(src_dim),
            src_shape: MeshShape::of(src),
            tgt_shape: MeshShape::of(tgt),
        }))
    }

    /// Precomputes a transfer with explicit source/target support.
    pub fn prepare_with_support(
        src: &UMesh,
        tgt: &UMesh,
        method: &TransferMethod,
        src_support: Support,
        tgt_support: Support,
    ) -> Result<Box<Self>, Error> {
        let method = method.to_core()?;
        let src_support = src_support.to_core()?;
        let tgt_support = tgt_support.to_core()?;
        check_support_dimensions(src, tgt, src_support, tgt_support)?;
        check_space_dimensions(src, tgt)?;

        let operator = boundary(|| {
            Ok(mf::TransferOperator::new_with_support(
                &src.mesh.view(),
                &tgt.mesh.view(),
                method,
                src_support,
                tgt_support,
            ))
        })?;
        operator
            .validate(&src.mesh.view(), Some(&tgt.mesh.view()))
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;

        Ok(Box::new(Self {
            src_dim: operator.src_dim(),
            n_src: operator.n_src(),
            src_shape: MeshShape::of(src),
            tgt_shape: MeshShape::of(tgt),
            operator,
        }))
    }

    /// Applies the prepared operator to one source field.
    ///
    /// This is the raw bridge entry point and requires `src` and `tgt` to be
    /// distinct objects. C++ callers should use the checked `mefikit::apply_update`
    /// wrapper instead.
    pub fn apply_update_unchecked(
        &self,
        src: &UMesh,
        field_name: &str,
        tgt: &mut UMesh,
        tgt_field_name: &str,
        default_value: f64,
        nature: FieldNature,
    ) -> Result<(), Error> {
        if std::ptr::eq(src, tgt) {
            return Err(Error::InvalidArgument(
                "source and target meshes must be distinct".to_owned(),
            ));
        }

        let node_source = self.operator.src_support() == mf::Support::Node;
        if node_source {
            let n_used = src.mesh.used_nodes().len();
            if n_used != self.n_src {
                return Err(Error::InvalidArgument(format!(
                    "this operator was prepared for {} source nodes, but the source mesh given \
                     here uses {n_used} nodes",
                    self.n_src
                )));
            }
        } else {
            let src_dim = src.mesh.topological_dimension().ok_or_else(|| {
                Error::InvalidArgument("the source mesh has no elements".to_owned())
            })?;
            if src_dim != self.src_dim {
                return Err(Error::InvalidArgument(format!(
                    "this operator was prepared from a source at dimension {:?}, but the source \
                     mesh given here is {src_dim:?}",
                    self.src_dim
                )));
            }
            if src.mesh.num_elements_of_dim(src_dim) != self.n_src {
                return Err(Error::InvalidArgument(format!(
                    "this operator was prepared for {} source cells at dimension {:?}, but the \
                     source mesh given here has {}",
                    self.n_src,
                    self.src_dim,
                    src.mesh.num_elements_of_dim(src_dim)
                )));
            }
        }
        if !self.src_shape.matches(src) {
            return Err(Error::InvalidArgument(
                "the source mesh changed since the operator was prepared".to_owned(),
            ));
        }
        if !self.tgt_shape.matches(tgt) {
            return Err(Error::InvalidArgument(
                "the target mesh changed since the operator was prepared".to_owned(),
            ));
        }
        self.operator
            .validate_target_support(&tgt.mesh.view())
            .map_err(Error::InvalidArgument)?;

        let field = if node_source {
            let field = src.mesh.node_field(field_name).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "source mesh has no node field named '{field_name}'"
                ))
            })?;
            mf::FieldViewD::new(std::collections::BTreeMap::from([(
                mf::ElementType::VERTEX,
                field.values,
            )]))
        } else {
            src.mesh
                .field(field_name, Some(self.src_dim))
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "source mesh has no field named '{field_name}' at its topological \
                         dimension"
                    ))
                })?
        };
        check_field_components(&field, field_name, self.src_dim)?;

        boundary(|| {
            self.operator.apply_update(
                &mut tgt.mesh,
                tgt_field_name,
                &field,
                nature.to_core()?,
                default_value,
            );
            Ok(())
        })
    }

    /// Source blocks in the flat order used by the matrix.
    #[must_use]
    pub fn source_blocks(&self) -> Vec<SourceBlockInfo> {
        let mut offset = 0;
        self.operator
            .source_blocks()
            .iter()
            .map(|(element_type, count)| {
                let info = SourceBlockInfo {
                    element_type: ElementType::from_core(*element_type),
                    offset,
                    count: *count,
                };
                offset += *count;
                info
            })
            .collect()
    }

    /// Target blocks in matrix order.
    #[must_use]
    pub fn target_blocks(&self) -> Vec<TargetBlockInfo> {
        self.operator
            .target_blocks()
            .map(|(element_type, count)| TargetBlockInfo {
                element_type: ElementType::from_core(element_type),
                count,
            })
            .collect()
    }

    /// Topological dimension of the source cells.
    #[must_use]
    pub fn source_dimension(&self) -> Dimension {
        self.operator.src_dim().into()
    }

    /// Topological dimension of the target cells.
    #[must_use]
    pub fn target_dimension(&self) -> Dimension {
        self.operator.tgt_dim().into()
    }

    /// Target measure for each cell of one target element type.
    pub fn target_measure(&self, element_type: ElementType) -> Result<&[f64], Error> {
        Ok(self.block(element_type)?.target_measure)
    }

    /// CSR row offsets for one target element type.
    pub fn row_offsets(&self, element_type: ElementType) -> Result<&[usize], Error> {
        Ok(self.block(element_type)?.row_ptr)
    }

    /// Flat source indices for one target element type.
    pub fn source_indices(&self, element_type: ElementType) -> Result<&[usize], Error> {
        Ok(self.block(element_type)?.source_indices)
    }

    /// Raw matrix weights for one target element type.
    pub fn weights(&self, element_type: ElementType) -> Result<&[f64], Error> {
        Ok(self.block(element_type)?.weights)
    }

    /// Raw weights divided by each row's target measure.
    pub fn normalized_weights(&self, element_type: ElementType) -> Result<Vec<f64>, Error> {
        let block = self.block(element_type)?;
        let mut normalized = Vec::with_capacity(block.weights.len());
        for row in 0..block.target_measure.len() {
            let measure = block.target_measure[row];
            let (start, end) = (block.row_ptr[row], block.row_ptr[row + 1]);
            normalized.extend(
                block.weights[start..end]
                    .iter()
                    .map(|weight| weight / measure),
            );
        }
        Ok(normalized)
    }

    fn block(&self, element_type: ElementType) -> Result<mf::TransferBlock<'_>, Error> {
        let element_type = element_type.to_core()?;
        self.operator.block(element_type).ok_or_else(|| {
            Error::InvalidArgument(format!("transfer has no target block for {element_type:?}"))
        })
    }
}

/// Prepares and applies a transfer in one call.
pub fn transfer_field(
    src: &UMesh,
    field_name: &str,
    tgt: &mut UMesh,
    tgt_field_name: &str,
    method: &TransferMethod,
    default_value: f64,
    nature: FieldNature,
) -> Result<(), Error> {
    let operator = TransferOperator::prepare(src, tgt, method)?;
    operator.apply_update_unchecked(src, field_name, tgt, tgt_field_name, default_value, nature)
}

fn check_space_dimensions(src: &UMesh, tgt: &UMesh) -> Result<usize, Error> {
    let src_space = src.mesh.space_dimension();
    let tgt_space = tgt.mesh.space_dimension();
    if src_space != tgt_space {
        return Err(Error::InvalidArgument(format!(
            "transfers need both meshes in the same space dimension, got {src_space}D and \
             {tgt_space}D"
        )));
    }
    if !(2..=3).contains(&src_space) {
        return Err(Error::InvalidArgument(format!(
            "transfers are only supported in 2D and 3D space, got {src_space}D"
        )));
    }
    Ok(src_space)
}

fn check_support_dimensions(
    src: &UMesh,
    tgt: &UMesh,
    src_support: mf::Support,
    tgt_support: mf::Support,
) -> Result<(), Error> {
    if let mf::Support::Cell(dimension) = src_support
        && let Some(topological) = src.mesh.topological_dimension()
        && dimension != topological
    {
        return Err(Error::InvalidArgument(format!(
            "source cell support dimension {dimension:?} does not match the mesh topological \
             dimension {topological:?}"
        )));
    }
    if let mf::Support::Cell(dimension) = tgt_support
        && let Some(topological) = tgt.mesh.topological_dimension()
        && dimension != topological
    {
        return Err(Error::InvalidArgument(format!(
            "target cell support dimension {dimension:?} does not match the mesh topological \
             dimension {topological:?}"
        )));
    }
    Ok(())
}

fn check_common(src: &UMesh, tgt: &UMesh) -> Result<(mf::Dimension, mf::Dimension, usize), Error> {
    let src_space = check_space_dimensions(src, tgt)?;
    let src_dim = src
        .mesh
        .topological_dimension()
        .ok_or_else(|| Error::InvalidArgument("the source mesh has no elements".to_owned()))?;
    let tgt_dim = tgt
        .mesh
        .topological_dimension()
        .ok_or_else(|| Error::InvalidArgument("the target mesh has no elements".to_owned()))?;
    Ok((src_dim, tgt_dim, src_space))
}

fn check_transfer_preconditions(
    src: &UMesh,
    tgt: &UMesh,
    method: &mf::TransferMethod,
) -> Result<mf::Dimension, Error> {
    let (src_dim, tgt_dim, src_space) = check_common(src, tgt)?;
    if src.mesh.num_elements_of_dim(src_dim) == 0 {
        return Err(Error::InvalidArgument(
            "the source mesh has no cells at its topological dimension".to_owned(),
        ));
    }
    if tgt.mesh.num_elements_of_dim(tgt_dim) == 0 {
        return Err(Error::InvalidArgument(
            "the target mesh has no cells at its topological dimension".to_owned(),
        ));
    }

    match method {
        mf::TransferMethod::ConservativeP0 => {
            if src_dim < tgt_dim {
                return Err(Error::InvalidArgument(
                    "conservative P0 cannot transfer from lower-dimensional source cells to \
                     higher-dimensional target cells"
                        .to_owned(),
                ));
            }
            if src_dim == tgt_dim && (u8::from(src_dim) as usize != src_space) {
                return Err(Error::InvalidArgument(format!(
                    "same-dimensional conservative P0 needs full-dimensional source and target \
                     cells, got topological {src_dim:?} in {src_space}D space"
                )));
            }
        }
        mf::TransferMethod::ConstantPiecewise { .. } => {
            if u8::from(src_dim) as usize != src_space {
                return Err(Error::InvalidArgument(format!(
                    "constant-piecewise needs a full-dimensional source mesh, got topological \
                     {src_dim:?} in {src_space}D space"
                )));
            }
        }
        mf::TransferMethod::InverseDistance { k, exponent } => {
            check_point_method(src_dim, *k, "inverse-distance")?;
            if !exponent.is_finite() || *exponent <= 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "inverse-distance needs a finite, positive exponent, got {exponent}"
                )));
            }
        }
        mf::TransferMethod::MovingLeastSquares { k, .. } => {
            check_point_method(src_dim, *k, "moving least-squares")?;
        }
        _ => {
            return Err(Error::InvalidArgument(
                "this transfer method is not supported by the C++ bindings".to_owned(),
            ));
        }
    }

    Ok(src_dim)
}

fn check_point_method(src_dim: mf::Dimension, k: usize, method: &str) -> Result<(), Error> {
    if src_dim != mf::Dimension::D2 && src_dim != mf::Dimension::D3 {
        return Err(Error::InvalidArgument(format!(
            "{method} needs source cells in 2D or 3D, got topological {src_dim:?}"
        )));
    }
    if k == 0 {
        return Err(Error::InvalidArgument(format!(
            "{method} needs at least one neighbour, got k = 0"
        )));
    }
    Ok(())
}

fn check_field_components(
    field: &mf::FieldView<ndarray::IxDyn>,
    name: &str,
    dimension: mf::Dimension,
) -> Result<(), Error> {
    let mut components: Option<(usize, mf::ElementType)> = None;
    for (element_type, array) in &field.0 {
        if element_type.dimension() != dimension {
            continue;
        }
        let (_, n_components) = FieldComponents::of(array);
        match components {
            Some((expected, first)) if expected != n_components => {
                return Err(Error::InvalidArgument(format!(
                    "source mesh field '{name}' has {expected} components on {first:?} and \
                     {n_components} on {element_type:?}; it needs one shape across every \
                     element type at dimension {} to be transferred",
                    u8::from(dimension)
                )));
            }
            Some(_) => {}
            None => components = Some((n_components, *element_type)),
        }
    }
    Ok(())
}
