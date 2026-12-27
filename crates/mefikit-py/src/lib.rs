//! Python bindings for the `mefikit` crate.
//!
//! This layer is a thin adapter: it converts Python arguments and maps Rust errors. Domain
//! validation, invariants, fallback rules, and algorithms belong in `mefikit`. Binding-specific
//! API policy may live here, but core expression types such as `FieldExpr` must remain context-
//! and target-agnostic.

use pyo3::prelude::*;

mod element;
mod element_ids;
mod pyfield;
mod pyfields;
mod pygradient;
mod pygroups;
mod pymeshfile;
mod pynodefields;
mod pytimeseries;
mod pytransfer;
mod pytransform;
mod pyumesh;
mod select;

#[pymodule]
mod sel {
    #[pymodule_export]
    use super::select::{
        all, bbox, circle, dim, dimensions, exclude_group, group, ids, nbbox, ncircle, nids, nrect,
        nsphere, rect, sphere, types,
    };
}

#[pymodule]
mod transfer {
    #[pymodule_export]
    use super::pytransfer::{
        PyConservativeP0, PyConstantPiecewise, PyInverseDistance, PyMovingLeastSquares, load,
    };
}

#[pymodule]
mod gradient {
    #[pymodule_export]
    use super::pygradient::PyGradient;
}

/// A Python module implemented in Rust. The name of this function must match
/// the `lib.name` setting in the `Cargo.toml`, else Python will not be able to
/// import the module.
#[pymodule]
mod mefipy {
    use pyo3::{prelude::*, types::PyTuple};

    use mefikit::prelude as mf;

    #[pymodule_export]
    use super::sel;

    #[pymodule_export]
    use super::transfer;

    #[pymodule_export]
    use super::gradient;

    #[pymodule_export]
    use super::pytransfer::PyDistanceWeighting;

    #[pymodule_export]
    use super::pymeshfile::{
        PyCgnsBoundaryCondition, PyCgnsFamily, PyCgnsFieldTarget, PyCgnsReadOptions,
        PyCgnsSubRegion, PyCgnsWriteOptions, PyFieldInfo, PyFileStructure, PyMeshFile, PyMeshInfo,
        PyStepInfo, PyTimelinePolicy, PyVtkhdfCellMask, PyVtkhdfPointMask, PyVtkhdfReadOptions,
        PyVtkhdfWriteOptions,
    };

    #[pymodule_export]
    use super::pyumesh::{PyOverlayOperation, PySurfaceOverlay, PyUMesh};

    #[pymodule_export]
    use super::pyfield::PyField;

    #[pymodule_export]
    use super::pyfields::{PyFieldRef, PyFieldsMapping};

    #[pymodule_export]
    use super::pynodefields::{PyNodeFieldRef, PyNodeFieldsMapping};

    #[pymodule_export]
    use super::pytimeseries::{PyTimeSeries, PyTimeSeriesMapping};

    #[pymodule_export]
    use super::pygroups::{PyGroupRef, PyGroupsMapping};

    #[pymodule_export]
    use super::pytransform::{
        PyConformanceReport, PyTransform, aggregate, concat, conformize, is_conform, stitch,
    };

    #[pymodule_export]
    use super::select::{PySelection, PySelectionResult};

    #[pyfunction]
    #[pyo3(signature = (*args))]
    pub fn build_cmesh(args: &Bound<'_, PyTuple>) -> PyResult<PyUMesh> {
        let mut builder = mf::RegularUMeshBuilder::new();
        for arg in args {
            builder = builder.add_axis(arg.extract()?)
        }
        Ok(builder.build().into())
    }

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("C", PyField::centroid())?;
        m.add("X", PyField::x())?;
        m.add("Y", PyField::y())?;
        m.add("Z", PyField::z())?;
        m.add("T", PyField::time())?;

        // m.add("B", PyFieldExpr::barycenter())?;
        m.add("M", PyField::measure())?;
        m.add("Normal", PyField::normal())?;
        m.add("Nx", PyField::nx())?;
        m.add("Ny", PyField::ny())?;
        m.add("Nz", PyField::nz())?;

        Ok(())
    }
}
