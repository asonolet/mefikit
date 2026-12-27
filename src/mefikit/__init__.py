import importlib.util
import sys
from enum import IntFlag

from . import data as data
from . import io
from .mefipy import (
    C,
    CgnsBoundaryCondition,
    CgnsFamily,
    CgnsFieldTarget,
    CgnsReadOptions,
    CgnsSubRegion,
    CgnsWriteOptions,
    ConformanceReport,
    DistanceWeighting,
    Field,
    FieldInfo,
    FieldRef,
    FieldsMapping,
    FileStructure,
    GroupRef,
    GroupsMapping,
    M,
    MeshFile,
    MeshInfo,
    NodeFieldRef,
    NodeFieldsMapping,
    Normal,
    Nx,
    Ny,
    Nz,
    OverlayOperation,
    Selection,
    SelectionResult,
    StepInfo,
    SurfaceOverlay,
    T,
    TimelinePolicy,
    TimeSeries,
    TimeSeriesMapping,
    Transform,
    UMesh,
    VtkhdfCellMask,
    VtkhdfPointMask,
    VtkhdfReadOptions,
    VtkhdfWriteOptions,
    X,
    Y,
    Z,
    aggregate,
    build_cmesh,
    concat,
    conformize,
    gradient,
    is_conform,
    sel,
    stitch,
    transfer,
)
from .mpi import DistributedConservativeP0 as DistributedConservativeP0
from .mpi import distributed as distributed

ConstantPiecewise = transfer.ConstantPiecewise
MovingLeastSquares = transfer.MovingLeastSquares
InverseDistance = transfer.InverseDistance
ConservativeP0 = transfer.ConservativeP0

transfer.DistributedConservativeP0 = DistributedConservativeP0
transfer.distributed = distributed
transfer.__all__ = [
    "ConservativeP0",
    "ConstantPiecewise",
    "DistributedConservativeP0",
    "InverseDistance",
    "MovingLeastSquares",
    "distributed",
    "load",
]

Gradient = gradient.Gradient

# The PyO3 submodules are attributes of the extension module. Register them
# under the package name as well so `import mefikit.transfer` (and the matching
# `.pyi` stubs) works like a regular package submodule.
sys.modules[f"{__name__}.gradient"] = gradient
sys.modules[f"{__name__}.sel"] = sel
sys.modules[f"{__name__}.transfer"] = transfer
del sys


class ConformanceChecks(IntFlag):
    """Which checks :func:`is_conform` runs.

    ``FAST`` runs the structural and per-cell checks; ``FULL`` adds the expensive
    cell-pair searches.
    """

    NONE = 0
    TOPOLOGY = 1
    BUTTERFLY = 2
    INTERSECTIONS = 4
    FACE_OVERLAP = 8
    FAST = TOPOLOGY | BUTTERFLY
    FULL = TOPOLOGY | BUTTERFLY | INTERSECTIONS | FACE_OVERLAP


def has(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


if has("meshio") and has("medcoupling") and has("pyvista"):
    io.install_conversions()
del io

__all__ = (
    "C",
    "CgnsBoundaryCondition",
    "CgnsFamily",
    "CgnsFieldTarget",
    "CgnsReadOptions",
    "CgnsSubRegion",
    "CgnsWriteOptions",
    "ConformanceChecks",
    "ConformanceReport",
    "ConservativeP0",
    "ConstantPiecewise",
    "DistanceWeighting",
    "DistributedConservativeP0",
    "Field",
    "FieldInfo",
    "FieldRef",
    "FieldsMapping",
    "FileStructure",
    "Gradient",
    "GroupRef",
    "GroupsMapping",
    "InverseDistance",
    "M",
    "MeshFile",
    "MeshInfo",
    "MovingLeastSquares",
    "NodeFieldRef",
    "NodeFieldsMapping",
    "Normal",
    "Nx",
    "Ny",
    "Nz",
    "OverlayOperation",
    "Selection",
    "SelectionResult",
    "StepInfo",
    "SurfaceOverlay",
    "T",
    "TimeSeries",
    "TimeSeriesMapping",
    "TimelinePolicy",
    "Transform",
    "UMesh",
    "VtkhdfCellMask",
    "VtkhdfPointMask",
    "VtkhdfReadOptions",
    "VtkhdfWriteOptions",
    "X",
    "Y",
    "Z",
    "aggregate",
    "build_cmesh",
    "concat",
    "conformize",
    "data",
    "distributed",
    "gradient",
    "is_conform",
    "sel",
    "stitch",
    "transfer",
)
