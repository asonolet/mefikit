//! Fallible conversions from cxx's open enums to mefikit's closed enums.

use std::fmt::{self, Debug, Formatter};

use mefikit::io::MedWriteMode as CoreMedWriteMode;
use mefikit::mesh::Dimension as CoreDimension;
use mefikit::mesh::ElementType as CoreElementType;
use mefikit::tools::FieldNature as CoreFieldNature;
use mefikit::tools::PointLocation as CorePointLocation;
use mefikit::tools::TransferMethod as CoreTransferMethod;
use mefikit::tools::meshless::DistanceWeighting as CoreDistanceWeighting;

use crate::ffi::Error;
use crate::ffi::bridge::{
    Dimension, DistanceWeighting, ElementType, FieldNature, MedWriteMode, OptionalDimension,
    PointLocation, TransferMethod, TransferMethodKind,
};

macro_rules! mirrored_enum {
    (
        $bridge:ty => $core:ty,
        variants { $($bridge_var:ident => $core_var:ident),* $(,)? }
    ) => {
        impl $bridge {
            /// Converts a value received from C++.
            pub fn to_core(self) -> Result<$core, Error> {
                match self.repr {
                    $(repr if repr == Self::$bridge_var.repr => Ok(<$core>::$core_var),)*
                    repr => Err(Error::InvalidArgument(format!(
                        concat!(stringify!($bridge), " discriminant {} is unknown"),
                        repr,
                    ))),
                }
            }
        }

        impl Debug for $bridge {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                match self.to_core() {
                    Ok(value) => Debug::fmt(&value, f),
                    Err(_) => write!(f, concat!(stringify!($bridge), "({})"), self.repr),
                }
            }
        }
    };
}

mirrored_enum! {
    ElementType => CoreElementType,
    variants {
        VERTEX => VERTEX,
        SEG2 => SEG2,
        SEG3 => SEG3,
        SEG4 => SEG4,
        PLINE => PLINE,
        TRI3 => TRI3,
        TRI6 => TRI6,
        TRI7 => TRI7,
        QUAD4 => QUAD4,
        QUAD8 => QUAD8,
        QUAD9 => QUAD9,
        PGON => PGON,
        QPOLY => QPOLY,
        TET4 => TET4,
        TET10 => TET10,
        HEX8 => HEX8,
        HEX21 => HEX21,
        WEDGE6 => WEDGE6,
        WEDGE15 => WEDGE15,
        PHED => PHED,
    }
}

mirrored_enum! {
    FieldNature => CoreFieldNature,
    variants {
        Intensive => Intensive,
        Extensive => Extensive,
    }
}

mirrored_enum! {
    Dimension => CoreDimension,
    variants {
        D0 => D0,
        D1 => D1,
        D2 => D2,
        D3 => D3,
    }
}

mirrored_enum! {
    MedWriteMode => CoreMedWriteMode,
    variants {
        Create => Create,
        Overwrite => Overwrite,
        Update => Update,
    }
}

mirrored_enum! {
    PointLocation => CorePointLocation,
    variants {
        Centroid => Centroid,
        Barycenter => Barycenter,
        StrictInterior => StrictInterior,
    }
}

impl From<CoreDimension> for Dimension {
    fn from(dimension: CoreDimension) -> Self {
        match dimension {
            CoreDimension::D0 => Self::D0,
            CoreDimension::D1 => Self::D1,
            CoreDimension::D2 => Self::D2,
            CoreDimension::D3 => Self::D3,
        }
    }
}

impl OptionalDimension {
    /// Converts a core optional dimension into its C++ mirror.
    #[must_use]
    pub fn from_core(dimension: Option<CoreDimension>) -> Self {
        match dimension {
            None => Self::Unknown,
            Some(CoreDimension::D0) => Self::D0,
            Some(CoreDimension::D1) => Self::D1,
            Some(CoreDimension::D2) => Self::D2,
            Some(CoreDimension::D3) => Self::D3,
        }
    }
}

impl Debug for OptionalDimension {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self.repr {
            repr if repr == Self::Unknown.repr => "Unknown",
            repr if repr == Self::D0.repr => "D0",
            repr if repr == Self::D1.repr => "D1",
            repr if repr == Self::D2.repr => "D2",
            repr if repr == Self::D3.repr => "D3",
            repr => return write!(f, "OptionalDimension({repr})"),
        })
    }
}

impl ElementType {
    /// Rebuilds an element type from the raw discriminant used in flat block
    /// lists.
    pub fn from_code(code: u8) -> Result<Self, Error> {
        match code {
            code if code == Self::VERTEX.repr => Ok(Self::VERTEX),
            code if code == Self::SEG2.repr => Ok(Self::SEG2),
            code if code == Self::SEG3.repr => Ok(Self::SEG3),
            code if code == Self::SEG4.repr => Ok(Self::SEG4),
            code if code == Self::PLINE.repr => Ok(Self::PLINE),
            code if code == Self::TRI3.repr => Ok(Self::TRI3),
            code if code == Self::TRI6.repr => Ok(Self::TRI6),
            code if code == Self::TRI7.repr => Ok(Self::TRI7),
            code if code == Self::QUAD4.repr => Ok(Self::QUAD4),
            code if code == Self::QUAD8.repr => Ok(Self::QUAD8),
            code if code == Self::QUAD9.repr => Ok(Self::QUAD9),
            code if code == Self::PGON.repr => Ok(Self::PGON),
            code if code == Self::QPOLY.repr => Ok(Self::QPOLY),
            code if code == Self::TET4.repr => Ok(Self::TET4),
            code if code == Self::TET10.repr => Ok(Self::TET10),
            code if code == Self::HEX8.repr => Ok(Self::HEX8),
            code if code == Self::HEX21.repr => Ok(Self::HEX21),
            code if code == Self::WEDGE6.repr => Ok(Self::WEDGE6),
            code if code == Self::WEDGE15.repr => Ok(Self::WEDGE15),
            code if code == Self::PHED.repr => Ok(Self::PHED),
            code => Err(Error::InvalidArgument(format!(
                "ElementType discriminant {code} is unknown"
            ))),
        }
    }

    /// Converts a mefikit element type into its C++ mirror.
    #[must_use]
    pub fn from_core(element_type: CoreElementType) -> Self {
        match element_type {
            CoreElementType::VERTEX => Self::VERTEX,
            CoreElementType::SEG2 => Self::SEG2,
            CoreElementType::SEG3 => Self::SEG3,
            CoreElementType::SEG4 => Self::SEG4,
            CoreElementType::PLINE => Self::PLINE,
            CoreElementType::TRI3 => Self::TRI3,
            CoreElementType::TRI6 => Self::TRI6,
            CoreElementType::TRI7 => Self::TRI7,
            CoreElementType::QUAD4 => Self::QUAD4,
            CoreElementType::QUAD8 => Self::QUAD8,
            CoreElementType::QUAD9 => Self::QUAD9,
            CoreElementType::PGON => Self::PGON,
            CoreElementType::QPOLY => Self::QPOLY,
            CoreElementType::TET4 => Self::TET4,
            CoreElementType::TET10 => Self::TET10,
            CoreElementType::HEX8 => Self::HEX8,
            CoreElementType::HEX21 => Self::HEX21,
            CoreElementType::WEDGE6 => Self::WEDGE6,
            CoreElementType::WEDGE15 => Self::WEDGE15,
            CoreElementType::PHED => Self::PHED,
            other => panic!("no C++ mirror for mefikit element type {other:?}"),
        }
    }
}

impl Debug for DistanceWeighting {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self.repr {
            repr if repr == Self::Constant.repr => "Constant",
            repr if repr == Self::InverseDistance.repr => "InverseDistance",
            repr if repr == Self::CompactSupport.repr => "CompactSupport",
            repr if repr == Self::Gaussian.repr => "Gaussian",
            repr => return write!(f, "DistanceWeighting({repr})"),
        })
    }
}

impl DistanceWeighting {
    /// Converts a C++ weighting choice and its optional exponent.
    ///
    /// `exponent` is ignored by the constant and Gaussian kernels.
    pub fn to_core(self, exponent: f64) -> Result<CoreDistanceWeighting, Error> {
        let positive_exponent = |name: &str| {
            if exponent.is_finite() && exponent > 0.0 {
                Ok(exponent)
            } else {
                Err(Error::InvalidArgument(format!(
                    "{name} weighting needs a finite, positive exponent, got {exponent}"
                )))
            }
        };

        match self {
            Self::Constant => Ok(CoreDistanceWeighting::Constant),
            Self::InverseDistance => Ok(CoreDistanceWeighting::InverseDistance {
                exponent: positive_exponent("inverse-distance")?,
            }),
            Self::CompactSupport => Ok(CoreDistanceWeighting::CompactSupport {
                exponent: positive_exponent("compact-support")?,
            }),
            Self::Gaussian => Ok(CoreDistanceWeighting::Gaussian),
            other => Err(Error::InvalidArgument(format!(
                "DistanceWeighting discriminant {} is unknown",
                other.repr
            ))),
        }
    }
}

impl Debug for TransferMethodKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self.repr {
            repr if repr == Self::ConstantPiecewise.repr => "ConstantPiecewise",
            repr if repr == Self::ConservativeP0.repr => "ConservativeP0",
            repr if repr == Self::InverseDistance.repr => "InverseDistance",
            repr if repr == Self::MovingLeastSquares.repr => "MovingLeastSquares",
            repr => return write!(f, "TransferMethodKind({repr})"),
        })
    }
}

impl TransferMethod {
    /// Converts the generic C++ method description into a mefikit method.
    pub fn to_core(self) -> Result<CoreTransferMethod, Error> {
        let Self {
            kind,
            point_location,
            k,
            exponent,
            weighting,
        } = self;

        let kind = kind.repr;
        if kind == TransferMethodKind::ConstantPiecewise.repr {
            let point_location = point_location.to_core()?;
            return match point_location {
                CorePointLocation::Centroid => Ok(CoreTransferMethod::ConstantPiecewise {
                    point_location: CorePointLocation::Centroid,
                }),
                CorePointLocation::Barycenter => Err(unsupported_point_location("Barycenter")),
                CorePointLocation::StrictInterior => {
                    Err(unsupported_point_location("StrictInterior"))
                }
                _ => Err(Error::InvalidArgument(
                    "PointLocation discriminant is unknown".to_owned(),
                )),
            };
        }
        if kind == TransferMethodKind::ConservativeP0.repr {
            return Ok(CoreTransferMethod::ConservativeP0);
        }
        if kind == TransferMethodKind::InverseDistance.repr {
            return Ok(CoreTransferMethod::InverseDistance { k, exponent });
        }
        if kind == TransferMethodKind::MovingLeastSquares.repr {
            return Ok(CoreTransferMethod::MovingLeastSquares {
                k,
                weighting: weighting.to_core(exponent)?,
            });
        }
        Err(Error::InvalidArgument(format!(
            "TransferMethodKind discriminant {kind} is unknown"
        )))
    }
}

fn unsupported_point_location(name: &str) -> Error {
    Error::InvalidArgument(format!(
        "PointLocation::{name} is not implemented by mefikit; use PointLocation::Centroid"
    ))
}
