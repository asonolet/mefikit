// C++ API for mefikit.
//
// This is a thin binding layer: it converts C++ arguments and results and
// delegates mesh, MED and transfer behaviour to mefikit. It does not add mesh
// algorithms or reorder connectivity.
//
//     #include <mefikit/mefikit.hpp>
//
//     auto mesh = mefikit::UMesh::read("mesh.med");
//     mesh->validate_structure();
//     const auto coords = mesh->coords();
//     const auto conn = mesh->regular_connectivity(mefikit::ElementType::TRI3);
//
//     auto tgt = ...;
//     auto op = mefikit::TransferOperator::prepare(
//         *mesh, *tgt, mefikit::conservative_p0());
//     mefikit::apply_update(*op, *mesh, "T", *tgt, "T", 0.0,
//                           mefikit::FieldNature::Intensive);
//     const auto indices = op->source_indices(mefikit::ElementType::TRI3);
//
// Borrowed slices
// ---------------
// coords(), regular_connectivity(), poly_connectivity_data(),
// poly_connectivity_offsets(), field_values() and the transfer matrix arrays
// return zero-copy views into the Rust object. They are invalidated by any
// mutable operation on that object, and by destruction. cxx cannot express
// that lifetime in C++, so the caller must not keep them across mutations.
//
// Connectivity order
// ------------------
// Connectivity is returned in mefikit's internal, VTK-like element order.
// MED-specific node permutations are applied while reading and writing and must
// be undone by the caller when converting to a TRUST representation.
//
// Errors
// ------
// Fallible calls throw `rust::Error`; read `what()` for the message. The
// checked `apply_update` wrapper throws `std::invalid_argument` when source and
// target are the same mesh.
//
// Node fields
// -----------
// A mesh may carry optional node fields, stored as per-node arrays (one value
// per used node, in ascending node order). They are not geometric blocks.
// used_nodes() returns the support ids; set_node_field() expects a row-major
// `used_nodes().size() * n_components` array. node_block_ids() returns the
// current support, or an empty vector when no node fields exist. MED writes
// such fields as ON_NODES data, filling unused coordinates with NaN. Node
// fields are accessed by name through node_field_names() / node_field_values().
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "rust/cxx.h"
#include "mefikit-ffi/src/ffi.rs.h"

namespace mefikit {

// One element type's values in a multi-block field.
struct BlockSpec {
  ElementType element_type;
  std::vector<double> values;
};

// Sets a field over every element type of one dimension. `blocks` must name
// exactly the mesh's element types at that dimension, and every block must
// carry num_elements_of_type(et) * n_components values in row-major order.
inline void set_field(UMesh &mesh, const rust::Str &name,
                      std::size_t n_components,
                      std::initializer_list<BlockSpec> blocks) {
  std::vector<std::uint8_t> element_types;
  element_types.reserve(blocks.size());
  std::vector<double> values;
  for (const BlockSpec &block : blocks) {
    element_types.push_back(static_cast<std::uint8_t>(block.element_type));
    values.insert(values.end(), block.values.begin(), block.values.end());
  }
  ::mefikit::set_field(mesh, name, element_types, n_components, values);
}

// Factories for the generic TransferMethod descriptor. Fill the struct by hand
// only if you know which fields each variant reads.
inline TransferMethod constant_piecewise(PointLocation point_location) {
  TransferMethod method{};
  method.kind = TransferMethodKind::ConstantPiecewise;
  method.point_location = point_location;
  method.k = 0;
  method.exponent = 0.0;
  method.weighting = DistanceWeighting::Constant;
  return method;
}

inline TransferMethod conservative_p0() {
  TransferMethod method{};
  method.kind = TransferMethodKind::ConservativeP0;
  method.point_location = PointLocation::Centroid;
  method.k = 0;
  method.exponent = 0.0;
  method.weighting = DistanceWeighting::Constant;
  return method;
}

inline TransferMethod inverse_distance(std::size_t k, double exponent = 2.0) {
  TransferMethod method{};
  method.kind = TransferMethodKind::InverseDistance;
  method.point_location = PointLocation::Centroid;
  method.k = k;
  method.exponent = exponent;
  method.weighting = DistanceWeighting::Constant;
  return method;
}

inline TransferMethod moving_least_squares(std::size_t k,
                                           DistanceWeighting weighting,
                                           double exponent = 2.0) {
  TransferMethod method{};
  method.kind = TransferMethodKind::MovingLeastSquares;
  method.point_location = PointLocation::Centroid;
  method.k = k;
  method.exponent = exponent;
  method.weighting = weighting;
  return method;
}

// Source/target support for TransferOperator::prepare_with_support().
inline Support cell_support(Dimension dimension) {
  return Support{SupportKind::Cell, dimension};
}

inline Support node_support() { return Support{SupportKind::Node, Dimension::D0}; }

// Checked entry point for applying a prepared transfer. The raw bridge method
// takes the target by mutable reference, so passing the same mesh as source and
// target would create aliased Rust references. Reject that case here.
inline void apply_update(const TransferOperator &op, const UMesh &src,
                         const rust::Str &field_name, UMesh &tgt,
                         const rust::Str &tgt_field_name, double default_value,
                         FieldNature nature) {
  if (&src == &tgt) {
    throw std::invalid_argument(
        "source and target meshes must be distinct objects");
  }
  op.apply_update_unchecked(src, field_name, tgt, tgt_field_name, default_value,
                            nature);
}

} // namespace mefikit
