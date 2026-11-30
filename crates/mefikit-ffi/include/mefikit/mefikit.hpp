// Minimal C++ API for mefikit.
//
// Exposes mesh initialization and all four transfer methods:
//
//     #include <mefikit/mefikit.hpp>
//
//     auto src = mefikit::UMesh::from_coords(coords, n_nodes, 2);
//     src->add_regular_block(mefikit::ElementType::QUAD4, conn, n_cells);
//     src->set_field("T", mefikit::ElementType::QUAD4, 1, values);
//
//     auto tgt = ...;
//     auto transfer = mefikit::Transfer::prepare_conservative_p0(*src, *tgt, 0.0);
//     mefikit::apply_update(*transfer, *src, "T", *tgt, "T",
//                           mefikit::FieldNature::Intensive);
//     std::vector<double> result =
//         mefikit::field_values(*tgt, "T", mefikit::ElementType::QUAD4);
//
// Other constructors are `prepare_constant_piecewise`,
// `prepare_inverse_distance` and `prepare_moving_least_squares`.
//
// Every fallible call throws `rust::Error`; the checked `apply_update` wrapper
// throws `std::invalid_argument` when source and target are the same mesh.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rust/cxx.h"
#include "mefikit-ffi/src/ffi.rs.h"

namespace mefikit {

// cxx returns a `rust::Vec` from the bridge. This helper copies it into a
// `std::vector` so callers do not need to depend on cxx's container type.
inline std::vector<double> field_values(const UMesh &mesh, const rust::Str &name,
                                        ElementType element_type) {
  const rust::Vec<double> values = mesh.field_values(name, element_type);
  return std::vector<double>(values.begin(), values.end());
}

// Checked entry point for applying a prepared transfer. The raw bridge method
// takes the target by mutable reference, so passing the same mesh as source and
// target would create aliased Rust references. Reject that case here.
inline void apply_update(const Transfer &transfer, const UMesh &src,
                         const rust::Str &field_name, UMesh &tgt,
                         const rust::Str &tgt_field_name, FieldNature nature) {
  if (&src == &tgt) {
    throw std::invalid_argument(
        "source and target meshes must be distinct objects");
  }
  transfer.apply_update_unchecked(src, field_name, tgt, tgt_field_name,
                                  nature);
}

} // namespace mefikit
