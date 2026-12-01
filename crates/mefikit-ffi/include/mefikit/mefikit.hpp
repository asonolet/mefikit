// C++ API for mefikit.
//
// This is a thin binding layer: it converts C++ arguments and results and
// delegates mesh, MED and transfer behaviour to mefikit. It does not validate
// mesh structure or reorder connectivity.
//
//     #include <mefikit/mefikit.hpp>
//
//     auto selection = mefikit::MedSelection::all();
//     auto mesh = mefikit::read_med("case.med", "fluid", *selection);
//     const auto coords = mesh->coords();
//     const auto conn = mesh->regular_connectivity(mefikit::ElementType::TRI3);
//
//     auto tgt = ...;
//     auto transfer =
//         mefikit::Transfer::prepare_conservative_p0(*mesh, *tgt, 0.0);
//     mefikit::apply_update(*transfer, *mesh, "T", *tgt, "T",
//                           mefikit::FieldNature::Intensive);
//     std::vector<double> values =
//         mefikit::field_values(*tgt, "T", mefikit::ElementType::TRI3);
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
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rust/cxx.h"
#include "mefikit-ffi/src/ffi.rs.h"

namespace mefikit {

// Copies a field block into a std::vector. The generated method returns a
// zero-copy slice; this helper is for callers that want an owned copy.
inline std::vector<double> field_values(const UMesh &mesh, const rust::Str &name,
                                        ElementType element_type) {
  const auto values = mesh.field_values(name, element_type);
  return std::vector<double>(values.begin(), values.end());
}

// Copies a regular-connectivity block into a row-major std::vector
// (n_elements x nodes_per_element).
inline std::vector<std::size_t>
regular_connectivity(const UMesh &mesh, ElementType element_type) {
  const auto values = mesh.regular_connectivity(element_type);
  return std::vector<std::size_t>(values.begin(), values.end());
}

// Reads every mesh, field and step from a MED file.
inline rust::Box<MedFile> read_med_file(const rust::Str &path) {
  auto selection = MedSelection::all();
  return MedFile::read(path, *selection);
}

// Reads one named MED mesh with all its fields and steps.
inline rust::Box<UMesh> read_med(const rust::Str &path,
                                 const rust::Str &mesh_name) {
  auto selection = MedSelection::all();
  return read_med(path, mesh_name, *selection);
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
