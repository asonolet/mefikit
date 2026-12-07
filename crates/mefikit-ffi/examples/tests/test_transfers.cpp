#include <mefikit/mefikit.hpp>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

rust::Box<mefikit::UMesh> make_grid(int n, double lo, double hi) {
  std::vector<double> coords;
  coords.reserve(static_cast<std::size_t>((n + 1) * (n + 1) * 2));
  for (int i = 0; i <= n; ++i) {
    const double x = lo + (hi - lo) * static_cast<double>(i) / n;
    for (int j = 0; j <= n; ++j) {
      const double y = lo + (hi - lo) * static_cast<double>(j) / n;
      coords.push_back(x);
      coords.push_back(y);
    }
  }

  std::vector<std::size_t> conn;
  conn.reserve(static_cast<std::size_t>(n * n * 4));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const std::size_t n0 = static_cast<std::size_t>(i * (n + 1) + j);
      const std::size_t n1 = n0 + 1;
      const std::size_t n2 = n0 + static_cast<std::size_t>(n + 1) + 1;
      const std::size_t n3 = n0 + static_cast<std::size_t>(n + 1);
      conn.insert(conn.end(), {n0, n1, n2, n3});
    }
  }

  auto mesh = mefikit::UMesh::from_coords(
      coords, static_cast<std::size_t>((n + 1) * (n + 1)), 2);
  mesh->add_regular_block(mefikit::ElementType::QUAD4, conn,
                          static_cast<std::size_t>(n * n));
  return mesh;
}

void check_close(double actual, double expected, const char *what) {
  if (std::abs(actual - expected) > 1e-12) {
    throw std::runtime_error(std::string(what) + ": expected " +
                             std::to_string(expected) + ", got " +
                             std::to_string(actual));
  }
}

void check_uniform_transfer(const char *name,
                            const mefikit::TransferOperator &op,
                            mefikit::UMesh &src, mefikit::UMesh &tgt,
                            double default_value) {
  mefikit::apply_update(op, src, "T", tgt, "T_target", default_value,
                        mefikit::FieldNature::Intensive);
  const auto result =
      tgt.field_values("T_target", mefikit::ElementType::QUAD4);
  if (result.size() != 16 * 2) {
    throw std::runtime_error(std::string(name) +
                             ": unexpected target field length");
  }
  for (std::size_t cell = 0; cell < 16; ++cell) {
    check_close(result[2 * cell], 7.0, name);
    check_close(result[2 * cell + 1], 3.0, name);
  }
}

} // namespace

int main() {
  try {
    auto src = make_grid(2, 0.0, 1.0);
    auto tgt = make_grid(4, 0.05, 0.95);

    if (src->num_elements_of_type(mefikit::ElementType::QUAD4) != 4) {
      throw std::runtime_error("source should have four QUAD4 cells");
    }
    if (tgt->num_elements_of_type(mefikit::ElementType::QUAD4) != 16) {
      throw std::runtime_error("target should have sixteen QUAD4 cells");
    }

    // Two components per cell, constant over the source mesh.
    std::vector<double> values;
    for (int cell = 0; cell < 4; ++cell) {
      values.push_back(7.0);
      values.push_back(3.0);
    }
    src->set_field_uniform("T", mefikit::ElementType::QUAD4, 2, values);
    src->validate_structure();

    auto check_method = [&](const char *name,
                            const mefikit::TransferMethod &method) {
      auto op = mefikit::TransferOperator::prepare(*src, *tgt, method);
      check_uniform_transfer(name, *op, *src, *tgt, 0.0);
    };

    check_method("conservative P0", mefikit::conservative_p0());
    check_method("constant piecewise",
                 mefikit::constant_piecewise(mefikit::PointLocation::Centroid));
    check_method("inverse distance", mefikit::inverse_distance(4, 2.0));
    check_method("MLS constant",
                 mefikit::moving_least_squares(
                     4, mefikit::DistanceWeighting::Constant));
    check_method("MLS inverse distance",
                 mefikit::moving_least_squares(
                     4, mefikit::DistanceWeighting::InverseDistance, 2.0));
    check_method("MLS compact support",
                 mefikit::moving_least_squares(
                     4, mefikit::DistanceWeighting::CompactSupport, 2.0));
    check_method("MLS Gaussian",
                 mefikit::moving_least_squares(
                     4, mefikit::DistanceWeighting::Gaussian));

    // One-shot helper.
    auto one_shot = make_grid(4, 0.05, 0.95);
    mefikit::transfer_field(*src, "T", *one_shot, "T_target",
                            mefikit::conservative_p0(), 0.0,
                            mefikit::FieldNature::Intensive);
    const auto one_shot_values =
        one_shot->field_values("T_target", mefikit::ElementType::QUAD4);
    check_close(one_shot_values[0], 7.0, "transfer_field");

    // Node-supported transfer: a constant node field is reproduced on the
    // target node support.
    std::vector<double> node_values(src->used_nodes().size(), 5.0);
    src->set_node_field("T_nodes", 1, node_values);
    auto node_op = mefikit::TransferOperator::prepare_with_support(
        *src, *tgt,
        mefikit::moving_least_squares(4, mefikit::DistanceWeighting::Constant),
        mefikit::node_support(), mefikit::node_support());
    mefikit::apply_update(*node_op, *src, "T_nodes", *tgt, "T_nodes", 0.0,
                          mefikit::FieldNature::Intensive);
    const auto transferred_nodes = tgt->node_field_values("T_nodes");
    if (transferred_nodes.size() != tgt->node_block_ids().size()) {
      throw std::runtime_error("node transfer produced the wrong support size");
    }
    for (double value : transferred_nodes) {
      check_close(value, 5.0, "node transfer");
    }

    // Invalid parameters become rust::Error instead of crossing the FFI as a
    // panic.
    bool rejected = false;
    try {
      mefikit::TransferOperator::prepare(
          *src, *tgt, mefikit::inverse_distance(0, 2.0));
    } catch (const rust::Error &error) {
      rejected = std::string(error.what()).find("k = 0") != std::string::npos;
    }
    if (!rejected) {
      throw std::runtime_error("k = 0 should be rejected with rust::Error");
    }

    // Unsupported point locations are reported instead of reaching the core
    // todo!().
    bool point_rejected = false;
    try {
      mefikit::TransferOperator::prepare(
          *src, *tgt,
          mefikit::constant_piecewise(mefikit::PointLocation::Barycenter));
    } catch (const rust::Error &) {
      point_rejected = true;
    }
    if (!point_rejected) {
      throw std::runtime_error("Barycenter should be rejected with rust::Error");
    }

    // Poly block initialization and field round-trip.
    const std::vector<double> square_coords = {0.0, 0.0, 1.0, 0.0,
                                               1.0, 1.0, 0.0, 1.0};
    const std::vector<std::size_t> polygon = {0, 1, 2, 3};
    const std::vector<std::size_t> offsets = {4};
    auto poly = mefikit::UMesh::from_coords(square_coords, 4, 2);
    poly->add_poly_block(mefikit::ElementType::PGON, polygon, offsets);
    poly->set_field_uniform("P", mefikit::ElementType::PGON, 1, {42.0});
    poly->validate_structure();
    const auto poly_values = poly->field_values(
        "P", mefikit::ElementType::PGON);
    if (poly_values.size() != 1) {
      throw std::runtime_error("unexpected PGON field length");
    }
    check_close(poly_values[0], 42.0, "PGON field value");

    // QPOLY uses the same poly-block API.
    const std::vector<double> qpoly_coords = {
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.5, 0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 0.5,
    };
    const std::vector<std::size_t> qpoly = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<std::size_t> qpoly_offsets = {8};
    auto quadratic = mefikit::UMesh::from_coords(qpoly_coords, 8, 2);
    quadratic->add_poly_block(mefikit::ElementType::QPOLY, qpoly, qpoly_offsets);
    quadratic->set_field_uniform("Q", mefikit::ElementType::QPOLY, 1, {11.0});
    quadratic->validate_structure();
    const auto qpoly_values =
        quadratic->field_values("Q", mefikit::ElementType::QPOLY);
    if (qpoly_values.size() != 1) {
      throw std::runtime_error("unexpected QPOLY field length");
    }
    check_close(qpoly_values[0], 11.0, "QPOLY field value");

    // A field spanning several element types is set in one call.
    const std::vector<double> mixed_coords = {
        0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0,
    };
    auto mixed = mefikit::UMesh::from_coords(mixed_coords, 6, 2);
    mixed->add_regular_block(mefikit::ElementType::QUAD4, {0, 1, 4, 3}, 1);
    mixed->add_regular_block(mefikit::ElementType::TRI3, {1, 2, 5, 1, 5, 4}, 2);
    mefikit::set_field(*mixed, "M", 1,
                       {{mefikit::ElementType::QUAD4, {10.0}},
                        {mefikit::ElementType::TRI3, {20.0, 30.0}}});
    mixed->validate_structure();
    const auto mixed_quad =
        mixed->field_values("M", mefikit::ElementType::QUAD4);
    const auto mixed_tri =
        mixed->field_values("M", mefikit::ElementType::TRI3);
    if (mixed_quad.size() != 1 || mixed_tri.size() != 2) {
      throw std::runtime_error("unexpected mixed field lengths");
    }
    check_close(mixed_quad[0], 10.0, "mixed QUAD4 value");
    check_close(mixed_tri[0], 20.0, "mixed TRI3 value 0");
    check_close(mixed_tri[1], 30.0, "mixed TRI3 value 1");

    bool uniform_rejected = false;
    try {
      mixed->set_field_uniform("U", mefikit::ElementType::QUAD4, 1, {1.0});
    } catch (const rust::Error &) {
      uniform_rejected = true;
    }
    if (!uniform_rejected) {
      throw std::runtime_error(
          "set_field_uniform should reject a multi-block mesh");
    }

    // The checked wrapper rejects aliasing the source as the target.
    auto self_transfer = mefikit::TransferOperator::prepare(
        *src, *src, mefikit::conservative_p0());
    bool alias_rejected = false;
    try {
      mefikit::apply_update(*self_transfer, *src, "T", *src, "T_alias", 0.0,
                            mefikit::FieldNature::Intensive);
    } catch (const std::invalid_argument &) {
      alias_rejected = true;
    }
    if (!alias_rejected) {
      throw std::runtime_error("source/target aliasing should be rejected");
    }

    std::cout << "C++ transfer wrappers: OK\n";
    return 0;
  } catch (const rust::Error &error) {
    std::cerr << "rust::Error: " << error.what() << '\n';
    return 1;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
