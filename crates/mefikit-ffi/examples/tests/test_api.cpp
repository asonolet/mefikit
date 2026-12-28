#include <mefikit/mefikit.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const char *what) {
  if (!condition) {
    throw std::runtime_error(what);
  }
}

void check_close(double actual, double expected, const char *what) {
  if (std::abs(actual - expected) > 1e-12) {
    throw std::runtime_error(std::string(what) + ": expected " +
                             std::to_string(expected) + ", got " +
                             std::to_string(actual));
  }
}

// Twice the signed area of the first 2D cell; positive means counter-clockwise.
double signed_area2(const mefikit::UMesh &mesh, mefikit::ElementType type) {
  const auto coords = mesh.coords();
  const auto conn = mesh.regular_connectivity(type);
  const std::size_t n = mefikit::nodes_per_element(type);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t a = conn[i];
    const std::size_t b = conn[(i + 1) % n];
    sum += coords[2 * a] * coords[2 * b + 1] -
           coords[2 * b] * coords[2 * a + 1];
  }
  return sum;
}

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
      conn.insert(conn.end(),
                  {n0, n0 + 1, n0 + static_cast<std::size_t>(n + 1) + 1,
                   n0 + static_cast<std::size_t>(n + 1)});
    }
  }

  auto mesh = mefikit::UMesh::from_coords(
      coords, static_cast<std::size_t>((n + 1) * (n + 1)), 2);
  mesh->add_regular_block(mefikit::ElementType::QUAD4, conn,
                          static_cast<std::size_t>(n * n));
  return mesh;
}

bool contains(const rust::Vec<rust::String> &names, const std::string &name) {
  for (const rust::String &value : names) {
    if (static_cast<std::string>(value) == name) {
      return true;
    }
  }
  return false;
}

std::vector<std::size_t> ids_of(const rust::Vec<std::size_t> &values) {
  return std::vector<std::size_t>(values.begin(), values.end());
}

std::string temp_path(const char *suffix, const char *extension) {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  return (std::filesystem::temp_directory_path() /
          ("mefikit_ffi_" + std::to_string(stamp) + suffix + extension))
      .string();
}

std::string temp_med_path(const char *suffix) {
  return temp_path(suffix, ".med");
}

struct TempFile {
  std::string path;
  ~TempFile() {
    std::error_code error;
    std::filesystem::remove(path, error);
  }
};

void test_mesh_accessors_and_med() {
  auto mesh = make_grid(2, 0.0, 1.0);
  mesh->set_field_uniform("pressure", mefikit::ElementType::QUAD4, 1,
                  {1.0, 2.0, 3.0, 4.0});
  mesh->set_field_uniform("temperature_step_0_time_0",
                          mefikit::ElementType::QUAD4, 1,
                          {10.0, 10.0, 10.0, 10.0});
  mesh->set_field_uniform("temperature_step_1_time_0.5",
                          mefikit::ElementType::QUAD4, 1,
                          {20.0, 20.0, 20.0, 20.0});

  mesh->add_group("wall", mefikit::ElementType::QUAD4, {0, 2});
  mesh->add_group("extra", mefikit::ElementType::QUAD4, {1, 3});

  check(mesh->num_nodes() == 9, "num_nodes");
  check(mesh->num_elements() == 4, "num_elements");
  check(mesh->space_dimension() == 2, "space_dimension");
  check(mesh->topological_dimension() == mefikit::Dimension::D2,
        "topological_dimension");
  check(!mesh->is_empty(), "mesh should not be empty");
  check(mesh->num_elements_of_type(mefikit::ElementType::QUAD4) == 4,
        "num_elements_of_type(QUAD4)");
  check(mesh->num_elements_of_type(mefikit::ElementType::TRI3) == 0,
        "num_elements_of_type(TRI3)");

  const rust::Vec<mefikit::ElementType> types = mesh->element_types();
  check(types.size() == 1 && types[0] == mefikit::ElementType::QUAD4,
        "element_types");

  const auto coords = mesh->coords();
  check(coords.size() == 18, "coords size");
  check_close(coords[0], 0.0, "first x");
  check_close(coords[1], 0.0, "first y");
  check_close(coords[16], 1.0, "last x");
  check_close(coords[17], 1.0, "last y");

  check(mefikit::nodes_per_element(mefikit::ElementType::QUAD4) == 4,
        "nodes_per_element(QUAD4)");
  check(mefikit::nodes_per_element(mefikit::ElementType::PGON) == 0,
        "nodes_per_element(PGON)");

  const auto conn = mesh->regular_connectivity(mefikit::ElementType::QUAD4);
  check(conn.size() == 16, "regular connectivity size");
  check(conn[0] == 0 && conn[1] == 1 && conn[2] == 4 && conn[3] == 3,
        "first QUAD4 connectivity");

  auto poly = mefikit::UMesh::from_coords(
      std::vector<double>{0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0}, 4, 2);
  poly->add_poly_block(mefikit::ElementType::PGON, {0, 1, 2, 3}, {4});
  const auto poly_data =
      poly->poly_connectivity_data(mefikit::ElementType::PGON);
  const auto poly_offsets =
      poly->poly_connectivity_offsets(mefikit::ElementType::PGON);
  check(poly_data.size() == 4 && poly_offsets.size() == 1 &&
            poly_offsets[0] == 4,
        "poly connectivity");
  check(poly_data[0] == 0 && poly_data[3] == 3, "poly connectivity values");

  check(contains(mesh->group_names(), "wall"), "group_names contains wall");
  check(contains(mesh->group_names(), "extra"), "group_names contains extra");
  check(ids_of(mesh->group_ids("wall", mefikit::ElementType::QUAD4)) ==
            std::vector<std::size_t>({0, 2}),
        "wall group ids");
  const rust::Vec<rust::String> wall =
      mesh->element_groups(mefikit::ElementType::QUAD4, 0);
  check(contains(wall, "wall"), "element_groups");

  mesh->add_group("added", mefikit::ElementType::QUAD4, {3});
  check(ids_of(mesh->group_ids("added", mefikit::ElementType::QUAD4)) ==
            std::vector<std::size_t>({3}),
        "added group ids");
  mesh->remove_group("added", mefikit::ElementType::QUAD4, {3});
  check(mesh->group_ids("added", mefikit::ElementType::QUAD4).empty(),
        "removed group ids");
  mesh->delete_group("added");
  check(!contains(mesh->group_names(), "added"), "delete_group");

  check(contains(mesh->field_names(), "pressure"), "field_names");
  const mefikit::FieldInfo pressure_info =
      mesh->field_info("pressure", mefikit::ElementType::QUAD4);
  check(pressure_info.n_elements == 4 && pressure_info.n_components == 1,
        "pressure field_info");
  const auto pressure = mesh->field_values("pressure",
                                           mefikit::ElementType::QUAD4);
  check(pressure.size() == 4, "pressure field size");
  check_close(pressure[0], 1.0, "pressure[0]");
  check_close(pressure[3], 4.0, "pressure[3]");

  const rust::Vec<mefikit::TimeSeriesInfo> series =
      mesh->time_series_bases();
  check(series.size() == 1, "time_series_bases size");
  check(static_cast<std::string>(series[0].base) == "temperature",
        "time series base");
  check(series[0].dimension == mefikit::Dimension::D2,
        "time series dimension");
  const rust::Vec<mefikit::TimeStepInfo> steps =
      mesh->time_steps("temperature");
  check(steps.size() == 2, "time_steps size");
  check(steps[0].step == 0 && steps[1].step == 1, "time step numbers");
  check_close(steps[1].time, 0.5, "time step time");
  check(mesh->next_step("temperature", mefikit::Dimension::D2) == 2,
        "next_step");

  TempFile file{temp_med_path("_roundtrip")};
  mefikit::MeshFile::write_mesh(file.path, "fluid", mefikit::WriteMode::Overwrite,
                     *mesh);

  auto structure = mefikit::MeshFile::inspect(file.path);
  check(contains(structure->mesh_names(), "fluid"), "MED mesh name");
  check(contains(structure->field_names(), "pressure"), "MED pressure");
  check(contains(structure->field_names(), "temperature"), "MED temperature");
  check(structure->meshes().size() == 1, "MED mesh metadata count");
  check(structure->fields().size() == 2, "MED field metadata count");

  const mefikit::MeshInfo info = structure->mesh("fluid");
  check(info.space_dimension == 2 && info.num_nodes == 9 &&
            info.num_cells == 4,
        "MED mesh info");
  check(info.element_types.size() == 1 &&
            static_cast<std::string>(info.element_types[0].name) == "QUAD4" &&
            info.element_types[0].count == 4,
        "mesh element types");
  check(info.groups.size() == 2, "MED groups");

  const mefikit::FileFieldInfo pressure_field = structure->field("pressure");
  check(pressure_field.dimension == mefikit::OptionalDimension::D2,
        "field dimension");
  check(pressure_field.components == 1, "field components");
  check(!pressure_field.is_series && pressure_field.steps.empty(),
        "static field has no steps");
  const mefikit::FileFieldInfo temperature_field =
      structure->field("temperature");
  check(temperature_field.is_series, "time-series field flag");
  check(temperature_field.steps.size() == 2, "time-series steps");
  check(temperature_field.steps[0].index == 0 &&
            temperature_field.steps[1].index == 1,
        "field step indices");
  check_close(temperature_field.steps[1].time, 0.5, "field step time");

  auto geometry_selection = mefikit::MeshSelection::none();
  auto geometry = mefikit::MeshFile::read_mesh(file.path, "fluid", *geometry_selection);
  check(geometry->field_names().empty(), "geometry-only fields");
  check(contains(geometry->group_names(), "wall"), "geometry-only groups");
  check(geometry->num_elements() == 4, "geometry-only elements");

  auto empty_selection = mefikit::MeshSelection::none();
  auto unlisted = mefikit::MeshFile::read_mesh(file.path, "fluid", *empty_selection);
  check(unlisted->field_names().empty(), "geometry-only mesh fields");

  auto pressure_selection = mefikit::MeshSelection::none();
  pressure_selection->add_field_all("pressure");
  auto partial = mefikit::MeshFile::read_mesh(file.path, "fluid", *pressure_selection);
  check(contains(partial->field_names(), "pressure"), "selected field");
  check(!contains(partial->field_names(), "temperature"),
        "unselected field");

  auto loaded_selection = mefikit::MeshSelection::all();
  auto loaded = mefikit::MeshFile::read_mesh(file.path, "fluid", *loaded_selection);
  check(contains(loaded->field_names(), "pressure"), "loaded field names");
  const auto loaded_pressure =
      loaded->field_values("pressure", mefikit::ElementType::QUAD4);
  check(loaded_pressure.size() == 4, "loaded pressure size");
  check_close(loaded_pressure[2], 3.0, "loaded pressure value");

  auto container_selection = mefikit::FileSelection::all();
  auto container = mefikit::MeshFile::read(file.path, *container_selection);
  check(container->len() == 1 && container->contains("fluid"),
        "MED container keys");
  check(container->keys().size() == 1, "MED container key count");
  {
    const mefikit::UMesh &fluid = container->mesh("fluid");
    check(fluid.num_elements() == 4, "MED container mesh");
  }
  {
    mefikit::UMesh &fluid = container->mesh_mut("fluid");
    fluid.set_field_uniform("pressure", mefikit::ElementType::QUAD4, 1,
                            {9.0, 9.0, 9.0, 9.0});
  }
  {
    const mefikit::UMesh &fluid = container->mesh("fluid");
    const auto values =
        fluid.field_values("pressure", mefikit::ElementType::QUAD4);
    check_close(values[0], 9.0, "MED container mutable mesh");
  }
  auto copied = mefikit::MeshFile::empty();
  check(copied->is_empty(), "empty MED container");
  copied->insert("copy", *mesh);
  auto plain = make_grid(1, 0.0, 1.0);
  copied->insert("plain", *plain);
  check(copied->contains("copy") && copied->contains("plain"),
        "MED container insert");

  TempFile copy_file{temp_med_path("_copy")};
  copied->write(copy_file.path, mefikit::WriteMode::Overwrite);
  auto copy_structure = mefikit::MeshFile::inspect(copy_file.path);
  check(contains(copy_structure->mesh_names(), "copy") &&
            contains(copy_structure->mesh_names(), "plain"),
        "written MED container");
  copied->remove("copy");
  copied->remove("plain");
  check(copied->is_empty(), "MED container remove");

  // Generic single-mesh read/write.
  TempFile generic_file{temp_med_path("_generic")};
  mesh->write(generic_file.path);
  auto reread = mefikit::UMesh::read(generic_file.path);
  reread->validate_structure();
  check(reread->num_elements() == 4, "generic UMesh read/write");
  check(contains(reread->field_names(), "pressure"),
        "generic UMesh field round-trip");
}

void test_transfer_matrix() {
  auto src = make_grid(2, 0.0, 1.0);
  auto tgt = make_grid(4, 0.05, 0.95);
  auto transfer = mefikit::TransferOperator::prepare(
      *src, *tgt, mefikit::conservative_p0());

  check(transfer->source_dimension() == mefikit::Dimension::D2,
        "transfer source dimension");
  check(transfer->target_dimension() == mefikit::Dimension::D2,
        "transfer target dimension");

  const rust::Vec<mefikit::SourceBlockInfo> source_blocks =
      transfer->source_blocks();
  check(source_blocks.size() == 1, "source block count");
  check(source_blocks[0].element_type == mefikit::ElementType::QUAD4 &&
            source_blocks[0].offset == 0 && source_blocks[0].count == 4,
        "source block");

  const rust::Vec<mefikit::TargetBlockInfo> target_blocks =
      transfer->target_blocks();
  check(target_blocks.size() == 1, "target block count");
  check(target_blocks[0].element_type == mefikit::ElementType::QUAD4 &&
            target_blocks[0].count == 16,
        "target block");

  const auto measure =
      transfer->target_measure(mefikit::ElementType::QUAD4);
  const auto offsets =
      transfer->row_offsets(mefikit::ElementType::QUAD4);
  const auto indices =
      transfer->source_indices(mefikit::ElementType::QUAD4);
  const auto weights = transfer->weights(mefikit::ElementType::QUAD4);
  const rust::Vec<double> normalized =
      transfer->normalized_weights(mefikit::ElementType::QUAD4);

  check(measure.size() == 16, "target measure size");
  check(offsets.size() == 17, "row offsets size");
  check(offsets[0] == 0 && offsets[16] == weights.size(),
        "row offsets range");
  check(indices.size() == weights.size(), "source index count");
  check(normalized.size() == weights.size(), "normalized weight count");
  for (std::size_t source : indices) {
    check(source < 4, "source index range");
  }
  for (std::size_t row = 0; row < 16; ++row) {
    double sum = 0.0;
    for (std::size_t k = offsets[row]; k < offsets[row + 1]; ++k) {
      sum += normalized[k];
    }
    check_close(sum, 1.0, "normalized row sum");
  }
}

void test_reorient() {
  auto mesh = mefikit::UMesh::from_coords(
      std::vector<double>{0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0}, 4, 2);
  mesh->add_regular_block(mefikit::ElementType::QUAD4, {0, 3, 2, 1}, 1);
  mesh->set_field_uniform("tag", mefikit::ElementType::QUAD4, 1, {42.0});
  mesh->add_group("all", mefikit::ElementType::QUAD4, {0});
  mesh->set_node_field("T", 1, {1.0, 2.0, 3.0, 4.0});

  check(signed_area2(*mesh, mefikit::ElementType::QUAD4) < 0.0,
        "reversed quad has negative area");

  auto fixed = mesh->reorient();
  check(signed_area2(*fixed, mefikit::ElementType::QUAD4) > 0.0,
        "reorient gives a counter-clockwise quad");
  check(fixed->num_nodes() == 4, "reorient keeps nodes");
  check(fixed->num_elements_of_type(mefikit::ElementType::QUAD4) == 1,
        "reorient keeps elements");
  check_close(fixed->field_values("tag", mefikit::ElementType::QUAD4)[0],
              42.0, "reorient keeps fields");
  check(ids_of(fixed->group_ids("all", mefikit::ElementType::QUAD4)) ==
            std::vector<std::size_t>({0}),
        "reorient keeps groups");
  check(fixed->node_field_values("T").size() == 4,
        "reorient keeps node fields");

  // The source is unchanged and reorientation is idempotent.
  check(signed_area2(*mesh, mefikit::ElementType::QUAD4) < 0.0,
        "reorient does not modify the source");
  auto again = fixed->reorient();
  const auto fixed_conn =
      fixed->regular_connectivity(mefikit::ElementType::QUAD4);
  const auto again_conn =
      again->regular_connectivity(mefikit::ElementType::QUAD4);
  check(std::vector<std::size_t>(fixed_conn.begin(), fixed_conn.end()) ==
            std::vector<std::size_t>(again_conn.begin(), again_conn.end()),
        "reorient is idempotent");
}

void test_file_options_and_metadata() {
  auto mesh = make_grid(1, 0.0, 1.0);
  mesh->set_field_uniform("pressure", mefikit::ElementType::QUAD4, 1, {2.0});
  mesh->add_group("wall", mefikit::ElementType::QUAD4, {0});

  auto vtkhdf_write = mefikit::WriteOptions::vtkhdf_write(true);
  vtkhdf_write->set_vtkhdf_group("wall",
                                 mefikit::VtkhdfGroupTargetKind::CellMask, "");
  TempFile vtkhdf{temp_path("_options", ".vtkhdf")};
  const auto warnings = mefikit::MeshFile::write_mesh_with_options(
      vtkhdf.path, "mesh", mefikit::WriteMode::Overwrite, *mesh,
      *vtkhdf_write);
  check(warnings.empty(), "VTKHDF group write has no warnings");
  auto structure = mefikit::MeshFile::inspect(vtkhdf.path);
  check(contains(structure->mesh("mesh").groups, "wall"),
        "VTKHDF manifest group written");
  const mefikit::FileFieldInfo pressure = structure->field("pressure");
  check(pressure.support == mefikit::SupportKind::Cell,
        "cell field support metadata");
  check(pressure.dimension == mefikit::OptionalDimension::D2,
        "cell field dimension metadata");
  check(!pressure.is_series && pressure.steps.empty(),
        "static field step metadata");

  auto all = mefikit::FileSelection::all();
  auto loaded = mefikit::MeshFile::read(vtkhdf.path, *all);
  check(contains(loaded->mesh("mesh").group_names(), "wall"),
        "VTKHDF group restored");

  auto cgns_write = mefikit::WriteOptions::cgns_write(true);
  cgns_write->set_cgns_group(
      "wall", mefikit::CgnsGroupTargetKind::BoundaryCondition, "BCWall",
      mefikit::CgnsBcLocation::FaceCenter, "", "");
  TempFile cgns{temp_path("_options", ".cgns")};
  mefikit::MeshFile::write_mesh_with_options(
      cgns.path, "mesh", mefikit::WriteMode::Overwrite, *mesh, *cgns_write);
  auto cgns_structure = mefikit::MeshFile::inspect(cgns.path);
  check(contains(cgns_structure->mesh("mesh").groups, "wall"),
        "CGNS manifest group written");

  auto cgns_read = mefikit::ReadOptions::cgns_read(true, false, false);
  auto cgns_loaded =
      mefikit::MeshFile::inspect_with_options(cgns.path, *cgns_read);
  check(contains(cgns_loaded->mesh("mesh").groups, "wall"),
        "CGNS read options accepted");

  auto sub_mesh = make_grid(1, 0.0, 1.0);
  sub_mesh->set_field_uniform("T_step_0_time_0_substep_2",
                              mefikit::ElementType::QUAD4, 1, {3.0});
  TempFile substep_file{temp_med_path("_substep")};
  mefikit::MeshFile::write_mesh(substep_file.path, "mesh",
                                mefikit::WriteMode::Overwrite, *sub_mesh);
  auto substep_structure = mefikit::MeshFile::inspect(substep_file.path);
  const auto substep_field = substep_structure->field("T");
  check(substep_field.is_series && substep_field.steps.size() == 1,
        "single-step series metadata");
  check(substep_field.steps[0].has_substep &&
            substep_field.steps[0].substep == 2,
        "MED substep metadata exposed");
}

void test_ffi_validation_errors() {
  auto mesh = make_grid(1, 0.0, 1.0);
  mesh->set_field_uniform("T_step_0_time_0", mefikit::ElementType::QUAD4, 1,
                          {1.0});
  bool shape_rejected = false;
  try {
    mesh->set_field_uniform("T_step_1_time_1", mefikit::ElementType::QUAD4, 2,
                            {2.0, 2.0});
  } catch (const rust::Error &) {
    shape_rejected = true;
  }
  check(shape_rejected, "FFI field setter enforces time-series shape");

  auto options = mefikit::WriteOptions::vtkhdf_write(true);
  bool nan_rejected = false;
  try {
    options->set_missing_steps(mefikit::MissingStepKind::Constant, std::nan(""));
  } catch (const rust::Error &) {
    nan_rejected = true;
  }
  check(nan_rejected, "NaN missing-step constant is rejected");
}

void test_node_fields() {
  auto mesh = make_grid(1, 0.0, 1.0);
  check(mesh->node_block_ids().empty(), "fresh mesh has no node fields");
  check(mesh->used_nodes().size() == 4, "used node count");
  mesh->set_node_field("T", 1, {1.0, 2.0, 3.0, 4.0});
  check(mesh->node_block_ids().size() == 4, "node support was created");
  check(contains(mesh->node_field_names(), "T"), "node field name");
  const auto info = mesh->node_field_info("T");
  check(info.n_elements == 4 && info.n_components == 1,
        "node field shape");
  const auto values = mesh->node_field_values("T");
  check(values.size() == 4, "node field value count");
  check_close(values[3], 4.0, "last node value");
  check(mesh->num_elements() == 1, "node fields are not a geometric block");

  TempFile file{temp_med_path("_nodes")};
  mesh->write(file.path);
  auto reread = mefikit::UMesh::read(file.path);
  check(reread->node_block_ids().size() == 4, "node field round-trip");
  check(reread->node_field_values("T").size() == 4,
        "node field round-trip");
  check(reread->num_elements() == 1, "no PO1 block was written");

  check(mesh->remove_node_field("T").size() == 4,
        "node field removal returns values");
  check(mesh->node_block_ids().empty(), "node fields were removed");

  bool threw = false;
  try {
    mesh->remove_node_field("missing");
  } catch (const rust::Error &) {
    threw = true;
  }
  check(threw, "removing a missing node field throws");
}

} // namespace

int main() {
  try {
    test_mesh_accessors_and_med();
    test_transfer_matrix();
    test_reorient();
    test_file_options_and_metadata();
    test_ffi_validation_errors();
    test_node_fields();
    std::cout << "C++ API: OK\n";
    return 0;
  } catch (const rust::Error &error) {
    std::cerr << "rust::Error: " << error.what() << '\n';
    return 1;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
