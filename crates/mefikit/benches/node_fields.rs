use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

use mefikit::prelude as mf;
use ndarray as nd;

fn make_mesh(n: usize) -> mf::UMesh {
    let mut coords = Vec::with_capacity((n + 1) * (n + 1) * 2);
    for i in 0..=n {
        for j in 0..=n {
            coords.push(i as f64);
            coords.push(j as f64);
        }
    }
    let coords = nd::Array2::from_shape_vec(((n + 1) * (n + 1), 2), coords).unwrap();
    let mut mesh = mf::UMesh::new(coords.into());
    let mut conn = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let a = i * (n + 1) + j;
            let b = a + 1;
            let c = a + (n + 1);
            let d = c + 1;
            conn.push([a, b, d, c]);
        }
    }
    let conn =
        nd::Array2::from_shape_vec((conn.len(), 4), conn.into_iter().flatten().collect()).unwrap();
    mesh.add_regular_block(mf::ElementType::QUAD4, conn.into_shared(), None);
    let n_nodes = mesh.coords().nrows();
    mesh.set_node_field(
        "T",
        nd::Array1::from_vec((0..n_nodes).map(|i| i as f64).collect())
            .into_dyn()
            .into_shared(),
    )
    .unwrap();
    mesh
}

fn node_field_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("node_field_access");
    for &n in &[10usize, 50, 100] {
        let mesh = make_mesh(n);
        group.bench_with_input(BenchmarkId::new("grid", n * n), &n, |b, _| {
            b.iter(|| {
                let field = mesh.node_field("T").unwrap();
                let vals = field.values;
                let mut s = 0.0f64;
                for i in 0..mesh.num_nodes() {
                    s += vals[[i]];
                }
                black_box(s);
            });
        });
    }
    group.finish();
}

fn aggregate_node_fields(c: &mut Criterion) {
    let mut group = c.benchmark_group("aggregate_node_fields");
    for &n in &[10usize, 50] {
        let m1 = make_mesh(n);
        let m2 = make_mesh(n);
        group.bench_with_input(BenchmarkId::new("grid", n * n), &n, |b, _| {
            b.iter(|| {
                let v1 = m1.view();
                let v2 = m2.view();
                let out = mf::aggregate(&[v1, v2]).unwrap();
                black_box(out.node_field("T").unwrap().values.len());
            });
        });
    }
    group.finish();
}

criterion_group!(bench, node_field_access, aggregate_node_fields);
criterion_main!(bench);
