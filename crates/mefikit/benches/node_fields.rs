use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

use mefikit::prelude as mf;
use ndarray as nd;

fn make_mesh(n: usize) -> mf::UMesh {
    // n x n grid of quads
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
    mesh.set_field_nodes((0..n_nodes).collect()).unwrap();
    mesh.set_node_field(
        "T",
        nd::Array1::from_vec((0..n_nodes).map(|i| i as f64).collect())
            .into_dyn()
            .into_shared(),
    )
    .unwrap();
    mesh
}

fn node_field_at(c: &mut Criterion) {
    let mut group = c.benchmark_group("node_field_at");
    for &n in &[10usize, 50, 100] {
        let mesh = make_mesh(n);
        group.bench_with_input(BenchmarkId::new("grid", n * n), &n, |b, _| {
            b.iter(|| {
                let mut s = 0.0f64;
                for i in 0..mesh.coords().nrows() {
                    if let Some(v) = mesh.node_field_at("T", i) {
                        s += v.iter().copied().sum::<f64>();
                    }
                }
                black_box(s);
            });
        });
    }
    group.finish();
}

fn sort_field_nodes(c: &mut Criterion) {
    let mut group = c.benchmark_group("sort_field_nodes");
    for &n in &[10usize, 50, 100] {
        group.bench_with_input(BenchmarkId::new("grid", n * n), &n, |b, _| {
            b.iter_batched(
                || {
                    let mut m = make_mesh(n);
                    // unsort support ids
                    let ids: Vec<usize> = (0..m.coords().nrows()).rev().collect();
                    m.set_field_nodes(ids).ok();
                    m.set_node_field(
                        "T",
                        nd::Array1::from_vec((0..m.coords().nrows()).map(|i| i as f64).collect())
                            .into_dyn()
                            .into_shared(),
                    )
                    .ok();
                    m
                },
                |mut m| {
                    let _ = m.set_field_nodes((0..m.coords().nrows()).rev().collect());
                    black_box(m.field_node_ids().unwrap().len());
                },
                BatchSize::LargeInput,
            );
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
                black_box(out.field_node_ids().unwrap().len());
            });
        });
    }
    group.finish();
}

criterion_group!(
    bench,
    node_field_at,
    sort_field_nodes,
    aggregate_node_fields
);
criterion_main!(bench);
