//! Minimal C++ bindings for mefikit, built with [`cxx`](https://cxx.rs).
//!
//! The C++ API exposes:
//!
//! - building, inspecting and reorienting a [`UMesh`] and its fields,
//!   groups and time-series metadata;
//! - reading, inspecting and writing named meshes in MED files, with whole-file
//!   and per-mesh selections;
//! - preparing and applying mefikit's transfer methods through one generic
//!   `TransferMethod`/`TransferOperator` interface;
//! - reading the prepared transfer matrix.
//!
//! Everything C++ can see is declared in [`ffi::bridge`]. The implementation
//! lives in `mesh`, `med` and `transfer`.

mod error;
pub mod ffi;
mod med;
mod mesh;
mod transfer;
mod types;

pub use error::Error;
pub use ffi::{MedFile, MedFileStructure, MedSelection, MeshSelection, TransferOperator, UMesh};
