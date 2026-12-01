//! Minimal C++ bindings for mefikit, built with [`cxx`](https://cxx.rs).
//!
//! The C++ API exposes:
//!
//! - building and inspecting a [`UMesh`] and its fields, groups and
//!   time-series metadata;
//! - reading, inspecting and writing named meshes in MED files;
//! - preparing and applying any of mefikit's four transfer methods:
//!   conservative P0, piecewise-constant, inverse-distance and moving
//!   least-squares;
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
pub use ffi::{MedFile, MedFileStructure, MedSelection, Transfer, UMesh};
