//! Errors crossing the C++ boundary.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub use crate::ffi::Error;

/// Runs a fallible binding operation and turns an unwinding panic into a
/// catchable C++ exception.
pub(crate) fn boundary<T>(operation: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(result) => result,
        Err(payload) => Err(Error::InvalidArgument(panic_message(payload))),
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "the mefikit operation could not be completed".to_owned()
    }
}
