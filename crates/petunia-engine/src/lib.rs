// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod compaction;
pub mod composite_tools;
pub mod executor;
pub mod prefix;
pub mod reviewer;
pub mod sandbox_keys;
pub mod subagent;
pub mod tools;
pub mod worker;

pub use compaction::*;
pub use composite_tools::*;
pub use executor::*;
pub use prefix::*;
pub use reviewer::*;
pub use sandbox_keys::*;
pub use subagent::*;
pub use tools::*;
pub use worker::*;

use petunia_db::DbError;
use petunia_providers::ProviderError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("database error: {0}")]
    Db(#[from] DbError),
    #[error("provider error: {0}")]
    Provider(#[from] ProviderError),
    #[error("engine invariant violation: {0}")]
    Invariant(String),
}
