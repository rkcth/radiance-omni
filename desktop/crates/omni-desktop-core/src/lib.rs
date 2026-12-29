pub mod config;
pub mod connect_apps;
pub mod db;
pub mod engine;
pub mod models;
pub mod pairing;
pub mod sse;
pub mod steering;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("engine error: {0}")]
    Engine(String),
    #[error("pairing error: {0}")]
    Pairing(String),
    #[error("steering refused ({reason}): {message}")]
    SteeringRefused { reason: String, message: String },
    #[error("network error: {0}")]
    Network(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("validation error: {0}")]
    Validation(String),
}

pub type CoreResult<T> = Result<T, CoreError>;
