//! Service facade, `contract.json` schema, Row-Level Security (RLS), and local HTTP/SSE transport.

pub mod contract;
pub mod http;
pub mod service;

pub use contract::{AgentContract, RequestContext};
pub use http::HttpServer;
pub use service::{AgenticDbService, AutoMaintenanceConfig};
