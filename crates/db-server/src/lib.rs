//! Service facade, `contract.json` schema, Row-Level Security (RLS), authentication,
//! and local HTTP/SSE/WS/gRPC transport.

pub mod auth;
pub mod contract;
pub mod embedded;
pub mod http;
pub mod service;
mod write_queue;
pub mod ws;

pub use auth::{AuthConfig, AuthPrincipal, AuthRole, ScopedKey, ServerLimits};
pub use contract::{AgentContract, ContractPlan, IndexedAttributeSpec, RequestContext, RlsRule};
pub use embedded::{AgentDb, BranchOptions, OpenOptions};
pub use http::HttpServer;
pub use service::{AutoMaintenanceConfig, BloodyDbService, GroupedPut};
pub use ws::{
    decode_grpc_frame, decode_ws_frame, encode_grpc_frame, encode_ws_close, encode_ws_frame,
    encode_ws_text, websocket_accept_key, WsFrame, WsOpcode,
};
