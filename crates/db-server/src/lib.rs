//! Service facade, `contract.json` schema, Row-Level Security (RLS), and local HTTP/SSE/WS/gRPC transport.

pub mod contract;
pub mod http;
pub mod service;
mod write_queue;
pub mod ws;

pub use contract::{AgentContract, RequestContext};
pub use http::HttpServer;
pub use service::{AutoMaintenanceConfig, BloodyDbService, GroupedPut};
pub use ws::{
    decode_grpc_frame, decode_ws_frame, encode_grpc_frame, encode_ws_close, encode_ws_frame,
    encode_ws_text, websocket_accept_key, WsFrame, WsOpcode,
};
