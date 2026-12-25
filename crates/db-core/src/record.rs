//! Core multi-modal agent record types and branch safety policies.

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

pub type BranchId = u64;
pub const MAIN_BRANCH_ID: BranchId = 0;

/// Bitflags for `branch_<id>.manifest` safety enforcement.
pub mod branch_flags {
    pub const PROTECTED_PROD: u32 = 1 << 0;
    pub const READ_ONLY: u32 = 1 << 1;
    pub const ALLOW_DESTRUCTIVE: u32 = 1 << 2;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AttrVal {
    Str(String),
    Int(i64),
    Uint(u64),
    Bool(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub target_id: u64,
    pub kind: u16,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub id: u64,
    pub lsn: u64,
    pub tenant_id: u32,
    pub agent_id: u32,
    pub session_id: u64,
    pub created_at_ns: u64,
    pub expires_at_ns: u64,
    pub importance: f32,
    pub attrs: SmallVec<[(u32, AttrVal); 8]>,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    pub edges: SmallVec<[Edge; 4]>,
    pub blob_ref: Option<[u8; 32]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchPolicy {
    pub branch_id: BranchId,
    pub parent_branch_id: BranchId,
    pub fork_lsn: u64,
    pub created_at_ns: u64,
    pub expires_at_ns: u64,
    pub tombstone_retention_ns: u64,
    pub flags: u32,
}

impl BranchPolicy {
    #[inline]
    pub const fn blocks_destructive(&self) -> bool {
        (self.flags & branch_flags::PROTECTED_PROD) != 0
            && (self.flags & branch_flags::ALLOW_DESTRUCTIVE) == 0
    }
}
