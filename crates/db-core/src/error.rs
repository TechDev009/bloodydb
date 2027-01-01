use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    #[error("corrupt WAL header: {0}")]
    CorruptWalHeader(String),

    #[error("corrupt WAL frame at offset {offset}: {reason}")]
    CorruptWal { offset: u64, reason: String },

    #[error("corrupt MANIFEST: {0}")]
    CorruptManifest(String),

    #[error("codec error: {0}")]
    Codec(String),

    #[error("WAL payload exceeds limit ({len} > {max} bytes)")]
    PayloadTooLarge { len: usize, max: usize },

    #[error("branch {0} not found")]
    BranchNotFound(u64),

    #[error("branch {0} is read-only")]
    ReadOnlyBranch(u64),

    #[error("destructive operation `{op}` blocked on protected branch {branch_id}")]
    DestructiveBlocked { branch_id: u64, op: &'static str },

    #[error("branch {branch_id} has child branch {child_id}; drop its child branches first")]
    BranchHasChildren { branch_id: u64, child_id: u64 },
}

pub type Result<T> = std::result::Result<T, DbError>;
