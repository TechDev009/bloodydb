pub mod cache;
pub mod companions;
pub mod error;
pub mod io;
pub mod manifest;
pub mod memtable;
pub mod record;
pub mod s3;
pub mod segment;
pub mod shard;
pub mod tiering;
pub mod wal;

pub use cache::{CacheStats, CachedStorageIo, S3FifoCache};
pub use companions::{
    encode_bm25_file, encode_csr_file, encode_vec_file, Bm25SegmentReader, CsrEdge,
    CsrSegmentReader, VecRowInput, VecSegmentReader, BM25_MAGIC, CSR_MAGIC, VEC_MAGIC,
};
pub use error::{DbError, Result};
pub use io::{
    Clock, DirLock, DirectIoConfig, DirectOsStorageIo, MemoryStorageIo, MockClock, OsStorageIo,
    StorageIo, SystemClock,
};
pub use manifest::{
    decode_branch_header, encode_branch_header, ManifestLog, ManifestOp, ManifestState, SegmentRef,
    BRANCH_MANIFEST_MAGIC, MANIFEST_COMPACT_THRESHOLD_BYTES,
};
pub use memtable::{hash_attr, MemEntry, MemFilter, Memtable};
pub use record::{branch_flags, AttrVal, BranchId, BranchPolicy, Edge, Record, MAIN_BRANCH_ID};
pub use s3::{S3Config, S3HttpObjectStore};
pub use segment::{
    decode_segment_meta, encode_segment_bundle, encode_segment_meta, write_segment,
    write_segment_bundle, EncodedSegmentBundle, RowMeta, SegmentFileEntry, SegmentInput,
    SegmentMeta, SegmentReader, RECORDS_MAGIC, ROARING_MAGIC, SEG_META_MAGIC,
};
pub use shard::{CompactionReport, RowSource, ShardEngine, VisibleMeta, VisibleRecord};
pub use tiering::{
    decode_columnar_ipc, encode_columnar_ipc, segment_exists_locally, ColumnarBatch,
    InMemoryObjectStore, LocalObjectStore, ObjectStore, OffloadReport, TierManager,
    COLUMNAR_IPC_MAGIC,
};
pub use wal::{
    recover_wal_file, Durability, WalFileHeader, WalFrame, WalOp, WalRecoveryReport, WalWriter,
    WAL_MAGIC, WAL_PREALLOC_BYTES,
};
