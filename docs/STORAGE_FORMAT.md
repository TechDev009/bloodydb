# On-Disk Storage Format & Crash Recovery Specification

This specification defines the exact byte-level layouts, alignment rules, checksum policy, and crash-recovery state machine for BloodyDB's **WAL**, **Immutable Segment Bundles**, and **MANIFEST**.

---

## 1. Global Binary Invariants

1. **Byte Order:** Little-endian everywhere (`to_le_bytes` / `from_le_bytes`).
2. **Zero `unsafe` Transmutes:** All headers, directories, and fixed records are read via bounds-checked byte-slice helpers (`read_u16_le`, `read_u32_le`, `read_u64_le`). The only `unsafe` block in storage is the audited `memmap2` read-only wrapper in `db-primitives`.
3. **Immutable Atomic Swaps:** Segment files are never modified or truncated in place. Writers emit to `.tmp.<pid>.<seq>`, call `fsync`, and atomically `rename()`.
4. **Checksum Policy:**
   - **CRC32 (IEEE):** Hardware-accelerated (`PCLMULQDQ` / `ARMv8 CRC`) on every WAL header, WAL frame, `MANIFEST` frame, and segment header/footer.
   - **BLAKE3 (256-bit):** Content-addressed `CasStore` keys and companion-file digests in `segment.meta`.
5. **Alignment Tiers:**
   - **4,096 B (4 KiB):** WAL file headers and `O_DIRECT` staging buffers (matches NVMe physical sectors).
   - **64 B:** Quantized vector rows (`int8` / `1-bit`) so AVX-512 and NEON loads never split cache lines.
   - **8 B:** WAL record frames and all `mmap` index sections.

---

## 2. WAL Format (`wal_<shard_id>_b<branch_id>_<seq>.log`)

WAL files grow as frames are appended. The Rust engine reserves 4 MiB of disk space for a new file without changing its length.

### 2.1 WAL File Header (64 bytes, zero-padded to 4,096 bytes)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | 8 B | `magic` | `b"ADB_WAL1"` |
| `8` | 2 B | `version` | `u16` (`1`) |
| `10` | 2 B | `shard_id` | `u16` owning shard |
| `12` | 4 B | `flags` | `u32` (bit 0: compression, bit 1: encryption) |
| `16` | 8 B | `file_seq` | `u64` monotonic WAL sequence number for this shard |
| `24` | 8 B | `base_lsn` | `u64` first expected LSN in this file |
| `32` | 8 B | `created_at_ns` | `u64` Unix epoch nanoseconds |
| `40` | 20 B | `_reserved` | Zeroed |
| `60` | 4 B | `header_crc32` | CRC32 over bytes `0..60` |
| `64` | 4,032 B | `_sector_pad` | Zero padding so Frame 0 starts at offset `4096` |

### 2.2 WAL Record Frame (32-byte header + payload + 0..7 pad bytes)

```text
Offset   Size     Field
0        4 B      crc32        // CRC32 over bytes [4 .. 32 + payload_len]
4        4 B      payload_len   // Exact payload length (max 16 MiB)
8        8 B      lsn           // Strictly monotonic: must equal prev_lsn + 1
16       8 B      prev_lsn      // Chaining guard against recycled/stale sectors
24       1 B      op_type       // 1=Put, 2=Delete, 3=BatchCommit, 4=Checkpoint, 5=SegCommit
25       1 B      codec         // 0=raw, 1=lz4
26       2 B      flags         // bit 0: batch_end, bit 1: has_cas_ref
28       4 B      _pad          // Zeroed
32       N B      payload       // Encoded mutation payload
32 + N   0..7 B   _align_pad    // Zeroes so next frame starts at (off + 32 + N + 7) & !7
```

**Why `prev_lsn` + `crc32` prevents silent corruption:**
A torn tail write fails `crc32`. A pre-allocated or recycled sector containing an old valid frame from a prior epoch fails `frame.prev_lsn == last_valid_lsn` and `frame.lsn == last_valid_lsn + 1`.

---

## 3. Immutable Segment Bundle (`seg_<shard_id>_<segment_id>/`)

Both engines use this directory name, so either can open a database the other wrote. `segment_id` is unique across every branch of a shard.

Flushes and compactions sync every file, write `segment.meta` last, then append `AddSegment` to `MANIFEST`. A directory counts only once `MANIFEST` references it; a referenced directory that is missing fails the open. The Blood engine builds the directory as `seg_<shard_id>_<segment_id>.tmp/` and renames it; the Rust engine writes it in place.

Older Blood builds named it `seg_<segment_id>_<min_lsn>_<max_lsn>/`. Blood renames such directories on first open; the Rust engine cannot open them before that. The rename is one-way: an older Blood build skips renamed segments without an error.

### 3.1 `segment.meta` (`ADB_SEG1`)

```text
[Header: 72 bytes]
  0..8    magic = b"ADB_SEG1"
  8..16   segment_id: u64
  16..24  min_lsn: u64
  24..32  max_lsn: u64
  32..40  min_ts_ns: u64
  40..48  max_ts_ns: u64
  48..52  record_count: u32    // Dense local row_idx is 0..record_count
  52..53  level: u8            // LSM level (0 = flushed memtable, 1..N = compacted)
  53..54  file_count: u8       // Number of companion files in FileTable
  54..56  _pad: u16
  56..64  live_bytes: u64
  64..72  _reserved: u64

[FileTable: file_count * 48 bytes]
  file_kind: u8     // 1=records.dat, 2=meta.roar, 3=text.bm25, 4=vec.idx, 5=graph.csr
  _pad: [u8; 7]
  byte_len: u64
  blake3: [u8; 32]

[Footer: 4 bytes]
  meta_crc32: u32  // CRC32 over all preceding bytes
```

### 3.2 `records.dat` (`ADB_REC1`)

```text
[Header: 64 bytes]
  magic = b"ADB_REC1" | record_count: u32 | _pad: u32
  id_index_off: u64    // Sorted by record_id for O(log N) lookup
  row_meta_off: u64    // Fixed 48-byte metadata rows indexed by row_idx
  arena_off: u64       // Packed text + structured attrs + optional 32 B CAS refs
  arena_len: u64
  _reserved: [u8; 16]

[IdIndex: record_count * 16 bytes]  (sorted by record_id ascending, then lsn descending)
  record_id: u64 | row_idx: u32 | flags: u32

[RowMeta: record_count * 48 bytes]  (O(1) direct index by row_idx)
  record_id: u64 | lsn: u64 | created_at_ns: u64 | expires_at_ns: u64
  tenant_id: u32 | agent_id: u32 | payload_off: u32 | payload_len: u32

[PayloadArena: variable bytes, 8-byte aligned]
[Footer: 4 bytes]  // crc32 over Header..PayloadArena
```

### 3.3 `meta.roar` (`ADB_ROR1`)

Lazy sorted-directory `mmap` Roaring bitmap index over dense `row_idx: u32` (same layout family as `fcg`'s `FCGTRIG2`):

```text
[Header: 16 bytes]
  magic = b"ADB_ROR1" | record_count: u32 | key_count: u32

[Directory: key_count * 16 bytes]  (sorted ascending by attr_key_val_hash64)
  attr_key_val_hash64: u64 | offset: u32 | len: u32

[Payloads: concatenated RoaringBitmap::serialize_into() blobs]
```

### 3.4 `text.bm25` (`ADB_BM25`)

Lazy sorted-directory `mmap` BM25 inverted index (same layout as `fcg`'s `FCGBM251`):

```text
[Header: 20 bytes]
  magic = b"ADB_BM25" | record_count: u32 | avg_doc_len_x100: u32 | term_count: u32

[DocLens: record_count * 2 bytes]      // u16 token count per row_idx
[Directory: term_count * 16 bytes]     // sorted by term_hash64: (hash64: u64, off: u32, count: u32)
[Postings: packed 6-byte pairs]        // (row_idx: u32, tf: u16)
```

### 3.5 `vec.idx` (`ADB_VEC1`)

64-byte cache-line aligned vector matrix + frozen HNSW CSR graph:

```text
[Header: 64 bytes]
  magic = b"ADB_VEC1" | dim: u16 | quant_kind: u8 | metric: u8 | row_count: u32
  int8_off: u64     // 64-byte aligned; pinned in RAM / hot mmap
  bin_off: u64      // 64-byte aligned; 1-bit binary vectors for Hamming pre-screen
  f16_off: u64      // 64-byte aligned; canonical f16 on NVMe for top-4k rerank
  hnsw_off: u64     // Frozen HNSW CSR layers (entry_point, level_offsets, neighbors)
  _reserved: [u8; 16]

[Int8Row: 64-byte aligned stride per row_idx]
  scale: f32 (4 B) | min_val: f32 (4 B) | quant_vec: [i8; dim] | _pad_to_64B

[BinaryRow: ceil(dim / 64) * 8 bytes, 64-byte aligned stride]
  packed_bits: [u64; words]

[F16Row: dim * 2 bytes]  // Read via O_DIRECT/pread only for top-4k reranking
```

### 3.6 `graph.csr` (`ADB_CSR1`)

Flat forward/reverse Compressed Sparse Row adjacency arrays (evolution of `fcg`'s `FCGCSR03`):

```text
[Header: 64 bytes]
  magic = b"ADB_CSR1" | node_count: u32 | fwd_edge_count: u32 | rev_edge_count: u32
  fwd_offsets_off: u64 | fwd_edges_off: u64 | rev_offsets_off: u64 | rev_edges_off: u64
  _reserved: [u8; 16]

[Offsets: (node_count + 1) * 4 bytes]  // u32
[Edges: edge_count * 16 bytes]         // target_record_id: u64, edge_kind: u16, flags: u16, weight: f32
```

---

## 4. `MANIFEST` & Crash Recovery State Machine

Each branch has one `MANIFEST`, `shard_<shard_id>_branch_<branch_id>.manifest`: an append-only CRC32-framed log. The Rust engine compacts it at 4 MiB by writing `<name>.new` and renaming it over the log. Blood does not compact it.

A branch ID is never reissued: the next one is above every `AddBranch` in `main`'s log, dropped branches included, because a dropped branch can leave WAL files behind. Compaction of that log must keep the high-water mark.

| Tag | Record | Payload after the tag |
| :--- | :--- | :--- |
| 1 | `AddSegment` | `segment_id: u64, level: u8, min_lsn: u64, max_lsn: u64, record_count: u32` |
| 2 | `DropSegment` | `segment_id: u64` |
| 3 | `Checkpoint` | `checkpoint_lsn: u64` |
| 4 | `WalRotate` | `file_seq: u64, checkpoint_lsn: u64` |
| 5 | `AddBranch` | `branch_id: u64` (in `main`'s manifest) |
| 6 | `DropBranch` | `branch_id: u64` (in `main`'s manifest) |
| 7 | `PinSegment` | as `AddSegment` |

### Per-Shard Recovery Sequence

1. **Acquire `LOCK` (`flock`):** Rust engine on Unix only. Blood takes no lock, so do not open one directory from two processes.
2. **Replay `MANIFEST`:** Scan frames until EOF or first invalid CRC32 (truncating any torn tail). Reconstruct `active_segments`, `checkpoint_lsn` and the current WAL sequence.
3. **GC Orphans:** Never automatic. Unreferenced `seg_*` directories are left in place and overwritten if their ID is reused; `ShardEngine::gc_orphan_segments` removes them on request.
4. **Validate Active Segments:** Open every referenced `segment.meta` (verify `meta_crc32`) and its companion files, and validate magic bytes and digests.
5. **Replay WAL Tail (`lsn > checkpoint_lsn`):**
   - Start at the `file_seq` of the last `WalRotate` (1 if none). Follow `file_seq + 1` for as long as that file holds at least one CRC-valid frame; a header-only file left by an interrupted flush is ignored.
   - Verify each file's 64-byte header `header_crc32`.
   - Scan frames from offset `4096`: verify `crc32`, verify `frame.lsn == expected_lsn` and `frame.prev_lsn == last_lsn`, and apply mutations above `checkpoint_lsn` into a fresh active memtable.
   - **Torn-tail rule:** On first CRC32 failure, broken LSN chain, or zeroed pre-allocated space:
     - In the **final** WAL file → zero-fill/truncate from that frame offset and `fdatasync`.
     - In any **non-final** WAL file → halt with `Err(DbError::CorruptWal)` instead of silently dropping acknowledged history.
6. **Serve:** Set `shard.next_lsn = last_valid_lsn + 1`, anchor the CDC ring buffer at `last_valid_lsn`, and open for traffic.

### Crash Failure Matrix

| Crash Point | Disk State on Reboot | Recovery Outcome |
| :--- | :--- | :--- |
| **Mid-WAL group commit** | Torn frame at tail of latest WAL | Tail frame fails CRC32 → clipped cleanly; caller never received ACK |
| **After WAL `fdatasync`, before memtable insert** | Valid frame in WAL, absent from segments | Replayed from WAL into memtable → zero acknowledged writes lost |
| **Mid-memtable flush** | Incomplete `seg_*` directory, not in `MANIFEST` | Ignored; data replayed from WAL |
| **Mid-compaction** | New L1 written, `MANIFEST` not yet updated | Old L0s remain active in `MANIFEST`; orphan L1 ignored; compaction retries |

---

## 5. Zero-Copy Branch Manifests & Retention-Safe GC

To support instant zero-copy MVCC branching and non-destructive agent guardrails without duplicating data, each branch owns a lightweight manifest (`shard_<shard_id>_branch_<branch_id>.manifest`) and isolated delta WAL (`wal_<shard_id>_b<branch_id>_<seq>.log`).

### 5.1 Branch Manifest Header (`ADB_BRN1`, 80 bytes)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | 8 B | `magic` | `b"ADB_BRN1"` |
| `8` | 8 B | `branch_id` | `u64` (`0` reserved for `main`) |
| `16` | 8 B | `parent_branch_id` | `u64` parent branch ID (`0` for root branches) |
| `24` | 8 B | `fork_lsn` | `u64` parent LSN boundary inherited read-only |
| `32` | 8 B | `created_at_ns` | `u64` Unix epoch nanoseconds |
| `40` | 8 B | `expires_at_ns` | `u64` optional ephemeral branch TTL (`0` = permanent) |
| `48` | 8 B | `tombstone_retention_ns` | `u64` minimum age before compaction may purge tombstones |
| `56` | 4 B | `flags` | `u32` (bit 0: `protected_prod`, bit 1: `read_only`, bit 2: `allow_destructive`) |
| `60` | 16 B | `_reserved` | Zeroed |
| `76` | 4 B | `header_crc32` | CRC32 over bytes `0..76` |

Following the 80-byte header are the `MANIFEST` records from Section 4: the branch's own segments, plus `PinSegment` for parent segments it reads.

### 5.2 Branch Creation & Recovery

1. **Fork:** If the parent's memtable is not empty it is flushed first. `fork_lsn` is the parent's durable LSN. The child's manifest is created, one `PinSegment` is appended for each parent `active_segments` entry with `min_lsn <= fork_lsn`, and only then is `AddBranch` appended to `main`'s manifest. The parent's own pins are not copied: the child reaches them by walking the parent chain.
2. **Open:** Replay `main`'s manifest, then open every branch it registers, grandchildren included, with its own segments, pinned segments and WAL. A missing segment folder fails the open. A registered branch with no manifest file is skipped.

### 5.3 Branch Read Resolution & GC Invariants

1. **Layered MVCC Lookup:** Reading `record_id` on branch `B` searches `B`'s memtable, then `B`'s own segments, then walks up `parent_branch_id` with the snapshot clamped to `B.fork_lsn`. A hit in a pinned segment does not end the walk: it competes by LSN with what the ancestors hold, because a parent compaction may have replaced the pinned version. A tombstone in `B` shadows any older parent record without modifying parent files.
2. **Versions Within a Segment:** A segment may hold several versions of one `record_id`, ordered by `lsn` descending. Readers take the highest `lsn <= snapshot_lsn`.
3. **Union-Based Segment GC:** After compaction or branch drop, a `seg_*` directory may only be unlinked if its `segment_id` is in no registered branch's `active_segments` or `pinned_segments`. An expired branch counts until it is reclaimed. The Rust engine reclaims it on open and compaction once it has no child branch. Both engines unlink superseded folders at the end of compaction.
4. **Tombstone Purge:** Pins keep child snapshots intact, so a compaction only has to protect the branch it rewrites. On a child branch, a tombstone or expired row stays as a tombstone, since dropping it would expose the parent's version. On `main`, the Rust engine merges all active segments and drops both. The Blood engine merges L0 only, and keeps a tombstone while an older L1 segment exists, while it is younger than `tombstone_retention_ns`, or while a live child's `fork_lsn` needs the history under it.
5. **Destructive Guard Enforcement:** On any branch with `flags & PROTECTED_PROD != 0` and `flags & ALLOW_DESTRUCTIVE == 0`, the shard rejects `DropNamespace`, `Truncate`, `ForceCompactPurge`, and TTL-shortening frames at WAL ingress before writing to disk.
