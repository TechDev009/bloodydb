//! Shard-local MVCC memtable with live `RoaringBitmap` deltas and native TTL filtering.

use std::collections::HashMap;
use std::sync::Arc;

use db_primitives::fnv1a_64_lower;
use db_primitives::roaring::RoaringBitmap;
use smallvec::SmallVec;

use crate::record::{AttrVal, Record};

/// Versioned slot stored in the shard-local memtable arena.
#[derive(Debug, Clone)]
pub enum MemEntry {
    Put(Arc<Record>),
    Tombstone {
        record_id: u64,
        lsn: u64,
        created_at_ns: u64,
    },
}

impl MemEntry {
    #[inline]
    pub fn lsn(&self) -> u64 {
        match self {
            Self::Put(r) => r.lsn,
            Self::Tombstone { lsn, .. } => *lsn,
        }
    }

    #[inline]
    pub fn record_id(&self) -> u64 {
        match self {
            Self::Put(r) => r.id,
            Self::Tombstone { record_id, .. } => *record_id,
        }
    }
}

/// Structured metadata predicate evaluated against `RoaringBitmap` indexes before vector/BM25 scoring.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MemFilter {
    pub tenant_id: Option<u32>,
    pub agent_id: Option<u32>,
    pub session_id: Option<u64>,
    pub attrs: Vec<(u32, AttrVal)>,
    pub min_created_at_ns: Option<u64>,
}

/// Computes a deterministic 64-bit hash for `(attr_key_id, AttrVal)` used in `RoaringBitmap` indexing.
#[inline]
pub fn hash_attr(key_id: u32, val: &AttrVal) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key_id.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    match val {
        AttrVal::Str(s) => {
            h ^= 1;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^ fnv1a_64_lower(s)
        }
        AttrVal::Int(i) => {
            h ^= 2;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for b in i.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }
        AttrVal::Uint(u) => {
            h ^= 3;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for b in u.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }
        AttrVal::Bool(b) => {
            h ^= 4;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^ u64::from(*b)
        }
    }
}

/// Lock-free (shard-pinned) MVCC memtable holding hot mutations prior to segment flush.
#[derive(Debug, Default)]
pub struct Memtable {
    /// Dense arena of versioned entries indexed by `row_idx: u32`.
    entries: Vec<MemEntry>,
    /// `record_id ->` list of `row_idx` versions in ascending LSN order.
    versions: HashMap<u64, SmallVec<[u32; 2]>>,
    /// Live `RoaringBitmap` delta indexes over `row_idx: u32`.
    put_rows: RoaringBitmap,
    by_tenant: HashMap<u32, RoaringBitmap>,
    by_agent: HashMap<u32, RoaringBitmap>,
    by_session: HashMap<u64, RoaringBitmap>,
    by_attr: HashMap<u64, RoaringBitmap>,
    min_lsn: u64,
    max_lsn: u64,
    approx_bytes: usize,
}

impl Memtable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a new version of `record` and updates all `RoaringBitmap` deltas.
    /// Returns the dense local `row_idx`.
    pub fn put(&mut self, record: Record) -> u32 {
        let row_idx = u32::try_from(self.entries.len()).expect("memtable row_idx overflow");
        let lsn = record.lsn;
        let rec_id = record.id;

        if self.min_lsn == 0 || lsn < self.min_lsn {
            self.min_lsn = lsn;
        }
        if lsn > self.max_lsn {
            self.max_lsn = lsn;
        }

        self.approx_bytes += estimate_record_bytes(&record);

        self.put_rows.insert(row_idx);
        self.by_tenant
            .entry(record.tenant_id)
            .or_default()
            .insert(row_idx);
        self.by_agent
            .entry(record.agent_id)
            .or_default()
            .insert(row_idx);
        self.by_session
            .entry(record.session_id)
            .or_default()
            .insert(row_idx);
        for (k, v) in &record.attrs {
            self.by_attr
                .entry(hash_attr(*k, v))
                .or_default()
                .insert(row_idx);
        }

        self.entries.push(MemEntry::Put(Arc::new(record)));
        self.versions.entry(rec_id).or_default().push(row_idx);
        row_idx
    }

    /// Appends an MVCC delete tombstone for `record_id` at `lsn`.
    pub fn delete(&mut self, record_id: u64, lsn: u64, created_at_ns: u64) -> u32 {
        let row_idx = u32::try_from(self.entries.len()).expect("memtable row_idx overflow");
        if self.min_lsn == 0 || lsn < self.min_lsn {
            self.min_lsn = lsn;
        }
        if lsn > self.max_lsn {
            self.max_lsn = lsn;
        }
        self.approx_bytes += 32;
        self.entries.push(MemEntry::Tombstone {
            record_id,
            lsn,
            created_at_ns,
        });
        self.versions.entry(record_id).or_default().push(row_idx);
        row_idx
    }

    /// Resolves the latest visible `row_idx` for `record_id` at `snapshot_lsn`.
    /// Returns `None` if no version exists at or below `snapshot_lsn`.
    fn latest_visible_row(&self, record_id: u64, snapshot_lsn: u64) -> Option<u32> {
        let chain = self.versions.get(&record_id)?;
        chain
            .iter()
            .rev()
            .find(|&&row_idx| self.entries[row_idx as usize].lsn() <= snapshot_lsn)
            .copied()
    }

    /// Point lookup at `(snapshot_lsn, now_ns)`.
    /// Returns `Some(None)` when shadowed by a tombstone (stopping fallback to older segments),
    /// `Some(Some(&Record))` when live and non-expired, or `None` if absent from this memtable.
    pub fn get(&self, record_id: u64, snapshot_lsn: u64, now_ns: u64) -> Option<Option<&Record>> {
        let row_idx = self.latest_visible_row(record_id, snapshot_lsn)?;
        match &self.entries[row_idx as usize] {
            MemEntry::Tombstone { .. } => Some(None),
            MemEntry::Put(rec) => {
                if rec.expires_at_ns != 0 && rec.expires_at_ns <= now_ns {
                    Some(None)
                } else {
                    Some(Some(rec))
                }
            }
        }
    }

    /// Evaluates `filter` by intersecting the smallest `RoaringBitmap`s first, then filtering
    /// to only the latest MVCC-visible, non-tombstoned, non-expired `row_idx` per `record_id`.
    pub fn filter_visible_rows(
        &self,
        filter: &MemFilter,
        snapshot_lsn: u64,
        now_ns: u64,
    ) -> RoaringBitmap {
        let mut bitmaps: SmallVec<[&RoaringBitmap; 8]> = SmallVec::new();

        if let Some(tid) = filter.tenant_id {
            match self.by_tenant.get(&tid) {
                Some(bm) => bitmaps.push(bm),
                None => return RoaringBitmap::new(),
            }
        }
        if let Some(aid) = filter.agent_id {
            match self.by_agent.get(&aid) {
                Some(bm) => bitmaps.push(bm),
                None => return RoaringBitmap::new(),
            }
        }
        if let Some(sid) = filter.session_id {
            match self.by_session.get(&sid) {
                Some(bm) => bitmaps.push(bm),
                None => return RoaringBitmap::new(),
            }
        }
        for (k, v) in &filter.attrs {
            match self.by_attr.get(&hash_attr(*k, v)) {
                Some(bm) => bitmaps.push(bm),
                None => return RoaringBitmap::new(),
            }
        }

        // Intersect smallest cardinality bitmaps first (same strategy as fcg trigram engine).
        let candidates: RoaringBitmap = if bitmaps.is_empty() {
            self.put_rows.clone()
        } else {
            bitmaps.sort_unstable_by_key(|bm| bm.len());
            let mut acc = bitmaps[0].clone();
            for bm in &bitmaps[1..] {
                acc &= *bm;
                if acc.is_empty() {
                    return acc;
                }
            }
            acc
        };

        let mut visible = RoaringBitmap::new();
        for row_idx in candidates {
            let MemEntry::Put(rec) = &self.entries[row_idx as usize] else {
                continue;
            };
            if rec.lsn > snapshot_lsn {
                continue;
            }
            if rec.expires_at_ns != 0 && rec.expires_at_ns <= now_ns {
                continue;
            }
            if let Some(min_ts) = filter.min_created_at_ns {
                if rec.created_at_ns < min_ts {
                    continue;
                }
            }
            // Ensure this row_idx is still the latest version of rec.id at snapshot_lsn
            // (not superseded by a newer Put or Tombstone).
            if self.latest_visible_row(rec.id, snapshot_lsn) == Some(row_idx) {
                visible.insert(row_idx);
            }
        }
        visible
    }

    /// Every record ID with any version here, tombstones included.
    pub fn record_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.versions.keys().copied()
    }

    #[inline]
    pub fn record_by_row(&self, row_idx: u32) -> Option<&Record> {
        match self.entries.get(row_idx as usize) {
            Some(MemEntry::Put(r)) => Some(r),
            _ => None,
        }
    }

    #[inline]
    pub fn approx_bytes(&self) -> usize {
        self.approx_bytes
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn lsn_range(&self) -> (u64, u64) {
        (self.min_lsn, self.max_lsn)
    }

    /// Exports the latest version of every `record_id` in this memtable for segment flushing.
    pub fn export_latest_entries(&self) -> Vec<crate::segment::SegmentInput> {
        let mut out = Vec::with_capacity(self.versions.len());
        for (&record_id, chain) in &self.versions {
            if let Some(&last_row) = chain.last() {
                match &self.entries[last_row as usize] {
                    MemEntry::Put(rec) => out.push(crate::segment::SegmentInput {
                        record_id,
                        lsn: rec.lsn,
                        tombstone: false,
                        record: Some(Arc::clone(rec)),
                    }),
                    MemEntry::Tombstone { lsn, .. } => out.push(crate::segment::SegmentInput {
                        record_id,
                        lsn: *lsn,
                        tombstone: true,
                        record: None,
                    }),
                }
            }
        }
        out
    }
}

fn estimate_record_bytes(rec: &Record) -> usize {
    let text_len = rec.text.as_ref().map_or(0, String::len);
    let vec_len = rec.vector.as_ref().map_or(0, |v| v.len() * 4);
    let attrs_len = rec.attrs.len() * 24;
    let edges_len = rec.edges.len() * 16;
    96 + text_len + vec_len + attrs_len + edges_len
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;
    use crate::io::{Clock, MockClock};

    fn sample_record(id: u64, lsn: u64, agent_id: u32, expires_at_ns: u64, kind: &str) -> Record {
        Record {
            id,
            lsn,
            tenant_id: 1,
            agent_id,
            session_id: 42,
            created_at_ns: 1_000,
            expires_at_ns,
            importance: 0.8,
            attrs: smallvec![(10, AttrVal::Str(kind.to_owned()))],
            text: Some(format!("memory-{id}-v{lsn}")),
            vector: None,
            edges: smallvec![],
            blob_ref: None,
        }
    }

    #[test]
    fn mvcc_snapshot_isolation_and_tombstone_shadowing() {
        let mut mt = Memtable::new();
        mt.put(sample_record(100, 1, 7, 0, "fact"));
        mt.put(sample_record(100, 3, 7, 0, "decision"));
        mt.delete(100, 5, 2_000);

        // Snapshot at LSN 2 sees version 1.
        let v1 = mt.get(100, 2, 1_500).unwrap().unwrap();
        assert_eq!(v1.lsn, 1);

        // Snapshot at LSN 4 sees version 3.
        let v3 = mt.get(100, 4, 1_500).unwrap().unwrap();
        assert_eq!(v3.lsn, 3);

        // Snapshot at LSN 5 sees explicit tombstone (Some(None)).
        assert_eq!(mt.get(100, 5, 2_500), Some(None));
    }

    #[test]
    fn ttl_expiration_hides_records_immediately() {
        let clock = MockClock::new(1_000);
        let mut mt = Memtable::new();
        mt.put(sample_record(1, 1, 7, 5_000, "ephemeral"));
        mt.put(sample_record(2, 2, 7, 0, "permanent"));

        assert!(mt.get(1, 10, clock.now_ns()).unwrap().is_some());

        clock.advance_ns(4_000); // now = 5_000 -> expired
        assert_eq!(mt.get(1, 10, clock.now_ns()), Some(None));
        assert!(mt.get(2, 10, clock.now_ns()).unwrap().is_some());

        let mask = mt.filter_visible_rows(&MemFilter::default(), 10, clock.now_ns());
        assert_eq!(mask.len(), 1);
    }

    #[test]
    fn roaring_bitmap_filter_intersects_and_respects_mvcc() {
        let mut mt = Memtable::new();
        let r0 = mt.put(sample_record(1, 1, 7, 0, "tool_error"));
        let _r1 = mt.put(sample_record(2, 2, 7, 0, "fact"));
        let _r2 = mt.put(sample_record(3, 3, 9, 0, "tool_error"));
        // Update record 1 at LSN 4 to change its attr from tool_error -> resolved.
        let _r3 = mt.put(sample_record(1, 4, 7, 0, "resolved"));

        let filter = MemFilter {
            tenant_id: Some(1),
            agent_id: Some(7),
            attrs: vec![(10, AttrVal::Str("tool_error".to_owned()))],
            ..Default::default()
        };

        // At LSN 3, record 1 (row 0) matches tool_error for agent 7.
        let at_3 = mt.filter_visible_rows(&filter, 3, 1_500);
        assert_eq!(at_3.len(), 1);
        assert!(at_3.contains(r0));

        // At LSN 4, record 1 was superseded by "resolved", so 0 rows match tool_error.
        let at_4 = mt.filter_visible_rows(&filter, 4, 1_500);
        assert!(at_4.is_empty());
    }
}
