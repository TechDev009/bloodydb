//! Stage 1 results. The segment half of what a query can see is the same until the segments change,
//! so it is kept and newer writes are laid over it, instead of listing every row on every query.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use db_core::{BranchId, Clock, MemFilter, Result, RowSource, ShardEngine, StorageIo, VisibleMeta};

/// Marks a row with no visible position in a dense row -> position table.
pub(crate) const NO_POS: u32 = u32::MAX;

/// Rows kept across all cached views. A view costs about 50 bytes a row.
const CACHE_ROW_BUDGET: usize = 2_000_000;

/// The visible rows of one segment.
pub(crate) struct SegmentRows {
    pub branch_id: BranchId,
    pub segment_id: u64,
    /// Visible row indexes, ascending.
    pub rows: Vec<u32>,
    /// Row index -> position in the view.
    pub row_to_pos: Vec<u32>,
}

#[derive(Default)]
pub(crate) struct SegmentView {
    metas: Vec<VisibleMeta>,
    segments: Vec<SegmentRows>,
    /// Earliest expiry among these rows, after which the view is stale. `u64::MAX` when none expire.
    expires_at_ns: u64,
    id_to_pos: OnceLock<HashMap<u64, usize>>,
}

struct CacheEntry {
    branch_id: BranchId,
    filter: MemFilter,
    segment_ids: Vec<u64>,
    view: Arc<SegmentView>,
}

/// Most recently used last.
#[derive(Default)]
pub(crate) struct ViewCache(Mutex<Vec<CacheEntry>>);

/// What one query can see: cached segment rows at positions `0..base`, memtable rows after them.
pub(crate) struct View<'a> {
    base: Arc<SegmentView>,
    mem: Vec<VisibleMeta>,
    /// Segment rows, without the ones a newer memtable write supersedes.
    pub segments: Vec<Cow<'a, SegmentRows>>,
    /// Positions below `base` that are superseded.
    hidden: Vec<bool>,
}

impl Clone for SegmentRows {
    fn clone(&self) -> Self {
        Self {
            branch_id: self.branch_id,
            segment_id: self.segment_id,
            rows: self.rows.clone(),
            row_to_pos: self.row_to_pos.clone(),
        }
    }
}

impl View<'_> {
    pub fn is_empty(&self) -> bool {
        self.mem.is_empty() && self.segments.iter().all(|s| s.rows.is_empty())
    }

    /// Upper bound of the positions, for dense per-position tables.
    pub fn len(&self) -> usize {
        self.base.metas.len() + self.mem.len()
    }

    #[inline]
    pub fn meta(&self, pos: usize) -> &VisibleMeta {
        let split = self.base.metas.len();
        if pos < split {
            &self.base.metas[pos]
        } else {
            &self.mem[pos - split]
        }
    }

    /// Memtable rows with their positions.
    pub fn memtable(&self) -> impl Iterator<Item = (usize, &VisibleMeta)> {
        let split = self.base.metas.len();
        self.mem
            .iter()
            .enumerate()
            .map(move |(i, m)| (split + i, m))
    }

    /// Positions of the visible rows, newest writes first.
    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        let split = self.base.metas.len();
        (split..self.len())
            .chain((0..split).filter(|&pos| !self.hidden.get(pos).is_some_and(|&h| h)))
    }

    /// Position of each visible record ID.
    pub fn id_positions(&self) -> impl Fn(u64) -> Option<usize> + '_ {
        let base = self.base.id_to_pos.get_or_init(|| {
            let metas = self.base.metas.iter().enumerate();
            metas.map(|(pos, m)| (m.record_id, pos)).collect()
        });
        let newer: HashMap<u64, usize> = self.memtable().map(|(p, m)| (m.record_id, p)).collect();
        move |id| {
            newer.get(&id).copied().or_else(|| {
                let pos = *base.get(&id)?;
                (!self.hidden.get(pos).is_some_and(|&h| h)).then_some(pos)
            })
        }
    }
}

fn build<S: StorageIo + Clone, C: Clock>(
    shard: &ShardEngine<S, C>,
    metas: Vec<VisibleMeta>,
) -> SegmentView {
    let mut segments: Vec<SegmentRows> = Vec::new();
    let mut expires_at_ns = u64::MAX;
    let mut segment = None;
    for (pos, meta) in metas.iter().enumerate() {
        let RowSource::Segment {
            branch_id,
            segment_id,
            row_idx,
        } = meta.source
        else {
            continue;
        };
        if segments
            .last()
            .is_none_or(|s| (s.branch_id, s.segment_id) != (branch_id, segment_id))
        {
            segment = shard.segment_by_id(branch_id, segment_id);
            segments.push(SegmentRows {
                branch_id,
                segment_id,
                rows: Vec::new(),
                row_to_pos: Vec::new(),
            });
        }
        if let Some(row) = segment.and_then(|s| s.row_meta(row_idx)) {
            if row.expires_at_ns != 0 {
                expires_at_ns = expires_at_ns.min(row.expires_at_ns);
            }
        }
        if let Some(rows) = segments.last_mut() {
            rows.rows.push(row_idx);
            if row_idx as usize >= rows.row_to_pos.len() {
                rows.row_to_pos.resize(row_idx as usize + 1, NO_POS);
            }
            rows.row_to_pos[row_idx as usize] = pos as u32;
        }
    }
    SegmentView {
        metas,
        segments,
        expires_at_ns,
        id_to_pos: OnceLock::new(),
    }
}

fn is_segment_row(meta: &VisibleMeta) -> bool {
    matches!(meta.source, RowSource::Segment { .. })
}

impl ViewCache {
    fn segment_view<S: StorageIo + Clone, C: Clock>(
        &self,
        shard: &ShardEngine<S, C>,
        now_ns: u64,
        branch_id: BranchId,
        filter: &MemFilter,
        segment_ids: Vec<u64>,
    ) -> Result<Arc<SegmentView>> {
        // A poisoned lock only means a query panicked; every entry is still whole.
        let lock = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut cache = lock();
            if let Some(i) = cache.iter().position(|e| {
                e.branch_id == branch_id && e.segment_ids == segment_ids && e.filter == *filter
            }) {
                let entry = cache.remove(i);
                if now_ns < entry.view.expires_at_ns {
                    let view = Arc::clone(&entry.view);
                    cache.push(entry);
                    return Ok(view);
                }
            }
        }
        let mut metas = shard.filter_visible_meta(branch_id, filter, None)?;
        metas.retain(is_segment_row);
        let view = Arc::new(build(shard, metas));
        let mut cache = lock();
        // Views of replaced segments can never be hit again.
        cache.retain(|e| e.branch_id != branch_id || e.segment_ids == segment_ids);
        let mut held: usize = cache.iter().map(|e| e.view.metas.len()).sum();
        while held + view.metas.len() > CACHE_ROW_BUDGET && !cache.is_empty() {
            held -= cache.remove(0).view.metas.len();
        }
        cache.push(CacheEntry {
            branch_id,
            filter: filter.clone(),
            segment_ids,
            view: Arc::clone(&view),
        });
        Ok(view)
    }
}

/// Everything `filter` matches on `branch_id` at `snapshot_lsn`.
pub(crate) fn visible<'a, S: StorageIo + Clone, C: Clock>(
    cache: &ViewCache,
    shard: &ShardEngine<S, C>,
    now_ns: u64,
    branch_id: BranchId,
    filter: &MemFilter,
    snapshot_lsn: Option<u64>,
    hold: &'a mut Option<Arc<SegmentView>>,
) -> Result<View<'a>> {
    // A time window moves with every query and would only churn the cache.
    let segment_ids = match snapshot_lsn {
        None if filter.min_created_at_ns.is_none() => shard.standalone_segment_ids(branch_id)?,
        _ => None,
    };
    let cached = segment_ids.is_some();
    let (base, mem) = match segment_ids {
        Some(ids) => (
            cache.segment_view(shard, now_ns, branch_id, filter, ids)?,
            shard.visible_memtable_meta(branch_id, filter)?,
        ),
        None => {
            let (segment, mem): (Vec<_>, Vec<_>) = shard
                .filter_visible_meta(branch_id, filter, snapshot_lsn)?
                .into_iter()
                .partition(is_segment_row);
            (Arc::new(build(shard, segment)), mem)
        }
    };
    let base: &'a Arc<SegmentView> = hold.insert(base);
    let mut segments: Vec<Cow<'a, SegmentRows>> = base.segments.iter().map(Cow::Borrowed).collect();
    let mut hidden = Vec::new();
    // A view built without the cache already leaves superseded rows out.
    if cached && !segments.is_empty() {
        for id in shard.memtable_record_ids(branch_id)? {
            for rows in &mut segments {
                let Some(seg) = shard.segment_by_id(rows.branch_id, rows.segment_id) else {
                    continue;
                };
                let Some((row, _)) = seg.find_row_by_id(id) else {
                    continue;
                };
                let Some(&pos) = rows.row_to_pos.get(row as usize) else {
                    continue;
                };
                if pos != NO_POS {
                    rows.to_mut().row_to_pos[row as usize] = NO_POS;
                    hidden.resize(base.metas.len(), false);
                    hidden[pos as usize] = true;
                }
            }
        }
        for rows in &mut segments {
            if let Cow::Owned(owned) = rows {
                let table = &owned.row_to_pos;
                owned.rows.retain(|&row| table[row as usize] != NO_POS);
            }
        }
    }
    Ok(View {
        base: Arc::clone(base),
        mem,
        segments,
        hidden,
    })
}
