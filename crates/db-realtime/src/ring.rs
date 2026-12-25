//! Fixed-capacity, WAL-coupled CDC ring buffer with lag detection for resumable subscribers.

use db_core::{hash_attr, BranchId, Record};

/// Mutation kind emitted into the CDC ring buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdcOp {
    Put,
    Delete,
    BranchFork { parent_branch_id: BranchId },
}

/// Compact change-data-capture event anchored to a durable WAL LSN.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CdcEvent {
    pub lsn: u64,
    pub branch_id: BranchId,
    pub op: CdcOp,
    pub record_id: u64,
    pub tenant_id: u32,
    pub agent_id: u32,
    pub session_id: u64,
    pub ts_ns: u64,
    /// Pre-hashed `(key_id, AttrVal)` pairs matching `db_core::hash_attr` for O(1) filter checks.
    pub attr_hashes: Vec<u64>,
}

impl CdcEvent {
    /// Builds a `Put` CDC event directly from a committed `Record`.
    pub fn from_put(branch_id: BranchId, ts_ns: u64, record: &Record) -> Self {
        let attr_hashes = record
            .attrs
            .iter()
            .map(|(k, v)| hash_attr(*k, v))
            .collect();
        Self {
            lsn: record.lsn,
            branch_id,
            op: CdcOp::Put,
            record_id: record.id,
            tenant_id: record.tenant_id,
            agent_id: record.agent_id,
            session_id: record.session_id,
            ts_ns,
            attr_hashes,
        }
    }

    /// Builds a `Delete` tombstone CDC event.
    pub fn from_delete(
        branch_id: BranchId,
        lsn: u64,
        ts_ns: u64,
        record_id: u64,
        tenant_id: u32,
        agent_id: u32,
        session_id: u64,
    ) -> Self {
        Self {
            lsn,
            branch_id,
            op: CdcOp::Delete,
            record_id,
            tenant_id,
            agent_id,
            session_id,
            ts_ns,
            attr_hashes: Vec::new(),
        }
    }
}

/// Result of reading events strictly newer than a subscriber's cursor LSN.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadSinceResult {
    /// Subscriber is caught up within the ring window.
    Events(Vec<CdcEvent>),
    /// Ring wrapped past `after_lsn`; subscriber must resync or resume from `oldest_available_lsn`.
    Lagged {
        oldest_available_lsn: u64,
        events: Vec<CdcEvent>,
    },
}

/// Bounded power-of-two ring buffer retaining the most recent committed WAL events.
#[derive(Debug)]
pub struct CdcRingBuffer {
    slots: Vec<Option<CdcEvent>>,
    mask: usize,
    write_seq: u64,
    latest_lsn: u64,
}

impl CdcRingBuffer {
    /// Creates a ring buffer whose capacity is rounded up to the next power of two (min 16).
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity.max(16).next_power_of_two();
        Self {
            slots: vec![None; cap],
            mask: cap - 1,
            write_seq: 0,
            latest_lsn: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn latest_lsn(&self) -> u64 {
        self.latest_lsn
    }

    /// Returns the oldest LSN currently retained in the ring, or `None` if empty.
    pub fn oldest_lsn(&self) -> Option<u64> {
        if self.write_seq == 0 {
            return None;
        }
        let cap = self.slots.len() as u64;
        let oldest_seq = self.write_seq.saturating_sub(cap);
        self.slots[(oldest_seq as usize) & self.mask]
            .as_ref()
            .map(|e| e.lsn)
    }

    /// Publishes an event into the next ring slot.
    pub fn publish(&mut self, event: CdcEvent) {
        let idx = (self.write_seq as usize) & self.mask;
        self.latest_lsn = self.latest_lsn.max(event.lsn);
        self.slots[idx] = Some(event);
        self.write_seq += 1;
    }

    /// Reads up to `limit` events with `event.lsn > after_lsn` in chronological order.
    pub fn read_since(&self, after_lsn: u64, limit: usize) -> ReadSinceResult {
        if self.write_seq == 0 || limit == 0 {
            return ReadSinceResult::Events(Vec::new());
        }

        let cap = self.slots.len() as u64;
        let start_seq = self.write_seq.saturating_sub(cap);
        let oldest_lsn = self.slots[(start_seq as usize) & self.mask]
            .as_ref()
            .map_or(0, |e| e.lsn);

        // Lag occurred if the ring has wrapped and the oldest retained event is more than 1 LSN
        // ahead of what the subscriber last saw.
        let lagged = self.write_seq > cap && after_lsn + 1 < oldest_lsn;

        let mut out = Vec::new();
        for seq in start_seq..self.write_seq {
            if out.len() >= limit {
                break;
            }
            if let Some(ev) = &self.slots[(seq as usize) & self.mask] {
                if ev.lsn > after_lsn {
                    out.push(ev.clone());
                }
            }
        }

        if lagged {
            ReadSinceResult::Lagged {
                oldest_available_lsn: oldest_lsn,
                events: out,
            }
        } else {
            ReadSinceResult::Events(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use db_core::MAIN_BRANCH_ID;

    fn dummy_event(lsn: u64) -> CdcEvent {
        CdcEvent {
            lsn,
            branch_id: MAIN_BRANCH_ID,
            op: CdcOp::Put,
            record_id: lsn,
            tenant_id: 1,
            agent_id: 2,
            session_id: 3,
            ts_ns: lsn * 100,
            attr_hashes: Vec::new(),
        }
    }

    #[test]
    fn ring_buffer_reads_chronologically_and_detects_lag() {
        let mut ring = CdcRingBuffer::with_capacity(16);
        for lsn in 1..=10 {
            ring.publish(dummy_event(lsn));
        }

        match ring.read_since(7, 10) {
            ReadSinceResult::Events(evs) => {
                let lsns: Vec<u64> = evs.iter().map(|e| e.lsn).collect();
                assert_eq!(lsns, vec![8, 9, 10]);
            }
            ReadSinceResult::Lagged { .. } => panic!("unexpected lag before wrap"),
        }

        // Push past capacity (16) so LSNs 1..=9 are evicted.
        for lsn in 11..=25 {
            ring.publish(dummy_event(lsn));
        }
        assert_eq!(ring.oldest_lsn(), Some(10));

        match ring.read_since(5, 3) {
            ReadSinceResult::Lagged {
                oldest_available_lsn,
                events,
            } => {
                assert_eq!(oldest_available_lsn, 10);
                let lsns: Vec<u64> = events.iter().map(|e| e.lsn).collect();
                assert_eq!(lsns, vec![10, 11, 12]);
            }
            ReadSinceResult::Events(_) => panic!("expected lag after wrap"),
        }
    }
}
