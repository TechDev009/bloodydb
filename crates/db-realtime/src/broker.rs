//! Predicate-filtered resumable live subscriptions backed by `CdcRingBuffer`.

use std::collections::HashMap;

use db_core::{hash_attr, AttrVal, BranchId, Record};

use crate::ring::{CdcEvent, CdcOp, CdcRingBuffer, ReadSinceResult};

/// Opaque handle identifying a registered live subscription.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubscriptionId(pub u64);

/// Compiled subscription filter evaluated in O(1) against each `CdcEvent`.
#[derive(Debug, Clone, Default)]
pub struct SubscriptionFilter {
    pub branch_id: Option<BranchId>,
    pub tenant_id: Option<u32>,
    pub agent_id: Option<u32>,
    pub session_id: Option<u64>,
    pub required_attr_hashes: Vec<u64>,
    pub include_deletes: bool,
}

impl SubscriptionFilter {
    pub fn with_attr(mut self, key_id: u32, val: &AttrVal) -> Self {
        self.required_attr_hashes.push(hash_attr(key_id, val));
        self
    }

    /// Returns `true` if `event` satisfies every active predicate in this filter.
    pub fn matches(&self, event: &CdcEvent) -> bool {
        if matches!(event.op, CdcOp::Delete) && !self.include_deletes {
            return false;
        }
        if self.branch_id.is_some_and(|b| b != event.branch_id) {
            return false;
        }
        if self.tenant_id.is_some_and(|t| t != event.tenant_id) {
            return false;
        }
        if self.agent_id.is_some_and(|a| a != event.agent_id) {
            return false;
        }
        if self.session_id.is_some_and(|s| s != event.session_id) {
            return false;
        }
        if !self.required_attr_hashes.is_empty() && !matches!(event.op, CdcOp::Delete) {
            for req in &self.required_attr_hashes {
                if !event.attr_hashes.contains(req) {
                    return false;
                }
            }
        }
        true
    }
}

/// Batch returned by `SubscriptionBroker::poll`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PollBatch {
    pub events: Vec<CdcEvent>,
    pub cursor_lsn: u64,
    /// Set to `Some(oldest_available_lsn)` if the ring wrapped past the subscriber's previous cursor.
    pub lagged_to_lsn: Option<u64>,
}

#[derive(Debug)]
struct SubscriptionState {
    filter: SubscriptionFilter,
    cursor_lsn: u64,
}

/// Shard-local pub/sub broker coupling durable WAL commits to resumable filtered subscribers.
#[derive(Debug)]
pub struct SubscriptionBroker {
    ring: CdcRingBuffer,
    subs: HashMap<SubscriptionId, SubscriptionState>,
    next_sub_id: u64,
}

impl SubscriptionBroker {
    pub fn new(ring_capacity: usize) -> Self {
        Self {
            ring: CdcRingBuffer::with_capacity(ring_capacity),
            subs: HashMap::new(),
            next_sub_id: 1,
        }
    }

    pub fn latest_lsn(&self) -> u64 {
        self.ring.latest_lsn()
    }

    /// Registers a resumable subscription starting strictly after `from_lsn`.
    pub fn subscribe(&mut self, filter: SubscriptionFilter, from_lsn: u64) -> SubscriptionId {
        let id = SubscriptionId(self.next_sub_id);
        self.next_sub_id += 1;
        self.subs.insert(
            id,
            SubscriptionState {
                filter,
                cursor_lsn: from_lsn,
            },
        );
        id
    }

    pub fn unsubscribe(&mut self, id: SubscriptionId) -> bool {
        self.subs.remove(&id).is_some()
    }

    pub fn publish_event(&mut self, event: CdcEvent) {
        self.ring.publish(event);
    }

    pub fn publish_put(&mut self, branch_id: BranchId, ts_ns: u64, record: &Record) {
        self.ring.publish(CdcEvent::from_put(branch_id, ts_ns, record));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish_delete(
        &mut self,
        branch_id: BranchId,
        lsn: u64,
        ts_ns: u64,
        record_id: u64,
        tenant_id: u32,
        agent_id: u32,
        session_id: u64,
    ) {
        self.ring.publish(CdcEvent::from_delete(
            branch_id, lsn, ts_ns, record_id, tenant_id, agent_id, session_id,
        ));
    }

    /// Polls up to `max_events` matching events for `sub_id` and advances its cursor LSN.
    pub fn poll(&mut self, sub_id: SubscriptionId, max_events: usize) -> Option<PollBatch> {
        let sub = self.subs.get_mut(&sub_id)?;
        let raw = self.ring.read_since(sub.cursor_lsn, self.ring.capacity());
        let (lagged_to_lsn, all_events) = match raw {
            ReadSinceResult::Events(evs) => (None, evs),
            ReadSinceResult::Lagged {
                oldest_available_lsn,
                events,
            } => (Some(oldest_available_lsn), events),
        };

        let mut matched = Vec::new();
        let mut last_scanned_lsn = sub.cursor_lsn;
        for ev in all_events {
            if matched.len() >= max_events {
                break;
            }
            last_scanned_lsn = ev.lsn;
            if sub.filter.matches(&ev) {
                matched.push(ev);
            }
        }
        sub.cursor_lsn = last_scanned_lsn;

        Some(PollBatch {
            events: matched,
            cursor_lsn: sub.cursor_lsn,
            lagged_to_lsn,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use db_core::MAIN_BRANCH_ID;

    fn sample_record(id: u64, lsn: u64, tenant_id: u32, kind: &str) -> Record {
        let mut rec = Record {
            id,
            lsn,
            tenant_id,
            agent_id: 9,
            session_id: 50,
            created_at_ns: lsn * 10,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(format!("msg-{id}")),
            vector: None,
            edges: Default::default(),
            blob_ref: None,
        };
        rec.attrs.push((1, AttrVal::Str(kind.to_string())));
        rec
    }

    #[test]
    fn broker_filters_by_branch_tenant_attr_and_resumes_by_lsn() {
        let mut broker = SubscriptionBroker::new(32);

        let filter = SubscriptionFilter {
            branch_id: Some(MAIN_BRANCH_ID),
            tenant_id: Some(7),
            include_deletes: true,
            ..Default::default()
        }
        .with_attr(1, &AttrVal::Str("alert".into()));

        let sub = broker.subscribe(filter, 0);

        broker.publish_put(MAIN_BRANCH_ID, 100, &sample_record(1, 1, 7, "alert"));
        broker.publish_put(MAIN_BRANCH_ID, 101, &sample_record(2, 2, 7, "debug"));
        broker.publish_put(MAIN_BRANCH_ID, 102, &sample_record(3, 3, 99, "alert"));
        broker.publish_put(2, 103, &sample_record(4, 4, 7, "alert")); // other branch
        broker.publish_delete(MAIN_BRANCH_ID, 5, 104, 1, 7, 9, 50);

        let batch1 = broker.poll(sub, 10).expect("sub exists");
        assert!(batch1.lagged_to_lsn.is_none());
        assert_eq!(batch1.cursor_lsn, 5);
        assert_eq!(batch1.events.len(), 2);
        assert_eq!(batch1.events[0].record_id, 1);
        assert_eq!(batch1.events[0].op, CdcOp::Put);
        assert_eq!(batch1.events[1].record_id, 1);
        assert_eq!(batch1.events[1].op, CdcOp::Delete);

        // Polling again with no new events returns empty without re-delivering.
        let batch2 = broker.poll(sub, 10).expect("sub exists");
        assert!(batch2.events.is_empty());
        assert_eq!(batch2.cursor_lsn, 5);
    }
}
