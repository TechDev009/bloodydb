//! WAL-coupled CDC ring buffer and predicate-filtered resumable subscription broker.

pub mod broker;
pub mod ring;

pub use broker::{PollBatch, SubscriptionBroker, SubscriptionFilter, SubscriptionId};
pub use ring::{CdcEvent, CdcOp, CdcRingBuffer, ReadSinceResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaEvent {
    pub lsn: u64,
    pub tenant_id: u32,
    pub agent_id: u32,
    pub session_id: u64,
    pub record_id: u64,
    pub ts_ns: u64,
}
