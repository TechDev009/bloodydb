//! Phase 4 CDC fan-out benchmark gate: 1,000 concurrent filtered subscribers, p99 < 500 µs.

use std::time::Instant;

use db_core::{AttrVal, Record, MAIN_BRANCH_ID};
use db_realtime::{CdcEvent, SubscriptionBroker, SubscriptionFilter};

fn make_record(id: u64, lsn: u64, tenant_id: u32, agent_id: u32) -> Record {
    let mut rec = Record {
        id,
        lsn,
        tenant_id,
        agent_id,
        session_id: 1,
        created_at_ns: lsn * 1_000,
        expires_at_ns: 0,
        importance: 1.0,
        attrs: Default::default(),
        text: Some(format!("cdc event {id}")),
        vector: None,
        edges: Default::default(),
        blob_ref: None,
    };
    rec.attrs.push((1, AttrVal::Str("alert".into())));
    rec
}

#[test]
fn cdc_fanout_1000_subscribers_under_500us_p99() {
    let mut broker = SubscriptionBroker::new(4096);

    // Register 1,000 concurrent filtered subscribers across 100 tenants x 10 agents.
    for t in 1..=100u32 {
        for a in 1..=10u32 {
            let filter = SubscriptionFilter {
                branch_id: Some(MAIN_BRANCH_ID),
                tenant_id: Some(t),
                agent_id: Some(a),
                include_deletes: true,
                ..Default::default()
            }
            .with_attr(1, &AttrVal::Str("alert".into()));
            broker.subscribe(filter, 0);
        }
    }
    assert_eq!(broker.subscriber_count(), 1_000);

    // Measure 1,000 publish + compiled-index fan-out operations.
    let mut latencies_ns = Vec::with_capacity(1_000);
    for i in 1..=1_000u64 {
        let tenant = ((i - 1) % 100) as u32 + 1;
        let agent = (((i - 1) / 100) % 10) as u32 + 1;
        let rec = make_record(i, i, tenant, agent);
        let event = CdcEvent::from_put(MAIN_BRANCH_ID, i * 1_000, &rec);

        let t0 = Instant::now();
        let matched = broker.publish_and_fanout(event);
        let elapsed = t0.elapsed().as_nanos() as u64;
        assert_eq!(matched.len(), 1);
        latencies_ns.push(elapsed);
    }

    latencies_ns.sort_unstable();
    let p50_us = latencies_ns[latencies_ns.len() / 2] as f64 / 1_000.0;
    let p99_us = latencies_ns[(latencies_ns.len() * 99) / 100] as f64 / 1_000.0;
    let max_us = *latencies_ns.last().unwrap() as f64 / 1_000.0;

    println!(
        "[bench_cdc_fanout] 1,000 subscribers | p50 = {p50_us:.2} us | p99 = {p99_us:.2} us | max = {max_us:.2} us"
    );
    assert!(
        p99_us < 500.0,
        "CDC fan-out p99 {p99_us:.2} us exceeded 500 us gate"
    );
}
