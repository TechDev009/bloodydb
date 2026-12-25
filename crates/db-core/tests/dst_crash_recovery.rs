//! Phase 5 Deterministic Simulation Testing (DST) Gate:
//! 10,000-seed crash-recovery fuzz suite asserting zero acknowledged write loss across
//! puts, group-committed batches, deletes, TTL expiration, WAL rotation, L0->L1->L2 compaction,
//! zero-copy MVCC branch forks/drops, and torn-tail crashes.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use db_core::{
    branch_flags, AttrVal, BranchId, BranchPolicy, Clock, MemoryStorageIo, MockClock, Record,
    ShardEngine, StorageIo, MAIN_BRANCH_ID,
};
use smallvec::smallvec;

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn prod_main_policy() -> BranchPolicy {
    BranchPolicy {
        branch_id: MAIN_BRANCH_ID,
        parent_branch_id: MAIN_BRANCH_ID,
        fork_lsn: 0,
        created_at_ns: 1_000,
        expires_at_ns: 0,
        tombstone_retention_ns: 86_400_000_000_000,
        flags: branch_flags::PROTECTED_PROD,
    }
}

fn make_record(id: u64, agent_id: u32, text: String, expires_at_ns: u64) -> Record {
    Record {
        id,
        lsn: 0,
        tenant_id: 1,
        agent_id,
        session_id: 1,
        created_at_ns: 1_000,
        expires_at_ns,
        importance: 0.75,
        attrs: smallvec![(1, AttrVal::Str(format!("k{}", id % 4)))],
        text: Some(text),
        vector: None,
        edges: smallvec![],
        blob_ref: None,
    }
}

#[test]
fn dst_10000_seed_crash_recovery_zero_acknowledged_write_loss() {
    const TOTAL_SEEDS: u64 = 10_000;
    const STEPS_PER_SEED: u64 = 18;
    let t0 = Instant::now();

    let mut total_crashes = 0u64;
    let mut total_flushes = 0u64;
    let mut total_l1_compactions = 0u64;
    let mut total_l2_compactions = 0u64;
    let mut total_branches = 0u64;

    for seed in 1u64..=TOTAL_SEEDS {
        let mut rng = XorShift64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(10_000));
        let root = PathBuf::from(format!("/dst10k_{seed}"));

        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();

        type Oracle = BTreeMap<u64, Option<(String, u64)>>;
        let mut oracle: Oracle = BTreeMap::new();
        let mut active_child: Option<(BranchId, Oracle)> = None;

        for step in 0..STEPS_PER_SEED {
            let op = rng.next() % 18;
            let rec_id = (rng.next() % 12) + 1;

            if op < 5 {
                let ttl = if rng.next().is_multiple_of(6) {
                    clock.now_ns() + 400
                } else {
                    0
                };
                let text = format!("s{seed}-{step}");
                engine
                    .put(
                        MAIN_BRANCH_ID,
                        make_record(rec_id, (rec_id % 3) as u32, text.clone(), ttl),
                    )
                    .unwrap();
                oracle.insert(rec_id, Some((text, ttl)));
            } else if op < 7 {
                let b2 = (rec_id % 12) + 1;
                let t1 = format!("b1-{seed}-{step}");
                let t2 = format!("b2-{seed}-{step}");
                engine
                    .put_batch(
                        MAIN_BRANCH_ID,
                        vec![
                            make_record(rec_id, 1, t1.clone(), 0),
                            make_record(b2, 2, t2.clone(), 0),
                        ],
                    )
                    .unwrap();
                oracle.insert(rec_id, Some((t1, 0)));
                oracle.insert(b2, Some((t2, 0)));
            } else if op < 9 {
                engine.delete(MAIN_BRANCH_ID, rec_id).unwrap();
                oracle.insert(rec_id, None);
            } else if op < 12 {
                if engine.flush_memtable(MAIN_BRANCH_ID).unwrap().is_some() {
                    total_flushes += 1;
                }
            } else if op == 12 {
                if engine.compact_l0_to_l1(MAIN_BRANCH_ID).unwrap().is_some() {
                    total_l1_compactions += 1;
                }
            } else if op == 13 {
                if engine.compact_l1_to_l2(MAIN_BRANCH_ID).unwrap().is_some() {
                    total_l2_compactions += 1;
                }
            } else if op == 14 {
                if let Some((child_id, child_oracle)) = active_child.take() {
                    let now = clock.now_ns();
                    for id in 1u64..=12 {
                        let expected = child_oracle.get(&id).and_then(|opt| {
                            opt.as_ref().and_then(|(txt, exp)| {
                                if *exp != 0 && *exp <= now {
                                    None
                                } else {
                                    Some(txt.as_str())
                                }
                            })
                        });
                        let actual = engine
                            .get_owned(child_id, id, None)
                            .unwrap()
                            .and_then(|r| r.text);
                        assert_eq!(
                            actual.as_deref(),
                            expected,
                            "DST10K child mismatch seed={seed} step={step} id={id}"
                        );
                    }
                    let _ = engine.drop_branch(child_id).unwrap();
                } else {
                    let child_id = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
                    active_child = Some((child_id, oracle.clone()));
                    total_branches += 1;
                }
            } else {
                // Inject torn in-flight WAL tail and hard-crash + reboot.
                let wal_path = engine.wal_file_path(MAIN_BRANCH_ID).unwrap().to_path_buf();
                let tail_off = engine.wal_write_offset(MAIN_BRANCH_ID).unwrap();
                io.write_at(&wal_path, tail_off, b"TORN_TAIL_FRAME_BYTES")
                    .unwrap();
                drop(engine);
                total_crashes += 1;

                engine = ShardEngine::open(
                    Arc::clone(&io),
                    Arc::clone(&clock),
                    root.clone(),
                    0,
                    prod_main_policy(),
                )
                .unwrap();
            }

            clock.advance_ns(100);
        }

        if let Some((child_id, _)) = active_child.take() {
            let _ = engine.drop_branch(child_id).unwrap();
        }

        drop(engine);
        let recovered = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root,
            0,
            prod_main_policy(),
        )
        .unwrap();
        let now = clock.now_ns();

        for id in 1u64..=12 {
            let expected = oracle.get(&id).and_then(|opt| {
                opt.as_ref().and_then(|(txt, exp)| {
                    if *exp != 0 && *exp <= now {
                        None
                    } else {
                        Some(txt.as_str())
                    }
                })
            });
            let actual = recovered
                .get_owned(MAIN_BRANCH_ID, id, None)
                .unwrap()
                .and_then(|r| r.text);
            assert_eq!(
                actual.as_deref(),
                expected,
                "DST10K post-reboot mismatch seed={seed} id={id}"
            );
        }
    }

    let elapsed = t0.elapsed();
    println!(
        "[dst_10000_seeds] PASSED 10,000 seeds in {:.2}s | crashes={total_crashes} flushes={total_flushes} L1={total_l1_compactions} L2={total_l2_compactions} branches={total_branches}",
        elapsed.as_secs_f64()
    );
}
