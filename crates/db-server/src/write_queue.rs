//! Lets single-record writes that arrive while the disk is flushing share the next flush.

use std::sync::mpsc::{channel, Sender};
use std::sync::{Mutex, PoisonError};

use db_core::{Clock, DbError, Result, StorageIo};

use crate::service::{BloodyDbService, GroupedPut};

enum Turn {
    Done(Result<u64>),
    /// Commit everything queued so far, this write included.
    Lead,
}

struct Waiting {
    write: GroupedPut,
    turn: Sender<Turn>,
}

#[derive(Default)]
struct State {
    waiting: Vec<Waiting>,
    /// Whether some caller is committing, or has been told to.
    led: bool,
}

/// One caller at a time commits, taking every write queued by the time it has the service. A lone
/// writer is never delayed.
#[derive(Default)]
pub(crate) struct WriteQueue {
    state: Mutex<State>,
}

impl WriteQueue {
    pub(crate) fn put<S: StorageIo + Clone, C: Clock + Clone>(
        &self,
        service: &Mutex<BloodyDbService<S, C>>,
        write: GroupedPut,
    ) -> Result<u64> {
        let (turn, turns) = channel();
        let leads = {
            let mut state = self.lock();
            state.waiting.push(Waiting { write, turn });
            !std::mem::replace(&mut state.led, true)
        };
        let lost = || DbError::Codec("the write was abandoned by a failed commit".into());
        if !leads {
            match turns.recv().map_err(|_| lost())? {
                Turn::Done(result) => return result,
                Turn::Lead => {}
            }
        }
        self.commit(service);
        match turns.recv().map_err(|_| lost())? {
            Turn::Done(result) => result,
            Turn::Lead => Err(lost()),
        }
    }

    fn commit<S: StorageIo + Clone, C: Clock + Clone>(
        &self,
        service: &Mutex<BloodyDbService<S, C>>,
    ) {
        // Also on a panic: a queue left without a leader would hang every later write.
        let _successor = HandOver(self);
        let mut service = service.lock().expect("service lock poisoned");
        let (writes, turns): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lock().waiting)
            .into_iter()
            .map(|w| (w.write, w.turn))
            .unzip();
        for (result, turn) in service.put_group(writes).into_iter().zip(turns) {
            // A caller that has gone away does not need the answer.
            let _ = turn.send(Turn::Done(result));
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // Every update leaves the state consistent, so a poisoned lock is still usable.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Makes the oldest queued writer the next leader, or leaves the queue without one.
struct HandOver<'a>(&'a WriteQueue);

impl Drop for HandOver<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        match state.waiting.first() {
            Some(next) => {
                let _ = next.turn.send(Turn::Lead);
            }
            None => state.led = false,
        }
    }
}
