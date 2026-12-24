//! Which driver calls the card memory in no pool of the layer's comes with.
//!
//! `crate::sessionwatch` says how much of the card's memory in use no pool of
//! `crate::hostmem` names (the driver's and the runtime's own), and on an Arc
//! B580 that grows by hundreds of MB over a long session. It does not say
//! what makes it grow. Here that figure is read right before and right after
//! the calls that can take driver memory ([`probe`]), and the change is
//! charged to the kind of call ([`Call`]).
//!
//! The figure is the process's, so a change made by another thread during a
//! call would be charged to it. A reading counts only when no other probed
//! call ran at any moment of it ([`Gate`]); the others are counted as
//! overlapped. What unprobed work does meanwhile is still in the readings, so
//! a sum is evidence, not an exact account. What the driver takes outside
//! these calls (as a list is recorded, or later on a thread of its own) is in
//! the line's "in none of these calls".
//!
//! Written once a minute with the session watch, and off with it
//! (`LARP_SESSION_WATCH=0`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

/// The kinds of call probed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Call {
    Allocator = 0,
    AllocatorReset,
    List,
    Graphics,
    Compute,
    Heap,
    Committed,
    Submit,
}

const N: usize = 8;
const NAMES: [&str; N] = [
    "allocators made",
    "allocator resets",
    "lists made",
    "graphics pipelines made",
    "compute pipelines made",
    "heaps made",
    "committed resources made",
    "submissions",
];
/// One call in this many is read: resets and submissions come by the
/// thousand a second, and a reading asks the system twice.
const ONE_IN: [u64; N] = [1, 128, 1, 1, 1, 1, 1, 16];

struct Tally {
    calls: AtomicU64,
    clean: AtomicU64,
    overlapped: AtomicU64,
    bytes: AtomicI64,
}

static TALLIES: [Tally; N] = [const {
    Tally {
        calls: AtomicU64::new(0),
        clean: AtomicU64::new(0),
        overlapped: AtomicU64::new(0),
        bytes: AtomicI64::new(0),
    }
}; N];

/// Tells a reading that ran alone from one another reading overlapped.
struct Gate {
    active: AtomicU64,
    begun: AtomicU64,
}

impl Gate {
    const fn new() -> Self {
        Self { active: AtomicU64::new(0), begun: AtomicU64::new(0) }
    }

    /// Enters: this reading's number, or `None` if another is under way.
    fn enter(&self) -> Option<u64> {
        let alone = self.active.fetch_add(1, SeqCst) == 0;
        let number = self.begun.fetch_add(1, SeqCst) + 1;
        alone.then_some(number)
    }

    /// Leaves: whether nothing else entered since `number` was given.
    fn leave(&self, number: Option<u64>) -> bool {
        let alone = number.is_some_and(|n| self.begun.load(SeqCst) == n);
        self.active.fetch_sub(1, SeqCst);
        alone
    }
}

static GATE: Gate = Gate::new();

/// The card's memory in use that no pool of the layer's names.
fn in_no_pool() -> Option<i64> {
    let [own, _] = crate::host::host_if_initialized()?.video_memory_groups()?;
    let card = crate::hostmem::now().total(crate::hostmem::Place::Card);
    Some(own[1] as i64 - card as i64)
}

/// A call under way: dropped once it is done, and once what it made is
/// counted in its pool.
pub(crate) struct Probe {
    call: Call,
    number: Option<u64>,
    before: Option<i64>,
}

/// Reads the memory around a call of kind `call` until the probe is dropped.
/// `None` for a call that is not read. Never to be held into another probe,
/// which would make both overlapped.
#[must_use]
pub(crate) fn probe(call: Call) -> Option<Probe> {
    if !crate::sessionwatch::enabled() {
        return None;
    }
    let nth = TALLIES[call as usize].calls.fetch_add(1, Relaxed);
    if !nth.is_multiple_of(ONE_IN[call as usize]) {
        return None;
    }
    let number = GATE.enter();
    // One that is overlapped already needs no reading.
    let before = number.and_then(|_| in_no_pool());
    Some(Probe { call, number, before })
}

impl Drop for Probe {
    fn drop(&mut self) {
        let after = self.before.and_then(|_| in_no_pool());
        let alone = GATE.leave(self.number);
        let tally = &TALLIES[self.call as usize];
        match (alone, self.before, after) {
            (true, Some(before), Some(after)) => {
                tally.clean.fetch_add(1, Relaxed);
                tally.bytes.fetch_add(after - before, Relaxed);
            }
            _ => {
                tally.overlapped.fetch_add(1, Relaxed);
            }
        }
    }
}

/// A kind's counts since the start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Counts {
    calls: u64,
    clean: u64,
    overlapped: u64,
    bytes: i64,
}

#[derive(Default)]
struct Last {
    secs: f64,
    counts: [Counts; N],
    no_pool: Option<i64>,
    start: Option<i64>,
}

fn mb(bytes: i64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

/// One kind's part of the line: calls, and what the readings of them took.
/// `scaled` is that change times the calls each reading stands for.
fn said(name: &str, now: Counts, then: Counts) -> String {
    let calls = now.calls - then.calls;
    let clean = now.clean - then.clean;
    let bytes = now.bytes - then.bytes;
    let scaled = if clean == 0 { 0.0 } else { mb(bytes) * calls as f64 / clean as f64 };
    format!(
        "{name} {} (+{calls}): {:+.1} MB in {clean} readings alone, {} overlapped, about {scaled:+.1} MB for all",
        now.calls,
        mb(bytes),
        now.overlapped - then.overlapped,
    )
}

/// From the session watch, with the seconds since the last call: the
/// minute's line.
pub(crate) fn second(secs: f64) {
    static LAST: Mutex<Option<Last>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let last = last.get_or_insert_with(Last::default);
    last.secs += secs;
    if last.secs < 60.0 {
        return;
    }
    last.secs = 0.0;
    let Some(no_pool) = in_no_pool() else { return };
    let now: [Counts; N] = std::array::from_fn(|i| {
        let t = &TALLIES[i];
        Counts {
            calls: t.calls.load(Relaxed),
            clean: t.clean.load(Relaxed),
            overlapped: t.overlapped.load(Relaxed),
            bytes: t.bytes.load(Relaxed),
        }
    });
    let start = *last.start.get_or_insert(no_pool);
    let change = no_pool - last.no_pool.unwrap_or(no_pool);
    let read: i64 = now.iter().zip(&last.counts).map(|(n, t)| n.bytes - t.bytes).sum();
    let calls: Vec<String> =
        (0..N).map(|i| said(NAMES[i], now[i], last.counts[i])).collect();
    let (graphics, compute, released) = crate::pipeline::kept_counts();
    let objects: Vec<String> = crate::hostmem::objects()
        .into_iter()
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    let heaps: Vec<String> = crate::heaps::card_heaps()
        .into_iter()
        .map(|(name, n, empty, free)| format!("{name} {n} ({empty} empty, {} MB free)", free >> 20))
        .collect();
    tracing::info!(
        "driver memory: on the card in no pool {:.0} MB ({:+.1} this minute, {:+.1} since the first line), of the minute's change \
         {:+.1} MB in none of these calls' readings; this minute: {}; pipelines kept: graphics {graphics}, compute {compute}, \
         given back unused {released}; host objects alive by pool: {}; heaps on the card: {}",
        mb(no_pool),
        mb(change),
        mb(no_pool - start),
        mb(change - read),
        calls.join("; "),
        objects.join(", "),
        heaps.join(", "),
    );
    last.counts = now;
    last.no_pool = Some(no_pool);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_reading_nothing_overlapped_is_alone() {
        let gate = Gate::new();
        let first = gate.enter();
        assert!(first.is_some());
        assert!(gate.leave(first));

        // One inside another: neither counts.
        let outer = gate.enter();
        let inner = gate.enter();
        assert!(inner.is_none());
        assert!(!gate.leave(inner));
        assert!(!gate.leave(outer));

        // Overlapped at the end only, the other one still under way.
        let early = gate.enter();
        let late = gate.enter();
        assert!(!gate.leave(early));
        assert!(!gate.leave(late));

        // And clean again after them.
        let again = gate.enter();
        assert!(again.is_some());
        assert!(gate.leave(again));
    }

    #[test]
    fn a_kind_says_the_minutes_change_scaled_to_its_calls() {
        let then = Counts { calls: 100, clean: 10, overlapped: 1, bytes: 1 << 20 };
        let now = Counts { calls: 260, clean: 20, overlapped: 4, bytes: 3 << 20 };
        assert_eq!(
            said("submissions", now, then),
            "submissions 260 (+160): +2.0 MB in 10 readings alone, 3 overlapped, about +32.0 MB for all"
        );
        // No reading: nothing is made up.
        assert!(said("lists made", then, then).ends_with("about +0.0 MB for all"));
    }

    #[test]
    fn every_kind_has_a_name_and_a_rate() {
        assert_eq!(Call::Submit as usize, N - 1);
        assert_eq!(NAMES[Call::Submit as usize], "submissions");
        assert!(ONE_IN.iter().all(|&n| n > 0));
    }
}
