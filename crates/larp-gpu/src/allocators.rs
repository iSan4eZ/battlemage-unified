//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether each opened host list takes its own dedicated allocator instead of
/// sharing one per thread/frame (`LARP_ALLOCATOR_PER_LIST`; on by default on
/// Intel Arc Battlemage Xe2 under Windows, `is_intel && !is_xe_hpg`, off on
/// Alchemist Xe-HPG and every other host, whose lists take their allocators as
/// before). From MaxiMaster3557's cnf-larp-arc-b580 (`ed0a635e`, #2246).
///
/// On Intel Arc Battlemage (`32.0.101.9175`), sharing one allocator across many
/// lists grows its command memory past the first 64 KiB piece (`0x8000_xxxx_f000`),
/// triggering `DXGI_ERROR_DEVICE_HUNG` GPU page faults; paired with
/// `LARP_LIST_CUT`, one allocator per list keeps every allocator within its
/// first piece and `FREE` keeps all allocators alive for reuse.
fn per_list_for(asked: Option<&str>, is_intel: bool, is_xe_hpg: bool) -> bool {
    match asked.map(str::trim) {
        Some("0" | "off" | "false") => false,
        Some("1" | "on" | "true") => true,
        _ => is_intel && !is_xe_hpg,
    }
}

fn per_list() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = per_list_for(
            std::env::var("LARP_ALLOCATOR_PER_LIST").ok().as_deref(),
            crate::host::is_intel(),
            crate::host::is_intel_xe_hpg(),
        );
        if on {
            tracing::info!(
                "command allocators: one allocator per host list (LARP_ALLOCATOR_PER_LIST=0: share per thread/frame)"
            );
        }
        on
    })
}

/// The kinds of allocator: direct, copy, and hardware compute (`LARP_ASYNC_COMPUTE_QUEUE`).
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// One of those lists is recording.
    recording: bool,
    /// Reserved by a recording thread ([`Taken`]) or a handoff in progress. The last lease must not reset it here.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

// Reserve across Lease::drop so the last lease does not reset inline.
fn handoff_state(state: &Mutex<State>, release: impl FnOnce()) -> bool {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    if guard.taken || guard.recording || guard.leases != 1 {
        return false;
    }
    guard.taken = true;
    drop(guard);
    release();
    state.lock().unwrap_or_else(|e| e.into_inner()).taken = false;
    true
}

#[test]
fn handoff_releases_exclusive_lease_before_pooling() {
    let state = Mutex::new(State { leases: 1, ..State::default() });
    assert!(handoff_state(&state, || {
        let mut s = state.try_lock().unwrap();
        assert!(s.taken);
        s.leases -= 1;
    }));
    let s = state.lock().unwrap();
    assert_eq!((s.leases, s.recording, s.taken), (0, false, false));
}

impl Lease {
    /// Transfer a closed list's exclusive allocator to the next borrower.
    /// Shared, still-recording and over-cap leases stay for normal retirement.
    pub(crate) fn handoff(slot: &mut Option<Self>) {
        let Some(lease) = slot.as_ref() else { return };
        let cap = idle_cap();
        if cap == 0 {
            return;
        }
        let kind = lease.pooled.kind;
        if cap != usize::MAX && FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].len() >= cap {
            return;
        }
        let pooled = lease.pooled.clone();
        if !handoff_state(&pooled.state, || drop(slot.take())) {
            return;
        }
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        if free[kind].len() < cap {
            free[kind].push(Idle::NeedsReset(pooled));
        }
        // If another handoff filled the bucket, FREE drops before pooled.
    }

    pub(crate) fn recording(&self) -> bool {
        self.recording.load(Relaxed)
    }

    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Both states count against the same per-kind idle cap.
enum Idle<T> {
    Ready(T),
    NeedsReset(T),
}

impl<T> Idle<T> {
    fn borrow_reset(self, reset: impl FnOnce(&T)) -> T {
        match self {
            Self::Ready(p) => p,
            Self::NeedsReset(p) => {
                reset(&p);
                p
            }
        }
    }
}

static FREE: Mutex<[Vec<Idle<Arc<Pooled>>>; 3]> = Mutex::new([Vec::new(), Vec::new(), Vec::new()]);

#[test]
fn borrower_resets_handed_off_allocator_before_use() {
    use std::cell::Cell;
    let pending = Idle::NeedsReset(Cell::new(0));
    let borrowed = pending.borrow_reset(|calls| calls.set(calls.get() + 1));
    assert_eq!(borrowed.get(), 1);
    Idle::Ready(borrowed).borrow_reset(|_| panic!("already reset"));
}

/// Global idle allocator cap for the shared `FREE` pool.
/// Caps only Intel Arc Alchemist (`small_card && is_xe_hpg && !per_list`),
/// leaving Battlemage (`per_list`), large cards (`!small_card`), non-Intel 8 GB
/// cards (NVIDIA/AMD), and Wine/Proton unbounded.
fn global_idle_cap(
    small_card: bool,
    is_xe_hpg: impl FnOnce() -> bool,
    per_list: impl FnOnce() -> bool,
    over_target: impl FnOnce() -> bool,
) -> usize {
    if !small_card || !is_xe_hpg() || per_list() {
        usize::MAX
    } else if over_target() {
        12
    } else {
        16
    }
}

fn idle_cap() -> usize {
    // Neither last-lease return nor early handoff may evict an allocator
    // while other Intel command lists are running (#2246).
    if crate::host::is_intel() && crate::list::keep_command_memory() {
        return usize::MAX;
    }
    global_idle_cap(
        crate::cardmem::small_card(),
        crate::host::is_intel_xe_hpg,
        per_list,
        crate::cardmem::over_target,
    )
}

fn reset_allocator(pooled: &Pooled) {
    let _probe = crate::drivermem::probe(crate::drivermem::Call::AllocatorReset);
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
}

/// Resets an allocator no lease and no thread holds and keeps it for reuse.
fn free(pooled: Arc<Pooled>) {
    reset_allocator(&pooled);
    let kind = pooled.kind;
    let cap = idle_cap();
    let excess = {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = &mut free[kind];
        bucket.push(Idle::Ready(pooled));
        if bucket.len() > cap {
            bucket.split_off(cap)
        } else {
            Vec::new()
        }
    };
    drop(excess);
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use super::{drain_preserving_capacity, global_idle_cap, per_list_for};

    #[test]
    fn global_idle_cap_leaves_battlemage_and_non_intel_unbounded_and_caps_alchemist_small_card_shared() {
        let unneeded = || panic!("unbounded pool took LOOK");
        for (small, hpg, per_list) in [
            (false, false, false),
            (false, true, false),
            (false, false, true),
            (true, false, false),
            (true, true, true),
        ] {
            assert_eq!(global_idle_cap(small, || hpg, || per_list, unneeded), usize::MAX);
        }
        assert_eq!(global_idle_cap(true, || true, || false, || false), 16);
        assert_eq!(global_idle_cap(true, || true, || false, || true), 12);
    }

    #[test]
    fn per_list_defaults_and_overrides() {
        // Battlemage (Xe2) keeps one allocator per host list by default.
        assert!(per_list_for(None, true, false));
        // Alchemist (Xe-HPG) defaults to shared allocators.
        assert!(!per_list_for(None, true, true));
        // NVIDIA / AMD stay shared by default.
        assert!(!per_list_for(None, false, false));

        // Explicit env overrides always win on both Battlemage and Alchemist.
        for off in ["0", "off", "false", " 0 "] {
            assert!(!per_list_for(Some(off), true, false));
            assert!(!per_list_for(Some(off), true, true));
            assert!(!per_list_for(Some(off), false, false));
        }
        for on in ["1", "on", "true", " 1 "] {
            assert!(per_list_for(Some(on), true, false));
            assert!(per_list_for(Some(on), true, true));
            assert!(per_list_for(Some(on), false, false));
        }
        // Unrecognized values fall back to hardware defaults.
        assert!(per_list_for(Some("maybe"), true, false));
        assert!(!per_list_for(Some("maybe"), true, true));
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()] }) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = if per_list() {
        let p = take(kind, false)?;
        claim(&p, frame);
        p
    } else {
        TAKEN
            .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
                let mut taken = taken.borrow_mut();
                if taken.frame != frame {
                    taken.let_go();
                    taken.frame = frame;
                }
                let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
                match found {
                    Some(p) => Ok(p),
                    None => {
                        let p = take(kind, true)?;
                        claim(&p, frame);
                        taken.by_kind[kind].push(p.clone());
                        Ok(p)
                    }
                }
            })
            .unwrap_or_else(|_| {
                // The thread is ending: one allocator for this list alone.
                let p = take(kind, false)?;
                claim(&p, frame);
                Ok(p)
            })?
    };
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let kept = FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
    let pooled = match kept {
        // Outside FREE, before claim and before any command list can open.
        Some(idle) => idle.borrow_reset(|p| reset_allocator(p)),
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(
                match kind {
                    COPY => "copy command allocator",
                    COMPUTE => "compute command allocator",
                    _ => "command allocator",
                },
                0,
            );
            let _probe = crate::drivermem::probe(crate::drivermem::Call::Allocator);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled { allocator, kind, state: Mutex::default() })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| {
        let _probe = crate::drivermem::probe(crate::drivermem::Call::List);
        // SAFETY: as above.
        unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) }
    })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    let _probe = crate::drivermem::probe(crate::drivermem::Call::List);
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

/// A new `ID3D12GraphicsCommandList7` of `kind`, closed, on no allocator
/// ([`open`] opens it).
pub(crate) fn closed_list7(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList7> {
    use windows::core::Interface;
    let _probe = crate::drivermem::probe(crate::drivermem::Call::List);
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): untouched host lists skipped without
/// submission (`crate::host::HostList::untouched`: no draw, dispatch, copy,
/// clear, texture state, barrier, or bottom-of-pipe write).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// An untouched host list with no work was skipped without submission (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn skipped_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// Read-only snapshot of `(alive, free)` command allocators for `sessionwatch`.
pub(crate) fn counts() -> (u64, usize) {
    let free = FREE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(Vec::len)
        .sum::<usize>();
    (COUNTS[ALIVE].load(Relaxed), free)
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let (alive, free) = counts();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists skipped as untouched (no work or barriers) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {alive} alive, {free} of them idle; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        skipped as f64 / frames,
    );
}
