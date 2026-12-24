//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::{OsStr, c_void};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Default heap size (128 MiB), opt-in compact heap size (32 MiB via
/// `LARP_CARD_COMPACT=1`), physical small-card (`< 10 GiB`) heap sizes
/// (4 MiB card >= `rt.rs` `POOL_CHUNK` 1 MiB / `BLOCK_CHUNK` 64 KiB; 8 MiB PC),
/// spare empty heap counts, and the largest buffer cut from a heap (larger ones
/// are committed, as before).
const HEAP: u64 = 128 << 20;
const COMPACT_HEAP: u64 = 32 << 20;
const HEAP_CARD_SMALL_CARD: u64 = 4 << 20;
const HEAP_PC_SMALL_CARD: u64 = 8 << 20;
const FIXED_TILE_HEAP: u64 = 4 << 20;
const DEFAULT_SPARE: usize = 1;
const COMPACT_SPARE: usize = 3;
const MOST: u64 = 32 << 20;
const KINDS: usize = 5;

const COMPACT_WORDS: [&str; 8] = ["0", "off", "false", "no", "1", "on", "true", "yes"];

fn parse_compact(value: Option<&OsStr>) -> bool {
    matches!(
        larp_core::switch::word_in("LARP_CARD_COMPACT", value, &COMPACT_WORDS),
        Some("1" | "on" | "true" | "yes")
    )
}

fn card_compact() -> bool {
    static COMPACT: OnceLock<bool> = OnceLock::new();
    *COMPACT.get_or_init(|| {
        let on = parse_compact(std::env::var_os("LARP_CARD_COMPACT").as_deref());
        if on {
            tracing::info!(
                heap_mb = COMPACT_HEAP >> 20,
                spare = COMPACT_SPARE,
                "placed-buffer heaps: compact mode enabled (LARP_CARD_COMPACT)"
            );
        }
        on
    })
}

fn heap_size_for(compact: bool, small_card: bool, kind: Kind) -> u64 {
    if kind == Kind::CardTilesFixed {
        FIXED_TILE_HEAP
    } else if small_card {
        if kind == Kind::Card { HEAP_CARD_SMALL_CARD } else { HEAP_PC_SMALL_CARD }
    } else if compact {
        COMPACT_HEAP
    } else {
        HEAP
    }
}

fn piece_cap_for(compact: bool, small_card: bool, kind: Kind) -> u64 {
    MOST.min(heap_size_for(compact, small_card, kind))
}

/// Under `compact` streamed geometry's chunks go to the small heaps too: they stay for minutes,
/// and one of them in a general heap keeps the whole heap once the frame's scratch in it is gone.
fn tiles_kind_for(kind: Kind, pool: crate::hostmem::Pool, len: u64, compact: bool) -> Kind {
    use crate::hostmem::Pool;
    let long_lived = pool == Pool::RayTracing || (compact && pool == Pool::Geometry);
    if kind == Kind::Card && long_lived && len <= FIXED_TILE_HEAP {
        Kind::CardTilesFixed
    } else {
        kind
    }
}

fn spare_heaps_for(compact: bool) -> usize {
    if compact { COMPACT_SPARE } else { DEFAULT_SPARE }
}

fn spare_for_put_back(
    base_spare: usize,
    small_card: bool,
    is_xe_hpg: bool,
    over_target: bool,
    kind: Kind,
) -> usize {
    match kind {
        Kind::CardTilesFixed => if small_card { 0 } else { 1 },
        Kind::Shared if small_card && is_xe_hpg => if over_target { 4 } else { 8 },
        Kind::ReadBack | Kind::Shared if small_card && over_target => 0,
        _ => base_spare,
    }
}

fn heap_size(kind: Kind) -> u64 {
    heap_size_for(card_compact(), crate::cardmem::small_card(), kind)
}

fn spare_heaps() -> usize {
    spare_heaps_for(card_compact())
}

/// The empty general card heaps kept in compact mode: one while the card's use is past the
/// layer's target, where the others are memory something else needs.
fn compact_card_spare(base_spare: usize, compact: bool, over_target: bool) -> usize {
    if compact && over_target { base_spare.min(DEFAULT_SPARE) } else { base_spare }
}

/// Whether the card had no room under the target at the last look: an atomic, so it may be
/// asked under any lock.
fn no_room() -> bool {
    crate::cardmem::room().1 == Some(0)
}

fn should_release_empty(other_empty_count: usize, spare: usize) -> bool {
    other_empty_count >= spare
}

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`piece_cap_for`] (the caller commits it).
fn piece_len_for(size: u64, compact: bool, small_card: bool, kind: Kind) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= piece_cap_for(compact, small_card, kind)).then_some(len)
}

#[cfg(test)]
fn piece_len(size: u64) -> Option<u64> {
    piece_len_for(size, false, false, Kind::Card)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// Card-local 4 MiB heaps dedicated to fixed-size sparse ray-tracing tile
    /// chunks (`Pool::RayTracing`, `<= FIXED_TILE_HEAP`) so long-lived RT tiles
    /// do not pin 128 MiB general card heaps.
    CardTilesFixed = 4,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if matches!(self, Kind::Card | Kind::CardTilesFixed) {
            crate::hostmem::Place::Card
        } else {
            crate::hostmem::Place::Pc
        }
    }

    fn from_index(index: usize) -> Option<Kind> {
        match index {
            0 => Some(Kind::Card),
            1 => Some(Kind::Upload),
            2 => Some(Kind::ReadBack),
            3 => Some(Kind::Shared),
            4 => Some(Kind::CardTilesFixed),
            _ => None,
        }
    }
}

struct Heap<T = ID3D12Heap> {
    heap: T,
    size: u64,
    free: Free,
}

impl<T> Heap<T> {
    fn empty(&self) -> bool {
        self.free.empty(self.size)
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Whether a new heap creation may start now, without mutating state.
    fn may_begin(&self, now: impl FnOnce() -> Instant) -> bool {
        match *self {
            Self::Ready(_) => true,
            Self::Cooling(_, until) => now() >= until,
            Self::Retrying(_) | Self::Refused => false,
        }
    }

    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool<T = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<T>>>,
    creation: HeapCreation,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum HeapRequest<T> {
    Existing(T, usize, u64),
    Grow(u64),
}

impl<T: Clone> Pool<T> {
    /// Try to satisfy `len` from an existing heap without mutating `creation`.
    fn take_existing(&mut self, len: u64) -> Option<(T, usize, u64)> {
        let fullest = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free);
        if let Some((_, i, at, n)) = fullest
            && let Some(h) = self.heaps[i].as_mut()
        {
            h.free.take(at, n, len);
            return Some((h.heap.clone(), i, at));
        }
        None
    }

    /// Take an existing fit before consulting the growth cooldown.
    fn request(&mut self, len: u64, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        if let Some((heap, i, at)) = self.take_existing(len) {
            return Some(HeapRequest::Existing(heap, i, at));
        }
        self.creation.begin(now).map(HeapRequest::Grow)
    }
}

static POOLS: Mutex<[Pool; KINDS]> = Mutex::new(
    [const { Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) } }; KINDS],
);

/// Serializes `CreateHeap` per heap kind so concurrent misses share the newly
/// installed heap instead of racing to create duplicate heaps.
///
/// Strict lock order: `GROWTH[kind]` -> `POOLS`. Never acquire `GROWTH` while
/// holding `POOLS`, and never hold `POOLS` across `CreateHeap` or residency calls.
static GROWTH: [Mutex<()>; KINDS] = [const { Mutex::new(()) }; KINDS];

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; KINDS]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with `POOLS` unlocked so
/// that a creation (a driver call of up to 128 MiB) never holds up the buffers
/// the host gives back ([`put_back`]) or another fast-path take that finds room.
/// `GROWTH[kind]` serializes creations of the same kind (strict lock order
/// `GROWTH[kind]` -> `POOLS`), re-running [`Pool::request`] after acquiring
/// `GROWTH[kind]` so concurrent misses reuse the heap just installed instead of
/// creating redundant ones. Out of memory pauses growth of that kind and admits
/// one retry at a time.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let size = heap_size(kind);
    if len > size {
        return None;
    }
    // Fast path: reuse an existing heap without taking `GROWTH[kind]`, and
    // skip slow-path serialization when creation is cooling or refused (without
    // mutating `Cooling -> Retrying`).
    {
        let mut p = pools();
        let pool = &mut p[kind as usize];
        if let Some(existing) = pool.take_existing(len) {
            return Some(existing);
        }
        if !pool.creation.may_begin(Instant::now) {
            return None;
        }
    }
    let _growth = GROWTH[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    let attempt = match pools()[kind as usize].request(len, Instant::now)? {
        HeapRequest::Existing(heap, number, at) => return Some((heap, number, at)),
        HeapRequest::Grow(attempt) => attempt,
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTilesFixed => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let _probe = crate::drivermem::probe(crate::drivermem::Call::Heap);
    // SAFETY: plain creation (`POOLS` is unlocked while `GROWTH[kind]` is held).
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::residency::set_heap(
        device,
        &heap,
        if matches!(kind, Kind::Card | Kind::CardTilesFixed) {
            crate::residency::Priority::Critical
        } else {
            crate::residency::Priority::Low
        },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let made = Heap {
        heap: heap.clone(),
        size,
        free: Free::first_taken(size, len),
    };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    let recovered = pool.creation.succeeded(attempt);
    drop(pools);
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        let base_spare = spare_heaps();
        let small = crate::cardmem::small_card();
        let spare = match Kind::from_index(kind) {
            Some(k @ Kind::CardTilesFixed) => spare_for_put_back(base_spare, small, false, false, k),
            Some(k) if small && matches!(k, Kind::ReadBack | Kind::Shared) => {
                spare_for_put_back(
                    base_spare,
                    true,
                    crate::host::is_intel_xe_hpg(),
                    crate::cardmem::over_target(),
                    k,
                )
            }
            Some(Kind::Card) => compact_card_spare(base_spare, card_compact(), no_room()),
            _ => base_spare,
        };
        let other_empty = pool
            .heaps
            .iter()
            .enumerate()
            .filter(|(i, h)| *i != heap && h.as_ref().is_some_and(Heap::empty))
            .count();
        if pool.heaps[heap].as_ref().is_some_and(Heap::empty)
            && should_release_empty(other_empty, spare)
        {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        let place = Kind::from_index(kind).map_or(crate::hostmem::Place::Pc, Kind::place);
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Takes the empty heaps of `pool` past `keep` out of it.
fn take_empty_past<T>(pool: &mut Pool<T>, keep: usize) -> Vec<Heap<T>> {
    let mut kept = 0;
    let mut gone = Vec::new();
    for slot in &mut pool.heaps {
        if slot.as_ref().is_some_and(Heap::empty) {
            if kept < keep {
                kept += 1;
            } else {
                gone.extend(slot.take());
            }
        }
    }
    gone
}

/// Once a second: in compact mode with no room under the target, the spare card heaps made
/// while there was room go back but for one ([`compact_card_spare`]); [`put_back`] alone looks
/// at a heap only as its last piece returns.
pub(crate) fn trim_second() {
    if !card_compact() || !no_room() {
        return;
    }
    let gone = take_empty_past(&mut pools()[Kind::Card as usize], DEFAULT_SPARE);
    // Dropped outside the lock: the host's release of the heaps.
    for h in gone {
        crate::hostmem::heap_of_pieces_gone(Kind::Card.place(), h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// The card's heaps for the log: for the general and the small ones, how many there are, how
/// many of them are empty, and their free bytes.
pub(crate) fn card_heaps() -> [(&'static str, usize, usize, u64); 2] {
    let pools = pools();
    [("general", Kind::Card), ("4 MB", Kind::CardTilesFixed)].map(|(name, kind)| {
        let heaps = pools[kind as usize].heaps.iter().flatten();
        let (mut n, mut empty, mut free) = (0, 0, 0);
        for h in heaps {
            n += 1;
            empty += usize::from(h.empty());
            free += h.free.bytes;
        }
        (name, n, empty, free)
    })
}

/// Releases every currently empty card heap (outside the pool lock), returning
/// how many were given back. Called when frame generation re-arms under VRAM
/// pressure so an idle spare heap does not block context recreation.
pub(crate) fn trim_for_watch() -> u64 {
    let gone: Vec<(Kind, Heap)> = {
        let mut pools = pools();
        let mut gone = Vec::new();
        for kind in [Kind::Card, Kind::CardTilesFixed] {
            let pool = &mut pools[kind as usize];
            for slot in &mut pool.heaps {
                if let Some(h) = slot.take_if(|h| h.empty()) {
                    gone.push((kind, h));
                }
            }
        }
        gone
    };
    let n = gone.len() as u64;
    for (kind, h) in gone {
        crate::hostmem::heap_of_pieces_gone(kind.place(), h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
    n
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = piece_len_for(size, card_compact(), crate::cardmem::small_card(), kind)?;
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    let kind = tiles_kind_for(kind, pool, len, card_compact());
    let cap = piece_cap_for(card_compact(), crate::cardmem::small_card(), kind);
    if len == 0 || !len.is_multiple_of(STEP) || len > cap {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_freed_range_bypasses_growth_during_cooldown_and_retry() {
        let start = Instant::now();
        let mut pool = Pool {
            heaps: vec![Some(Heap { heap: 17u8, size: HEAP, free: Free::first_taken(HEAP, HEAP) })],
            creation: HeapCreation::Ready(0),
        };
        let growth = |pool: &mut Pool<u8>, now| match pool.request(STEP, || now) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            _ => panic!("expected to begin a heap creation"),
        };
        let initial_oom = growth(&mut pool, start);
        let old_oom = growth(&mut pool, start);
        let old_success = growth(&mut pool, start);
        assert_eq!(pool.creation.failed(initial_oom, OOM, || start), Some(CreationNotice::OutOfMemory));

        let first_due = start + HEAP_RETRY_DELAY;
        let failed_retry = growth(&mut pool, first_due);
        assert_eq!(pool.creation.failed(failed_retry, OOM, || first_due), None);
        assert_eq!(pool.creation.failed(old_oom, OOM, unexpected_clock), None);

        let reuse = |pool: &mut Pool<u8>| {
            pool.heaps[0].as_mut().unwrap().free.give_back(STEP, STEP);
            assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(17, 0, STEP)));
        };
        reuse(&mut pool);
        let next_due = first_due + HEAP_RETRY_DELAY;
        assert_eq!(pool.request(STEP, || next_due - Duration::from_millis(1)), None);
        let active = growth(&mut pool, next_due);
        assert!(!pool.creation.succeeded(old_success));
        reuse(&mut pool);
        assert_eq!(pool.request(STEP, unexpected_clock), None);
        assert!(pool.creation.succeeded(active));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Grow(active)));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }

    #[test]
    fn card_compact_defaults_unchanged_and_opt_in_shrinks_heaps_and_keeps_three_spares() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no"), Some("bogus")] {
            assert!(!parse_compact(off.map(OsStr::new)), "{off:?}");
        }
        for on in ["1", "on", "ON", "true", "yes", " 1 "] {
            assert!(parse_compact(Some(OsStr::new(on))), "{on:?}");
        }
        assert_eq!(heap_size_for(false, false, Kind::Card), 128 << 20);
        assert_eq!(spare_heaps_for(false), 1);
        assert!(!should_release_empty(0, spare_heaps_for(false)));
        assert!(should_release_empty(1, spare_heaps_for(false)));

        assert_eq!(heap_size_for(true, false, Kind::Card), 32 << 20);
        assert_eq!(spare_heaps_for(true), 3);
        assert!(!should_release_empty(0, spare_heaps_for(true)));
        assert!(!should_release_empty(2, spare_heaps_for(true)));
        assert!(should_release_empty(3, spare_heaps_for(true)));
    }

    #[test]
    fn small_card_heaps_never_underflow_and_drop_only_pc_spares_over_target() {
        assert_eq!(heap_size_for(false, true, Kind::Card), HEAP_CARD_SMALL_CARD);
        assert_eq!(heap_size_for(false, true, Kind::Upload), HEAP_PC_SMALL_CARD);
        assert_eq!(heap_size_for(false, true, Kind::ReadBack), HEAP_PC_SMALL_CARD);
        assert_eq!(heap_size_for(false, true, Kind::Shared), HEAP_PC_SMALL_CARD);

        // `piece_cap_for` stays <= `heap_size_for` so `Free::first_taken(size, len)` cannot underflow.
        assert_eq!(piece_cap_for(false, true, Kind::Card), HEAP_CARD_SMALL_CARD);
        assert_eq!(piece_len_for(HEAP_CARD_SMALL_CARD, false, true, Kind::Card), Some(HEAP_CARD_SMALL_CARD));
        assert_eq!(piece_len_for(HEAP_CARD_SMALL_CARD + STEP, false, true, Kind::Card), None);
        assert_eq!(piece_len_for(1 << 20, false, true, Kind::Card), Some(1 << 20)); // rt::POOL_CHUNK
        assert_eq!(piece_len_for(64 << 10, false, true, Kind::Card), Some(64 << 10)); // rt::BLOCK_CHUNK
        let full = Free::first_taken(HEAP_CARD_SMALL_CARD, HEAP_CARD_SMALL_CARD);
        assert!(!full.empty(HEAP_CARD_SMALL_CARD));

        assert_eq!(piece_cap_for(false, true, Kind::Shared), HEAP_PC_SMALL_CARD);
        assert_eq!(piece_len_for(HEAP_PC_SMALL_CARD + STEP, false, true, Kind::Shared), None);

        // Spare drops to 0 ONLY on non-Alchemist small_card && over_target && (ReadBack | Shared).
        assert_eq!(spare_for_put_back(1, true, false, true, Kind::ReadBack), 0);
        assert_eq!(spare_for_put_back(1, true, false, true, Kind::Shared), 0);
        assert_eq!(spare_for_put_back(1, true, false, true, Kind::Card), 1);
        assert_eq!(spare_for_put_back(1, true, false, true, Kind::Upload), 1);
        assert_eq!(spare_for_put_back(1, true, false, false, Kind::ReadBack), 1);
        assert_eq!(spare_for_put_back(1, true, false, false, Kind::Shared), 1);
        assert_eq!(spare_for_put_back(1, false, false, true, Kind::ReadBack), 1);
        assert_eq!(spare_for_put_back(1, false, false, true, Kind::Shared), 1);
        // Alchemist 8 GB retains shared spare heaps (8 normally, 4 over target) for geometry tiles;
        // A770 16 GB (small_card=false) and other kinds remain unchanged.
        assert_eq!(spare_for_put_back(1, true, true, false, Kind::Shared), 8);
        assert_eq!(spare_for_put_back(1, true, true, true, Kind::Shared), 4);
        assert_eq!(spare_for_put_back(1, true, true, true, Kind::ReadBack), 0);
        assert_eq!(spare_for_put_back(1, false, true, false, Kind::Shared), 1);
        assert_eq!(spare_for_put_back(1, false, true, true, Kind::Shared), 1);
    }

    #[test]
    fn card_tiles_fixed_routes_rt_tiles_uses_4mib_card_heaps_and_proper_spares() {
        use crate::hostmem::{Place, Pool as MemPool};

        assert_eq!(Kind::from_index(4), Some(Kind::CardTilesFixed));
        assert_eq!(Kind::from_index(5), None);
        assert_eq!(Kind::CardTilesFixed.place(), Place::Card);
        assert_eq!(Kind::from_index(Kind::CardTilesFixed as usize).unwrap().place(), Place::Card);

        // Fixed 4 MiB heap & piece cap on both large cards (B580 12 GB), compact, and small cards.
        for compact in [false, true] {
            for small in [false, true] {
                assert_eq!(heap_size_for(compact, small, Kind::CardTilesFixed), FIXED_TILE_HEAP);
                assert_eq!(piece_cap_for(compact, small, Kind::CardTilesFixed), FIXED_TILE_HEAP);
            }
        }

        // Only RayTracing card tiles <= 4 MiB route to CardTilesFixed, and in compact mode geometry.
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::RayTracing, 64 << 10, false), Kind::CardTilesFixed);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::RayTracing, 1 << 20, false), Kind::CardTilesFixed);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::RayTracing, FIXED_TILE_HEAP, false), Kind::CardTilesFixed);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::RayTracing, FIXED_TILE_HEAP + STEP, false), Kind::Card);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::Geometry, 1 << 20, false), Kind::Card);
        assert_eq!(tiles_kind_for(Kind::Upload, MemPool::RayTracing, 1 << 20, false), Kind::Upload);

        // Spare cap: 0 on small_card, 1 on large cards (B580), regardless of compact base_spare.
        assert_eq!(spare_for_put_back(1, true, false, false, Kind::CardTilesFixed), 0);
        assert_eq!(spare_for_put_back(3, true, true, true, Kind::CardTilesFixed), 0);
        assert_eq!(spare_for_put_back(1, false, false, false, Kind::CardTilesFixed), 1);
        assert_eq!(spare_for_put_back(3, false, true, true, Kind::CardTilesFixed), 1);
    }

    #[test]
    fn compact_mode_keeps_geometry_out_of_the_general_heaps() {
        use crate::hostmem::Pool as MemPool;
        // A chunk of `crate::pieces` (4 MiB) fills a small heap: nothing of it stays free.
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::Geometry, FIXED_TILE_HEAP, true), Kind::CardTilesFixed);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::Geometry, FIXED_TILE_HEAP, false), Kind::Card);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::Geometry, FIXED_TILE_HEAP + STEP, true), Kind::Card);
        // Not the card's memory (Alchemist's shared geometry tiles), and not another pool's.
        assert_eq!(tiles_kind_for(Kind::Shared, MemPool::Geometry, FIXED_TILE_HEAP, true), Kind::Shared);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::Bind, 1 << 20, true), Kind::Card);
        assert_eq!(tiles_kind_for(Kind::Card, MemPool::RayTracing, 1 << 20, true), Kind::CardTilesFixed);
    }

    #[test]
    fn spare_card_heaps_go_back_only_in_compact_mode_past_the_target() {
        assert_eq!(compact_card_spare(COMPACT_SPARE, true, true), 1);
        assert_eq!(compact_card_spare(COMPACT_SPARE, true, false), COMPACT_SPARE);
        assert_eq!(compact_card_spare(DEFAULT_SPARE, false, true), DEFAULT_SPARE);
        assert_eq!(compact_card_spare(DEFAULT_SPARE, false, false), DEFAULT_SPARE);

        let heap = |id: u8, taken: bool| {
            let mut free = Free::first_taken(COMPACT_HEAP, STEP);
            if !taken {
                free.give_back(0, STEP);
            }
            Some(Heap { heap: id, size: COMPACT_HEAP, free })
        };
        let mut pool: Pool<u8> = Pool {
            heaps: vec![heap(0, false), heap(1, true), None, heap(3, false), heap(4, false)],
            creation: HeapCreation::Ready(0),
        };
        let gone: Vec<u8> = take_empty_past(&mut pool, 1).into_iter().map(|h| h.heap).collect();
        assert_eq!(gone, [3, 4]);
        // The spare, the heap in use and every number stay where pieces name them.
        let left: Vec<Option<u8>> = pool.heaps.iter().map(|h| h.as_ref().map(|h| h.heap)).collect();
        assert_eq!(left, [Some(0), Some(1), None, None, None]);
        assert!(take_empty_past(&mut pool, 1).is_empty());
    }

    #[test]
    fn fast_path_may_begin_does_not_strand_cooling_retrying_transition() {
        let start = Instant::now();
        let mut pool: Pool<u8> = Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) };
        let attempt = match pool.request(STEP, || start) {
            Some(HeapRequest::Grow(a)) => a,
            _ => panic!("expected grow"),
        };
        assert_eq!(pool.creation.failed(attempt, OOM, || start), Some(CreationNotice::OutOfMemory));
        assert!(!pool.creation.may_begin(|| start + HEAP_RETRY_DELAY - Duration::from_millis(1)));

        // Fast-path check after cooldown must return true WITHOUT mutating Cooling -> Retrying.
        let due = start + HEAP_RETRY_DELAY;
        assert!(pool.take_existing(STEP).is_none());
        assert!(pool.creation.may_begin(|| due));
        // Slow-path request after acquiring GROWTH[kind] transitions Cooling -> Retrying once.
        let retry = match pool.request(STEP, || due) {
            Some(HeapRequest::Grow(a)) => a,
            other => panic!("expected retry grow after may_begin, got {other:?}"),
        };
        // Installing a heap allows a second thread re-checking under GROWTH[kind] to hit Existing.
        pool.heaps.push(Some(Heap { heap: 42u8, size: FIXED_TILE_HEAP, free: Free::first_taken(FIXED_TILE_HEAP, STEP) }));
        assert!(pool.creation.succeeded(retry));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(42, 0, STEP)));
    }
}
