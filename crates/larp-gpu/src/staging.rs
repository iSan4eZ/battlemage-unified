//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
const ARENA_SMALL_CARD: u64 = 8 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
const ARENA_PIECE_MOST_SMALL_CARD: u64 = 2 << 20;
/// Idle retention window for spare upload arenas (60 s default; 2 s on small card over target).
const IDLE_MS: u64 = 60_000;
const IDLE_MS_SMALL_OVER: u64 = 2_000;
/// Idle time after which the current arena goes back too, under memory pressure.
const CURRENT_IDLE_MS: u64 = 10_000;
/// Maximum idle spare arenas retained (excluding the `current` arena).
const MAX_IDLE_ARENAS: usize = 4;
const MAX_IDLE_ARENAS_SMALL_OVER: usize = 2;

fn arena_sizes(small_card: bool) -> (u64, u64) {
    if small_card {
        (ARENA_SMALL_CARD, ARENA_PIECE_MOST_SMALL_CARD)
    } else {
        (ARENA, ARENA_PIECE_MOST)
    }
}

fn idle_ms(small_card: bool, over_target: bool) -> u64 {
    if small_card && over_target { IDLE_MS_SMALL_OVER } else { IDLE_MS }
}

fn max_idle_arenas(small_card: bool, over_target: bool) -> usize {
    if small_card && over_target { MAX_IDLE_ARENAS_SMALL_OVER } else { MAX_IDLE_ARENAS }
}

/// The current arena, once it was idle for [`CURRENT_IDLE_MS`] with memory low
/// throughout; no arena is current then.
fn take_idle_current<T>(
    slots: &mut [Option<T>],
    current: &mut Option<usize>,
    finished: u64,
    now: u64,
    low_mem: bool,
    mut usage_mut: impl FnMut(&mut T) -> &mut Usage,
) -> Option<T> {
    let slot = slots.get_mut((*current)?)?;
    let usage = usage_mut(slot.as_mut()?);
    if !low_mem {
        usage.idle_since = None;
        return None;
    }
    if !usage.expired_after(finished, now, CURRENT_IDLE_MS) {
        return None;
    }
    *current = None;
    slot.take()
}

fn trim_slots<T>(
    slots: &mut Vec<Option<T>>,
    current: Option<usize>,
    finished: u64,
    now: u64,
    limit_ms: u64,
    max_idle: usize,
    mut usage_mut: impl FnMut(&mut T) -> &mut Usage,
) -> Vec<T> {
    let mut released = Vec::new();
    let mut reusable_spares: Vec<(u64, usize)> = Vec::new();
    for (i, slot) in slots.iter_mut().enumerate() {
        if Some(i) == current {
            continue;
        }
        let Some(item) = slot.as_mut() else {
            continue;
        };
        let usage = usage_mut(item);
        if usage.expired_after(finished, now, limit_ms) {
            released.push(slot.take().unwrap());
        } else if usage.reusable(finished) {
            let since = *usage.idle_since.get_or_insert(now);
            reusable_spares.push((since, i));
        }
    }
    if reusable_spares.len() > max_idle {
        // Drop oldest-idle spares first; break ties by highest index so trailing `None`s pop.
        reusable_spares.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        let excess = reusable_spares.len() - max_idle;
        for &(_, i) in &reusable_spares[..excess] {
            if let Some(item) = slots[i].take() {
                released.push(item);
            }
        }
    }
    while slots.last().is_some_and(Option::is_none) {
        slots.pop();
    }
    if slots.is_empty() {
        slots.shrink_to_fit();
    }
    released
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    /// Total capacity of `buffer` in bytes.
    len: u64,
    usage: Usage,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired_after(&mut self, finished: u64, now: u64, limit_ms: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= limit_ms
    }

    #[cfg(test)]
    fn expired(&mut self, finished: u64, now: u64) -> bool {
        self.expired_after(finished, now, IDLE_MS)
    }
}

/// A user's arenas.
pub(crate) struct Staging {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        let (_, piece_most) = arena_sizes(crate::cardmem::small_card());
        if len > piece_most {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            let finished = crate::host::finished();
            let free = self
                .arenas
                .iter()
                .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished) && piece <= a.len));
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].as_mut().unwrap().used = 0;
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        let (_, piece_most) = arena_sizes(crate::cardmem::small_card());
        if len > piece_most {
            return Err(made);
        }
        let arena = Some(Arena { buffer: made.buffer, data: made.data, used: 0, len: made.len, usage: Usage::default() });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current
            .is_some_and(|i| self.arenas[i].as_ref().is_some_and(|a| a.used + piece <= a.len))
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.used;
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let usage = &mut self.arenas[i].as_mut().unwrap().usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
        }
    }

    /// Takes spare arenas no upload has used for a while, and the current
    /// arena after [`CURRENT_IDLE_MS`] under memory pressure (larp-on-arc
    /// 71ae5134). The caller drops the returned buffers outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let small = crate::cardmem::small_card();
        let over_target = crate::cardmem::over_target();
        let over = small && over_target;
        let limit_ms = idle_ms(small, over);
        let max_idle = max_idle_arenas(small, over);
        let low_mem = over_target || crate::host::ram_idle_ms(crate::host::available_physical_ram()) <= 5_000;
        let idle_current = take_idle_current(&mut self.arenas, &mut self.current, finished, now, low_mem, |a| &mut a.usage);
        idle_current
            .into_iter()
            .chain(trim_slots(&mut self.arenas, self.current, finished, now, limit_ms, max_idle, |a| &mut a.usage))
            .map(|a| a.buffer)
            .collect()
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

/// Allocates CPU-written, GPU-read staging memory.
///
/// Under Wine/Proton (`on_wine == true`) while local card memory stays within
/// the placeable budget (`within_budget() == true`, i.e. `cardmem::may_place`,
/// `<= 80%` of the active local VRAM budget), prefers a card-mapped buffer
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR, matching `host::scratch_buffer` and
/// `descriptor::host`) and falls back to a standard `UPLOAD` buffer when
/// unavailable or out of VRAM. In vkd3d-proton (`libs/vkd3d/memory.c`), once
/// any buffer is allocated on `GPU_UPLOAD_HEAP`, automatic `UPLOAD -> ReBAR`
/// promotion is disabled (`has_used_gpu_upload_heap = 1`) and subsequent
/// `UPLOAD` allocations lose `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`; requesting
/// `card_mapped_buffer` directly keeps write-only staging arenas in ReBAR VRAM
/// instead of stranding upload reads across PCIe, while the `cardmem::may_place`
/// guard keeps VRAM-constrained (e.g. 8 GiB) adapters on host `UPLOAD` memory
/// once local usage nears budget.
///
/// On native Windows (`on_wine == false`), keeps the existing `UPLOAD` path
/// unchanged until native Windows ReBAR / 8 GiB VRAM behavior is separately
/// verified.
fn allocate_staging<T>(
    on_wine: bool,
    within_budget: impl FnOnce() -> bool,
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if on_wine && within_budget() {
        try_card().or_else(try_upload)
    } else {
        try_upload()
    }
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). Falls back to a buffer of the piece's own size if a full
    /// arena cannot be made. `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let dedicated = Want { own: true, ..self };
        let own = self.own;
        self.allocate().or_else(|| (!own).then(|| dedicated.allocate()).flatten())
    }

    fn allocate(self) -> Option<Made> {
        let host = host()?;
        let (arena_len, _) = arena_sizes(crate::cardmem::small_card());
        let bytes = if self.own { self.len } else { arena_len };
        let (buffer, data) = allocate_staging(
            crate::host::on_wine(),
            || crate::cardmem::may_place(bytes),
            || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
            || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
        )?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0));
        assert!(!usage.expired(12, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 2 * IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, idle_since));
        assert!(!usage.expired(14, idle_since + IDLE_MS - 1));
        assert!(usage.expired(14, idle_since + IDLE_MS));
    }

    #[test]
    fn the_current_arena_goes_back_only_when_idle_under_memory_pressure() {
        let slot = |waiting| vec![Some(Usage { waiting, sent_in: 1, idle_since: None })];
        let (mut slots, mut current) = (slot(0), Some(0));
        assert!(take_idle_current(&mut slots, &mut current, 1, 0, true, |u| u).is_none());
        assert!(take_idle_current(&mut slots, &mut current, 1, CURRENT_IDLE_MS - 1, true, |u| u).is_none());
        // Pressure that ends starts the wait over.
        assert!(take_idle_current(&mut slots, &mut current, 1, CURRENT_IDLE_MS, false, |u| u).is_none());
        assert!(take_idle_current(&mut slots, &mut current, 1, CURRENT_IDLE_MS, true, |u| u).is_none());
        assert_eq!(current, Some(0));
        assert!(take_idle_current(&mut slots, &mut current, 1, 2 * CURRENT_IDLE_MS, true, |u| u).is_some());
        assert_eq!(current, None);
        // A piece not yet taken, or a submission still running, keeps it.
        let (mut slots, mut current) = (slot(1), Some(0));
        for now in [0, 10 * CURRENT_IDLE_MS] {
            assert!(take_idle_current(&mut slots, &mut current, 1, now, true, |u| u).is_none());
        }
        let (mut slots, mut current) = (slot(0), Some(0));
        for now in [0, 10 * CURRENT_IDLE_MS] {
            assert!(take_idle_current(&mut slots, &mut current, 0, now, true, |u| u).is_none());
        }
    }

    #[test]
    fn spare_arena_idle_window_is_sixty_seconds() {
        assert_eq!(IDLE_MS, 60_000);
        let mut usage = Usage { waiting: 0, sent_in: 1, idle_since: None };
        assert!(!usage.expired(1, 100));
        assert!(!usage.expired(1, 100 + 59_999));
        assert!(usage.expired(1, 100 + 60_000));
    }

    #[test]
    fn small_card_staging_scales_arenas_and_tightens_idle_when_over_target() {
        assert_eq!(arena_sizes(false), (ARENA, ARENA_PIECE_MOST));
        assert_eq!(arena_sizes(true), (ARENA_SMALL_CARD, ARENA_PIECE_MOST_SMALL_CARD));
        assert_eq!(idle_ms(false, true), IDLE_MS);
        assert_eq!(idle_ms(true, false), IDLE_MS);
        assert_eq!(idle_ms(true, true), IDLE_MS_SMALL_OVER);
        let mut usage = Usage { waiting: 0, sent_in: 1, idle_since: None };
        assert!(!usage.expired_after(1, 100, IDLE_MS_SMALL_OVER));
        assert!(!usage.expired_after(1, 100 + 1_999, IDLE_MS_SMALL_OVER));
        assert!(usage.expired_after(1, 100 + 2_000, IDLE_MS_SMALL_OVER));
    }

    #[test]
    fn trim_caps_idle_arenas_pops_trailing_nones_and_shrinks_when_empty() {
        assert_eq!(max_idle_arenas(false, false), 4);
        assert_eq!(max_idle_arenas(false, true), 4);
        assert_eq!(max_idle_arenas(true, false), 4);
        assert_eq!(max_idle_arenas(true, true), 2);
        // Existing 60 s / 2 s idle thresholds remain untouched.
        assert_eq!(IDLE_MS, 60_000);
        assert_eq!(IDLE_MS_SMALL_OVER, 2_000);

        struct Dummy {
            id: usize,
            usage: Usage,
        }
        let mk = |id, idle_since| Some(Dummy { id, usage: Usage { waiting: 0, sent_in: 1, idle_since } });

        // 1 current + 6 reusable spares on B580 (cap = 4): trims 2 highest-index spares and pops trailing Nones.
        let mut slots = vec![mk(0, None), mk(1, Some(10)), mk(2, Some(20)), mk(3, Some(20)), mk(4, Some(20)), mk(5, Some(20)), mk(6, Some(20))];
        let released: Vec<usize> = trim_slots(&mut slots, Some(0), 1, 20, IDLE_MS, max_idle_arenas(false, false), |d| &mut d.usage)
            .into_iter()
            .map(|d| d.id)
            .collect();
        // Oldest idle (id 1 at t=10) + highest index tie (id 6 at t=20) released; trailing None popped.
        assert_eq!(released, vec![1, 6]);
        assert_eq!(slots.len(), 6);
        assert!(slots[1].is_none(), "middle None preserves live indices");
        assert!(slots[5].is_some());

        // Small card over target (cap = 2): trims 2 more spares (ids 5 and 4) and pops trailing Nones.
        let released: Vec<usize> = trim_slots(&mut slots, Some(0), 1, 20, IDLE_MS_SMALL_OVER, max_idle_arenas(true, true), |d| &mut d.usage)
            .into_iter()
            .map(|d| d.id)
            .collect();
        assert_eq!(released, vec![5, 4]);
        assert_eq!(slots.len(), 4);
        assert!(slots[0].is_some() && slots[1].is_none() && slots[2].is_some() && slots[3].is_some());

        // Busy spare (waiting > 0) is never trimmed even over cap.
        let mut busy_slots = vec![
            mk(0, None),
            Some(Dummy { id: 1, usage: Usage { waiting: 1, sent_in: 1, idle_since: None } }),
            mk(2, Some(10)),
            mk(3, Some(10)),
            mk(4, Some(10)),
        ];
        let released: Vec<usize> = trim_slots(&mut busy_slots, Some(0), 1, 10, IDLE_MS, 2, |d| &mut d.usage)
            .into_iter()
            .map(|d| d.id)
            .collect();
        assert_eq!(released, vec![4]);
        assert!(busy_slots[1].is_some());
        assert_eq!(busy_slots.len(), 4);

        // When all slots expire (no current), trailing Nones pop and capacity shrinks to 0.
        let mut all_idle = vec![mk(0, Some(0)), mk(1, Some(0))];
        let released = trim_slots(&mut all_idle, None, 1, IDLE_MS, IDLE_MS, 4, |d| &mut d.usage);
        assert_eq!(released.len(), 2);
        assert!(all_idle.is_empty());
        assert_eq!(all_idle.capacity(), 0);
    }

    #[test]
    fn allocate_staging_gates_card_mapped_on_wine_budget_and_falls_back_to_upload() {
        let mut fallback_called = false;
        let got = allocate_staging(
            true,
            || true,
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some("card_mapped"));
        assert!(!fallback_called, "fallback must not run when card-mapped allocation succeeds");

        let got = allocate_staging(true, || true, || None, || Some("upload"));
        assert_eq!(got, Some("upload"));

        let got: Option<&str> = allocate_staging(true, || true, || None, || None);
        assert_eq!(got, None);

        // Over local VRAM budget under Wine: must skip card-mapped and stay on host UPLOAD.
        let mut card_called = false;
        let got = allocate_staging(
            true,
            || false,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!card_called, "over-budget Wine path must not try card-mapped allocation");

        // Native Windows: must neither query the Wine budget gate nor try card-mapped.
        let mut budget_called = false;
        let mut card_called = false;
        let got = allocate_staging(
            false,
            || {
                budget_called = true;
                true
            },
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!budget_called, "native Windows path must not query the Wine budget gate");
        assert!(!card_called, "native Windows path must not try card-mapped allocation");
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {} }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }
}
