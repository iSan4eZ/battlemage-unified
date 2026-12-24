//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
const HEAP_SMALL_CARD: u64 = 512 << 10;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
const LARGEST_SMALL_CARD: u64 = 256 << 10;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;
const SLACK_SMALL_CARD: u64 = 4 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlabConfig {
    heap: u64,
    largest: u64,
    slack: u64,
}

impl SlabConfig {
    const DEFAULT: SlabConfig = SlabConfig { heap: HEAP, largest: LARGEST, slack: SLACK };
    const SMALL_CARD: SlabConfig = SlabConfig {
        heap: HEAP_SMALL_CARD,
        largest: LARGEST_SMALL_CARD,
        slack: SLACK_SMALL_CARD,
    };

    fn current() -> SlabConfig {
        if crate::cardmem::small_card() {
            SlabConfig::SMALL_CARD
        } else {
            SlabConfig::DEFAULT
        }
    }
}

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
    heap: u64,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.heap, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit_in(next: u64, size: u64, heap: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= heap).then_some((at, end))
}

#[cfg(test)]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_in(next, size, HEAP)
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow_cfg(live: u64, kept: u64, size: u64, over_target: bool, cfg: SlabConfig) -> bool {
    let want = live.saturating_add(size);
    let cap = if over_target {
        let extra = if cfg.heap <= (1 << 20) { want / 5 } else { want / 2 };
        want.saturating_add(extra).saturating_add(cfg.heap)
    } else {
        want.saturating_mul(2).saturating_add(cfg.slack)
    };
    kept.saturating_add(cfg.heap) <= cap
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
}

/// What a placement gave: the heap, offset, and lifetime guard (`None`: commit
/// on its own), plus any replaced heap to drop after unlocking `SLABS` so an
/// `ID3D12Heap` release never blocks other placements (`larpcity/larp` #6276).
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
}

impl<H: Clone> Slabs<H> {
    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes, made by `make` if the last does not hold it; no placement
    /// for a copy to commit on its own.
    fn place_cfg(
        &mut self,
        size: u64,
        over_target: bool,
        cfg: SlabConfig,
        make: impl FnOnce(u64) -> Option<H>,
    ) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None };
        if size == 0 || size > cfg.largest {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.book.heap)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            return out;
        }
        // The last heap is let go here: the copies in it hold it. Its book
        // goes now (an atomic); the heap is dropped by the caller after unlock.
        out.gone = self.now.take().map(|n| n.heap);
        if !may_grow_cfg(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, over_target, cfg) {
            return out;
        }
        let Some(heap) = make(cfg.heap) else { return out };
        let Some((at, end)) = fit_in(0, bytes, cfg.heap) else { return out };
        counts.kept.fetch_add(cfg.heap, Relaxed);
        let book = Arc::new(Book { counts, heap: cfg.heap });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        out.placed = Some((heap, at, placed));
        out
    }

    #[cfg(test)]
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Placing<H> {
        self.place_cfg(size, false, SlabConfig::DEFAULT, |_| make())
    }
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &COUNTS,
    now: None,
});

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the place to keep with the copy; `None` for a copy to
/// commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    if !on() {
        return None;
    }
    let cfg = SlabConfig::current();
    let over_target = crate::cardmem::small_card() && crate::cardmem::over_target();
    let p = SLABS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .place_cfg(size, over_target, cfg, make);
    // Drop any replaced ID3D12Heap outside SLABS so driver release never stalls placements.
    drop(p.gone);
    p.placed
}

/// `LARP_OWNED_SLAB=0` (or `off`/`false`/`no`): every such copy committed
/// on its own, as before (rdna2-hybrid valve for A/B; read once).
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_OWNED_SLAB").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "owned copies: small ones placed in shared heaps (LARP_OWNED_SLAB)");
        on
    })
}

fn make(heap_bytes: u64) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let _probe = crate::drivermem::probe(crate::drivermem::Call::Heap);
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || "host copies of memory the GPU owns".to_owned());
    tracing::debug!(
        heap_kib = heap_bytes >> 10,
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + heap_bytes) >> 20,
        "host copies: a heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let a = slabs.place(1, || Some(1)).placed.unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).placed.unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).placed.is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)).placed {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }

    #[test]
    fn the_heap_let_go_is_handed_back_for_off_lock_drop() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Clone)]
        struct TrackedHeap {
            id: u32,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedHeap {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Relaxed);
            }
        }

        let c = counts();
        let mut slabs = Slabs::<TrackedHeap> { counts: c, now: None };
        let drops_first = Arc::new(AtomicUsize::new(0));
        let drops_second = Arc::new(AtomicUsize::new(0));

        let first = slabs.place(LARGEST, || {
            Some(TrackedHeap { id: 1, drops: drops_first.clone() })
        });
        assert!(first.gone.is_none());
        let mut alive = vec![first.placed.unwrap().2];
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            let step = slabs.place(LARGEST, || unreachable!());
            assert!(step.gone.is_none());
            alive.push(step.placed.unwrap().2);
        }
        // Only the slab's own `now.heap` clone remains for heap 1; replacing it must
        // hand it back in `gone` rather than dropping it inside `Slabs::place`.
        let drops_before = drops_first.load(Relaxed);
        let second = slabs.place(LARGEST, || {
            Some(TrackedHeap { id: 2, drops: drops_second.clone() })
        });
        assert_eq!(drops_first.load(Relaxed), drops_before, "replaced heap must not drop under lock");
        assert_eq!(second.gone.as_ref().map(|h| h.id), Some(1));
        assert_eq!(second.placed.as_ref().map(|p| (p.0.id, p.1)), Some((2, 0)));

        drop(second.gone);
        assert_eq!(drops_first.load(Relaxed), drops_before + 1, "replaced heap drops after unlock");
        drop(alive);
        drop(second.placed);
    }

    #[test]
    fn small_card_slabs_use_512k_heaps_and_tight_over_target_cap() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None };
        let (_, _, p1) = slabs
            .place_cfg(ALIGN, false, SlabConfig::SMALL_CARD, |bytes| {
                assert_eq!(bytes, HEAP_SMALL_CARD);
                Some(1)
            })
            .placed
            .unwrap();
        assert_eq!(c.kept.load(Relaxed), HEAP_SMALL_CARD);
        assert!(
            slabs
                .place_cfg(LARGEST_SMALL_CARD + ALIGN, false, SlabConfig::SMALL_CARD, |_| Some(2))
                .placed
                .is_none()
        );
        // Over-target cap on SMALL_CARD: 1.2x + 512 KiB (100 MiB -> ~120.5 MiB).
        assert!(may_grow_cfg(100 << 20, 115 << 20, ALIGN, true, SlabConfig::SMALL_CARD));
        assert!(!may_grow_cfg(100 << 20, 125 << 20, ALIGN, true, SlabConfig::SMALL_CARD));
        drop(p1);
        drop(slabs.now.take());
        assert_eq!(c.live.load(Relaxed), 0);
        assert_eq!(c.kept.load(Relaxed), 0);
    }
}
