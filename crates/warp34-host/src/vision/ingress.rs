//! Aggregate host patch-byte pool for vision ingress.
//!
//! The per-request ceiling is the serving context limit (vision tokens you can actually
//! use); this pool is the host-RAM safety net across *all* in-flight requests. Patches are
//! a transient working set: materialized at ingress, released image-by-image as the GPU
//! worker encodes them (`ScheduledVision` clears `patches_f32` + the reservation after
//! encode). A request reserves its **whole** expected patch cost up front (all-or-nothing
//! under one lock), so partial holders can never deadlock the pool; already-ingressed
//! requests keep encoding and releasing while new ones wait.
//!
//! Capacity derivation: `MemTotal / 4`, clamped to `[4 GiB, 32 GiB]` (8 GiB fallback when
//! `/proc/meminfo` is unavailable). On a 124 GiB host that is 31 GiB — headroom remains for
//! resident weights (the native BF16 path pins ~60 GiB), the DP prefix pool (≤16 GiB),
//! preprocess temporaries (~250 MiB × active decodes, serialized by `DECODE_LOCK`), and the
//! OS/page cache. This is a derived aggregate bound, not an operator knob.

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Default wait for a whole-request reservation before rejecting with a retryable error.
pub const RESERVE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug)]
struct PoolState {
    free: usize,
}

#[derive(Debug)]
pub struct VisionPatchPool {
    capacity: usize,
    state: Mutex<PoolState>,
    released: Condvar,
}

/// RAII reservation share. Clones (DP fan-out) share one release: bytes return to the pool
/// when the *last* holder drops, so sibling ranks still holding patches are accounted for.
#[derive(Clone, Debug)]
pub struct PoolGuard(Arc<GuardInner>);

impl PoolGuard {
    /// Bytes this share accounts for (diagnostics/tests).
    pub fn bytes(&self) -> usize {
        self.0.bytes
    }
}

#[derive(Debug)]
struct GuardInner {
    pool: &'static VisionPatchPool,
    bytes: usize,
}

impl Drop for GuardInner {
    fn drop(&mut self) {
        self.pool.release(self.bytes);
    }
}

impl VisionPatchPool {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(PoolState { free: capacity }),
            released: Condvar::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn free(&self) -> usize {
        self.state.lock().unwrap().free
    }

    /// Reserve every image's expected patch cost at once. All-or-nothing: either the whole
    /// request is admitted against the pool or it waits (up to `timeout`) and errors.
    pub fn reserve_many(
        &'static self,
        per_image: &[usize],
        timeout: Duration,
    ) -> Result<Vec<PoolGuard>, String> {
        let total: usize = per_image
            .iter()
            .try_fold(0usize, |acc, &n| acc.checked_add(n))
            .ok_or_else(|| "vision patch cost overflow".to_string())?;
        if total > self.capacity {
            return Err(format!(
                "vision payload too large: {} MiB of image patch data exceeds the {} MiB host pool; reduce image count, resolution, or history length",
                total / (1024 * 1024),
                self.capacity / (1024 * 1024)
            ));
        }
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap();
        while state.free < total {
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "vision ingress busy: {} MiB of image patch data requested, {} MiB free of the {} MiB host pool; retry shortly",
                    total / (1024 * 1024),
                    state.free / (1024 * 1024),
                    self.capacity / (1024 * 1024)
                ));
            }
            let (guard, _) = self
                .released
                .wait_timeout(state, deadline.saturating_duration_since(now))
                .unwrap();
            state = guard;
        }
        state.free -= total;
        Ok(per_image
            .iter()
            .map(|&bytes| PoolGuard(Arc::new(GuardInner { pool: self, bytes })))
            .collect())
    }

    fn release(&self, bytes: usize) {
        let mut state = self.state.lock().unwrap();
        state.free = (state.free + bytes).min(self.capacity);
        self.released.notify_all();
    }
}

/// Process-wide pool, lazily sized from host RAM.
pub fn patch_pool() -> &'static VisionPatchPool {
    static POOL: OnceLock<VisionPatchPool> = OnceLock::new();
    POOL.get_or_init(|| VisionPatchPool::new(capacity_from_host_ram()))
}

fn capacity_from_host_ram() -> usize {
    const GIB: usize = 1024 * 1024 * 1024;
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<usize>().ok())
                .map(|kb| kb * 1024)
        })
        .unwrap_or(32 * GIB);
    (total / 4).clamp(4 * GIB, 32 * GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaked_pool(capacity: usize) -> &'static VisionPatchPool {
        Box::leak(Box::new(VisionPatchPool::new(capacity)))
    }

    #[test]
    fn reservation_releases_on_last_clone_drop() {
        let pool = leaked_pool(1000);
        let guards = pool
            .reserve_many(&[400, 300], Duration::from_secs(1))
            .unwrap();
        assert_eq!(pool.free(), 300);
        assert_eq!(guards[0].bytes(), 400);
        let clone = guards[0].clone();
        drop(guards);
        // The 300-byte guard is fully dropped; the surviving clone still accounts for 400.
        assert_eq!(pool.free(), 600);
        drop(clone);
        assert_eq!(pool.free(), 1000);
    }

    #[test]
    fn reservation_is_all_or_nothing() {
        let pool = leaked_pool(1000);
        let _held = pool.reserve_many(&[600], Duration::from_secs(1)).unwrap();
        // 500 fits alongside 600? No: 600 + 500 > 1000 → must not partially reserve.
        let err = pool
            .reserve_many(&[300, 200], Duration::from_millis(50))
            .unwrap_err();
        assert!(err.contains("busy"), "{err}");
        assert_eq!(pool.free(), 400);
    }

    #[test]
    fn over_capacity_rejects_immediately() {
        let pool = leaked_pool(1000);
        let err = pool
            .reserve_many(&[1001], Duration::from_secs(1))
            .unwrap_err();
        assert!(err.contains("too large"), "{err}");
        assert_eq!(pool.free(), 1000);
    }

    #[test]
    fn waiting_reservation_wakes_on_release() {
        let pool = leaked_pool(1000);
        let held = pool.reserve_many(&[800], Duration::from_secs(1)).unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop(held);
        });
        let guards = pool.reserve_many(&[900], Duration::from_secs(5)).unwrap();
        assert_eq!(guards.len(), 1);
        releaser.join().unwrap();
        assert_eq!(pool.free(), 100);
    }
}
