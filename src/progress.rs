//! Lightweight, opt-in 0–100% monotonic progress reporter for CLI callers (`--progress`).
//!
//! When disabled (default), every hook compiles down to a single relaxed atomic load with zero
//! allocations and zero stderr output.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

static PROGRESS_ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LAST_PCT: Cell<u8> = const { Cell::new(0) };
    static STAGE2_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Enable machine-readable `@@PROGRESS <0..100> <stage>` lines on stderr.
pub fn enable() {
    PROGRESS_ENABLED.store(true, Ordering::Relaxed);
}

#[inline]
pub fn is_enabled() -> bool {
    PROGRESS_ENABLED.load(Ordering::Relaxed)
}

/// Reset per-file monotonic progress tracking on the current worker thread.
pub fn reset() {
    LAST_PCT.with(|c| c.set(0));
    STAGE2_ACTIVE.with(|c| c.set(false));
}

/// Mark whether the current thread is executing Stage-2 deserialization.
#[inline]
pub fn set_stage2_active(active: bool) {
    STAGE2_ACTIVE.with(|c| c.set(active));
}

#[inline]
pub fn is_stage2_active() -> bool {
    is_enabled() && STAGE2_ACTIVE.with(|c| c.get())
}

/// Emit a monotonic progress milestone (`0..=100`) to stderr when `--progress` is active.
pub fn emit(pct: u8, stage: &str) {
    if !is_enabled() {
        return;
    }
    let clamped = pct.min(100);
    let should_emit = LAST_PCT.with(|c| {
        let prev = c.get();
        if clamped > prev || (clamped == 0 && prev == 0) {
            c.set(clamped);
            true
        } else {
            false
        }
    });
    if should_emit {
        eprintln!("@@PROGRESS {} {}", clamped, stage);
    }
}

/// Emit a stage label update while clamping percentage monotonically (`>= prev`).
/// Used for coarse multi-step phases (probing, brute-force descriptor recovery) so live
/// UIs reflect per-item progress even when multiple items share the same integer percentage.
pub fn emit_stage(pct: u8, stage: &str) {
    if !is_enabled() {
        return;
    }
    let clamped = pct.min(100);
    let eff = LAST_PCT.with(|c| {
        let prev = c.get();
        if clamped > prev {
            c.set(clamped);
            clamped
        } else {
            prev
        }
    });
    eprintln!("@@PROGRESS {} {}", eff, stage);
}

/// Emit an asymptotic saturating progress update over `[base, base + span]` for step-bounded phases.
pub fn emit_step_curve(base: u8, span: u8, steps: u64, half_life: u64, stage: &str) {
    if !is_enabled() {
        return;
    }
    let denom = steps.saturating_add(half_life.max(1));
    let delta = ((steps.saturating_mul(span as u64)) / denom).min(span as u64) as u8;
    emit(base.saturating_add(delta), stage);
}
