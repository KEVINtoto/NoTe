//! Checked 64-bit arithmetic for the opt-in wide layout path.
//!
//! Default CuTe coordinates, extents, strides, and offsets stay in [`int`] / [`Int<N>`].
//! This module widens those leaves to [`int64`] **before** multiplication and
//! accumulation so large global layouts can be queried without changing the
//! 32-bit device path.
//!
//! Overflow panics in both debug and release builds, matching [`int`] arithmetic.

use super::{Int, int};

/// Signed 64-bit runtime integer used by the opt-in wide layout path.
#[allow(non_camel_case_types)]
pub type int64 = i64;

/// A signed 64-bit integer whose value is known at compile time.
///
/// `Int64<N>` can represent static strides and offsets outside the [`int`] range.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Int64<const N: i64>;

impl<const N: i64> core::fmt::Display for Int64<N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&N, f)
    }
}

mod sealed {
    use super::{Int64, int64};
    use crate::integer::{Int, int};

    /// Seals [`WideInteger`](super::WideInteger) to 32-bit CuTe integers and 64-bit wide integers.
    #[doc(hidden)]
    pub trait SealedWideInteger {}
    impl SealedWideInteger for int {}
    impl<const N: int> SealedWideInteger for Int<N> {}
    impl SealedWideInteger for int64 {}
    impl<const N: i64> SealedWideInteger for Int64<N> {}
}

/// Integer leaves that can be widened to [`int64`] before checked 64-bit arithmetic.
///
/// Implementors are [`int`], [`Int<N>`], [`int64`], and [`Int64<N>`].
pub const trait WideInteger: sealed::SealedWideInteger + Copy {
    /// Compile-time constant value when `Self` is static.
    const STATIC_VALUE64: Option<int64>;

    /// Returns the integer widened to [`int64`].
    fn value64(self) -> int64;
}

const impl WideInteger for int {
    const STATIC_VALUE64: Option<int64> = None;
    fn value64(self) -> int64 {
        self as int64
    }
}

const impl<const N: int> WideInteger for Int<N> {
    const STATIC_VALUE64: Option<int64> = Some(N as int64);
    fn value64(self) -> int64 {
        N as int64
    }
}

const impl WideInteger for int64 {
    const STATIC_VALUE64: Option<int64> = None;
    fn value64(self) -> int64 {
        self
    }
}

const impl<const N: i64> WideInteger for Int64<N> {
    const STATIC_VALUE64: Option<int64> = Some(N);
    fn value64(self) -> int64 {
        N
    }
}

/// Widens a 32-bit CuTe integer (or an already-wide integer) to [`int64`].
#[inline(always)]
pub const fn widen64<W: [const] WideInteger>(value: W) -> int64 {
    value.value64()
}

/// Checked 64-bit addition. Panics on overflow in debug and release.
#[inline(always)]
pub const fn add64(a: int64, b: int64) -> int64 {
    a.strict_add(b)
}

/// Checked 64-bit subtraction. Panics on overflow in debug and release.
#[inline(always)]
pub const fn sub64(a: int64, b: int64) -> int64 {
    a.strict_sub(b)
}

/// Checked 64-bit multiplication. Panics on overflow in debug and release.
#[inline(always)]
pub const fn mul64(a: int64, b: int64) -> int64 {
    a.strict_mul(b)
}

/// Converts a non-negative [`int64`] to [`usize`], panicking if it does not fit.
#[inline(always)]
pub const fn i64_to_usize(value: int64) -> usize {
    assert!(value >= 0, "wide offset is negative");
    assert!(
        (value as u64) <= usize::MAX as u64,
        "wide offset does not fit in usize"
    );
    value as usize
}

/// Returns `true` when `value` fits in signed [`int`].
#[inline(always)]
pub const fn fits_int(value: int64) -> bool {
    value >= int::MIN as int64 && value <= int::MAX as int64
}
