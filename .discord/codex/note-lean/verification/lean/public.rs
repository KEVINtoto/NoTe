#![no_std]
#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    const_trait_impl
)]
#![allow(incomplete_features)]

//! Concrete dynamic calls for MIR extraction and executable examples of the
//! specification boundaries. Run with `python3 verification/lean/check.py`.

use noodte::integer::{floor_div, floor_rem, int};

/// Instantiate the public quotient with two runtime integers.
pub fn quotient(a: int, b: int) -> int {
    floor_div(a, b)
}

/// Instantiate the public remainder with two runtime integers.
pub fn residue(a: int, b: int) -> int {
    floor_rem(a, b)
}

/// Expose the actual compile-time output for the extended coalescing certificate.
pub fn merged_axis() -> (int, int) {
    use noodte::int_tuple;
    use noodte::integer::{Int, Integer};
    use noodte::layout::Layout;

    const {
        let layout = Layout::new(
            int_tuple![Int::<3>, Int::<2>],
            int_tuple![Int::<1>, Int::<3>],
        );
        let merged = layout.coalesce_extended();
        (merged.shape().value(), merged.stride().value())
    }
}

#[cfg(test)]
mod tests {
    use noodte::int_tuple;
    use noodte::integer::{Int, Integer, floor_divmod, int};
    use noodte::layout::Layout;
    use noodte::swizzle::Swizzle;

    use super::{quotient, residue};

    #[test]
    fn signed_floor() {
        const STATIC: (Int<-3>, Int<-2>) = floor_divmod(Int::<7>, Int::<-3>);
        assert_eq!((STATIC.0.value(), STATIC.1.value()), (-3, -2));
        assert_eq!(floor_divmod(7i32, Int::<-3>), (-3, -2));
        assert_eq!((quotient(7, -3), residue(7, -3)), (-3, -2));
    }

    #[test]
    fn merged_at_min() {
        let l = Layout::new(
            int_tuple![Int::<3>, Int::<2>],
            int_tuple![Int::<1>, Int::<3>],
        );
        assert_eq!(l.linear_bounds(), Some((0, 5)));
        assert_eq!(l.coalesce_extended()(int::MIN), int::MIN);
    }

    #[test]
    #[should_panic(expected = "attempt to multiply with overflow")]
    fn unmerged_at_min() {
        let l = Layout::new(
            int_tuple![Int::<3>, Int::<2>],
            int_tuple![Int::<1>, Int::<3>],
        );
        let _ = l(int::MIN);
    }

    #[test]
    fn last_unit_is_observable() {
        let l = Layout::new(
            int_tuple![Int::<2>, Int::<1>],
            int_tuple![Int::<1>, Int::<7>],
        );
        assert_eq!(l(2i32), 7);
        assert_eq!(l.coalesce()(2i32), 2);
        assert_eq!(l.coalesce_extended()(2i32), 7);
    }

    #[test]
    fn carry_at_stride_gap() {
        let l = Layout::new(
            int_tuple![Int::<3>, Int::<2>],
            int_tuple![Int::<1>, Int::<8>],
        );
        assert_eq!((l(1i32), l(2i32), l(3i32)), (1, 2, 8));
    }

    #[test]
    fn dynamic_coalesce_can_keep_contiguous_axes() {
        let l = Layout::new(int_tuple![3i32, 2i32], int_tuple![1i32, 3i32]);
        assert_eq!(l.coalesce().rank(), 2);
    }

    #[test]
    fn zero_shift_collision() {
        let s = Swizzle::new(1i32, 0i32, 0i32);
        assert!(!s.is_involution());
        assert_eq!(s(0i32), s(1i32));
    }
}
