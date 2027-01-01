#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl
)]
#![allow(incomplete_features)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use noodte::basis::BasisCombination;
use noodte::integer::{Int, Int64, Integer, add64, int, int64, mul, mul64};
use noodte::layout::Layout;
use noodte::shape::size64;
use noodte::stride::{inner_product64, linear_bounds64, prefix_product, prefix_product64};
use noodte::tensor::{
    CapacityAccessor, SliceAccessor64, domain_offset64, make_tensor, make_tensor64,
};
use noodte::{int_tuple, static_value, tuple};

const TABLE_ROWS: int = 160_003_584;
const TABLE_COLS: int = 128;
const TABLE_ELEMS: int64 = 20_480_458_752;
const TABLE_MAX: int64 = 20_480_458_751;
const LAST_ROW: int = 160_003_583;
const LAST_ROW_OFFSET: int64 = 20_480_458_624;

type TableShape = noodte::tuple::Til<int, noodte::tuple::Til<int, noodte::tuple::Nil>>;

fn large_table_layout() -> Layout<TableShape, TableShape> {
    Layout::new(
        int_tuple![TABLE_ROWS, TABLE_COLS],
        int_tuple![TABLE_COLS, 1i32],
    )
}

#[test]
fn wide_mul_accepts_product_that_overflows_i32() {
    assert!(catch_unwind(|| mul(TABLE_ROWS, TABLE_COLS)).is_err());
    assert_eq!(mul64(TABLE_ROWS as int64, TABLE_COLS as int64), TABLE_ELEMS);
}

#[test]
fn default_32bit_queries_still_overflow_on_large_table() {
    let layout = large_table_layout();
    assert!(catch_unwind(AssertUnwindSafe(|| layout.size())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| layout.linear_bounds())).is_err());
}

#[test]
fn capacity_only_accessor_validates_large_table_without_allocation() {
    let layout = large_table_layout();
    assert_eq!(layout.size64(), TABLE_ELEMS);
    assert_eq!(layout.linear_bounds64(), Some((0, TABLE_MAX)));
    assert_eq!(
        linear_bounds64(layout.shape, layout.stride),
        Some((0, TABLE_MAX))
    );

    let tensor = make_tensor64(CapacityAccessor::new(TABLE_ELEMS as usize), layout);
    let _ = tensor.validate_layout64();
    assert_eq!(tensor.size64(), TABLE_ELEMS);
    assert_eq!(tensor.accessor.capacity(), TABLE_ELEMS as usize);
    assert_eq!(tensor.accessor.offset_index(), 0);

    let last_row = tensor
        .try_slice64(tuple![LAST_ROW, ..])
        .expect("last row is in bounds");
    assert_eq!(last_row.accessor.offset_index(), LAST_ROW_OFFSET);
    assert_eq!(last_row.size64(), TABLE_COLS as int64);
}

#[test]
fn contiguous_2pow31_size_and_i32_max_offset_are_checked_separately() {
    let layout = Layout::new(int_tuple![1_048_576i32, 2048i32], int_tuple![2048i32, 1i32]);
    assert_eq!(layout.size64(), 1i64 << 31);
    assert_eq!(size64(&layout.shape), 1i64 << 31);
    assert_eq!(layout.linear_bounds64(), Some((0, i32::MAX as int64)));
    // The 32-bit max offset already fitted in i32 on main; size did not.
    assert_eq!(layout.linear_bounds(), Some((0, i32::MAX)));
    assert!(catch_unwind(AssertUnwindSafe(|| layout.size())).is_err());
}

#[test]
fn stride_larger_than_i32_max_is_widened_before_multiply() {
    let stride = i32::MAX as int64 + 1;
    let layout = Layout::new(int_tuple![3i32, 2i32], tuple![stride, 1i64]);
    assert_eq!(layout.size64(), 6);
    assert_eq!(layout.linear_bounds64(), Some((0, 2 * stride + 1)));
    assert_eq!(layout.call64(tuple![2i32, 1i32]), 2 * stride + 1);
    assert_eq!(
        inner_product64(tuple![2i32, 1i32], tuple![stride, 1i64]),
        2 * stride + 1
    );
}

#[test]
fn nonzero_origin_shifts_capacity_accessor() {
    let layout = large_table_layout();
    let origin = 64i64;
    let tensor = make_tensor64(
        CapacityAccessor::with_offset((TABLE_ELEMS + origin) as usize, origin),
        layout,
    );
    assert_eq!(tensor.accessor.offset_index(), origin);
    assert_eq!(tensor.layout.linear_bounds64(), Some((0, TABLE_MAX)));

    let shifted = tensor.domain_offset64(tuple![1i32, 0i32]);
    assert_eq!(
        shifted.accessor.offset_index(),
        origin + TABLE_COLS as int64
    );

    let last_row = tensor.slice_in_bounds64(tuple![LAST_ROW, ..]);
    assert_eq!(last_row.accessor.offset_index(), origin + LAST_ROW_OFFSET);
}

#[test]
fn reversed_view_reports_negative_wide_bounds() {
    let layout = Layout::new(int_tuple![4i32, 8i32], tuple![-8i32, -1i32]);
    assert_eq!(layout.linear_bounds64(), Some((-31, 0)));
    assert_eq!(layout.call64(tuple![3i32, 7i32]), -31);

    let tensor = make_tensor64(CapacityAccessor::with_offset(32, 31), layout);
    let origin = tensor.slice_in_bounds64(tuple![3i32, 7i32]);
    assert_eq!(origin.accessor.offset_index(), 0);
}

#[test]
fn mixed_static_inner_and_runtime_outer_shape() {
    let rows = TABLE_ROWS;
    let layout = Layout::new(
        int_tuple![rows, Int::<128>],
        int_tuple![Int::<128>, Int::<1>],
    );
    assert_eq!(layout.size64(), TABLE_ELEMS);
    assert_eq!(layout.linear_bounds64(), Some((0, TABLE_MAX)));

    let tensor = make_tensor64(CapacityAccessor::new(TABLE_ELEMS as usize), layout);
    let last_row = tensor.slice_in_bounds64(tuple![LAST_ROW, ..]);
    assert_eq!(last_row.accessor.offset_index(), LAST_ROW_OFFSET);
    assert_eq!(last_row.size64(), 128);
}

#[test]
#[should_panic(expected = "overflow")]
fn true_i64_overflow_is_detected_before_narrowing() {
    let _ = mul64(i64::MAX, 2);
}

#[test]
#[should_panic(expected = "overflow")]
fn true_i64_bounds_overflow_is_detected_before_capacity_check() {
    let layout = Layout::new(int_tuple![3i32], tuple![i64::MAX]);
    let _ = make_tensor64(CapacityAccessor::new(1), layout);
}

#[test]
fn slice_accessor64_reads_after_wide_offset() {
    let data: Vec<i32> = (0..12).collect();
    let layout = Layout::new(int_tuple![3i32, 4i32], int_tuple![4i32, 1i32]);
    let tensor = make_tensor64(data.as_slice(), layout);
    assert_eq!(tensor.try_get64(tuple![2i32, 3i32]), Some(11));
    let row = tensor.slice_in_bounds64(tuple![2i32, ..]);
    assert_eq!(row.accessor.offset_index(), 8);
    assert_eq!(row.try_get64(tuple![3i32]), Some(11));
}

#[test]
fn default_make_tensor_keeps_32bit_tile_path() {
    let data = [0i32, 1, 2, 3, 4, 5, 6, 7];
    let tensor = make_tensor(&data, int_tuple![Int::<2>, Int::<4>]);
    assert_eq!(tensor.size(), 8);
    assert_eq!(tensor.layout.linear_bounds(), Some((0, 7)));
    assert_eq!(tensor.try_get(tuple![1i32, 3i32]), Some(7));
    let _ = SliceAccessor64::<i32>::new(&data);
    assert_eq!(add64(1, 2), 3);
}

fn generic_integer_int_tuple<I: Integer>(x: I) {
    let _ = int_tuple![x, 1i32];
}

#[test]
fn shape_input_uses_64bit_prefix_product() {
    let shape = int_tuple![65536i32, 65536i32, 2i32];
    assert!(catch_unwind(|| prefix_product(shape)).is_err());
    assert_eq!(
        prefix_product64(shape),
        tuple![1i64, 65536i64, 4_294_967_296i64]
    );

    let from_shape = make_tensor64(CapacityAccessor::new(1usize << 33), shape);
    let explicit = make_tensor64(
        CapacityAccessor::new(1usize << 33),
        Layout::new(shape, tuple![1i64, 65536i64, 4_294_967_296i64]),
    );
    assert_eq!(from_shape.size64(), 1i64 << 33);
    assert_eq!(from_shape.layout.stride, explicit.layout.stride);
    assert_eq!(
        from_shape.layout.linear_bounds64(),
        explicit.layout.linear_bounds64()
    );
}

#[test]
fn generic_integer_callers_still_build_int_tuples() {
    generic_integer_int_tuple(4i32);
    generic_integer_int_tuple(Int::<4>);
    let wide = int_tuple![Int64::<3>, 1i64];
    assert_eq!(wide.0, Int64::<3>);
    assert_eq!(static_value::<Int64<7>>(), Int64::<7>);
}

#[test]
fn zero_stride_does_not_clear_prior_wide_offset() {
    let data = [10i32, 11, 12, 13, 14, 15, 16, 17];
    let layout = Layout::new(
        int_tuple![4i32, 2i32],
        tuple![1i32, BasisCombination::zero()],
    );
    assert_eq!(layout.call64(tuple![2i32, 1i32]), 2);

    let tensor = make_tensor64(&data, layout);
    assert_eq!(tensor.try_get64(tuple![2i32, 1i32]), Some(12));
    let slice = tensor.slice_in_bounds64(tuple![2i32, ..]);
    assert_eq!(slice.accessor.offset_index(), 2);
    assert_eq!(slice.try_get64(tuple![1i32]), Some(12));

    let scalar = Layout::new(4i32, BasisCombination::zero());
    assert_eq!(scalar.call64(2i32), 0);
    let scalar_tensor = make_tensor64(&data, scalar);
    assert_eq!(scalar_tensor.try_get64(2i32), Some(10));
}

#[test]
fn domain_offset64_accepts_complete_coordinates() {
    let data: Vec<i32> = (0..12).collect();
    let tensor = make_tensor64(data.as_slice(), int_tuple![3i32, 4i32]);
    let shifted = tensor.domain_offset64(tuple![1i32, 1i32]);
    assert_eq!(shifted.accessor.offset_index(), 4);
    let shifted_fn = domain_offset64(tensor, tuple![1i32, 1i32]);
    assert_eq!(shifted_fn.accessor.offset_index(), 4);
}
