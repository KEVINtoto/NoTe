#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl
)]
#![allow(incomplete_features)]

use std::cell::Cell;
use std::thread;

use noodte::basis::BasisCombination;
use noodte::integer::Int;
use noodte::layout::Layout;
use noodte::tensor::{
    Accessor, AccessorBase, CellAccessor, MutableAccessor, SliceMutAccessor, Tensor, make_tensor,
    make_tensor_mut,
};
use noodte::tuple::Nil;
use noodte::{f2, int_tuple, tuple};

struct Output<'a>(&'a mut [u16]);
impl AccessorBase for Output<'_> {}

fn assert_send_sync<T: Send + Sync>(_: &T) {}
fn assert_send<T: Send>(_: &T) {}

#[test]
fn tensor_new_accepts_non_copy_exclusive_accessor() {
    let mut buf = [1u16, 2, 3, 4];
    let tensor = Tensor::new(Output(&mut buf), Layout::from_shape(Int::<4>));
    assert_eq!(tensor.accessor.0, &mut [1, 2, 3, 4]);
}

#[test]
fn slice_mut_f32_is_send_sync_and_make_tensor_keeps_cell_accessor() {
    let mut exclusive_buf = [0.0f32; 4];
    let exclusive = make_tensor_mut(&mut exclusive_buf, Int::<4>);
    assert_send_sync(&exclusive);
    assert_send_sync(&exclusive.accessor);

    let mut shared_buf = [0.0f32; 4];
    let shared = make_tensor(&mut shared_buf, Int::<4>);
    let _: CellAccessor<'_, f32> = shared.accessor;
    let copied = shared;
    assert_eq!(copied.accessor.offset_index(), 0);
}

#[test]
fn slice_mut_auto_traits_follow_the_mutable_slice() {
    let mut cells = [Cell::new(1i32), Cell::new(2)];
    let accessor = SliceMutAccessor::new(&mut cells);
    assert_send(&accessor);
}

#[test]
fn exclusive_reads_writes_reborrows_and_nonzero_offsets() {
    let mut buf = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let layout = Layout::new(
        int_tuple![Int::<2>, Int::<4>],
        int_tuple![Int::<4>, Int::<1>],
    );
    let mut tensor = make_tensor_mut(&mut buf, layout);

    tensor.set(tuple![1i32, 2i32], 42.0);
    assert_eq!(tensor.at(tuple![1i32, 2i32]), 42.0);
    assert_eq!(tensor.at_mut(tuple![1i32, 2i32]), 42.0);

    {
        let readonly = tensor.reborrow();
        assert_eq!(readonly.at(tuple![1i32, 2i32]), 42.0);
        assert_eq!(readonly.accessor.offset_index(), 0);
    }

    {
        let mut rebound = tensor.reborrow_mut();
        rebound.set(tuple![0i32, 1i32], 11.0);
        assert_eq!(rebound.accessor.offset_index(), 0);
    }
    assert_eq!(tensor.at(tuple![0i32, 1i32]), 11.0);

    {
        let mut row = tensor.slice_in_bounds_mut(tuple![1i32, ..]);
        assert_eq!(row.accessor.offset_index(), 4);
        assert_eq!(row.at(2i32), 42.0);
        row.set(3i32, 43.0);
        assert_eq!(row.contiguous_slice_mut(), &mut [4.0, 5.0, 42.0, 43.0]);
    }

    {
        let consumed = tensor.try_into_slice(tuple![1i32, ..]).unwrap();
        assert_eq!(consumed.accessor.offset_index(), 4);
        assert_eq!(consumed.at(3i32), 43.0);
    }
    assert_eq!(buf[7], 43.0);
}

#[test]
fn empty_exclusive_views_preserve_offset() {
    let mut buf = [7.0f32];
    let layout = Layout::new(int_tuple![0i32, 1i32], int_tuple![1i32, 1i32]);
    let mut tensor = Tensor::from_slice_mut_exclusive(&mut buf, layout);
    let mut empty = tensor.slice_in_bounds_mut(tuple![.., 0i32]);
    assert_eq!(empty.shape(), int_tuple![0i32]);
    assert_eq!(empty.accessor.offset_index(), 0);
    assert!(empty.contiguous_slice_mut().is_empty());
    assert_eq!(buf, [7.0]);
}

#[test]
fn split_contiguous_subrange_across_scoped_threads() {
    let mut storage = [9.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0];
    {
        let layout = Layout::new(
            int_tuple![Int::<2>, Int::<4>],
            int_tuple![Int::<4>, Int::<1>],
        );
        let mut tensor = make_tensor_mut(&mut storage[1..9], layout);
        let mut row = tensor.slice_in_bounds_mut(tuple![1i32, ..]);
        assert_eq!(row.accessor.offset_index(), 4);
        let slice = row.contiguous_slice_mut();
        assert_eq!(slice.len(), 4);
        let (left, right) = slice.split_at_mut(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                left[0] = 1.0;
                left[1] = 2.0;
            });
            scope.spawn(|| {
                right[0] = 3.0;
                right[1] = 4.0;
            });
        });
        assert_eq!(row.at(0i32), 1.0);
        assert_eq!(row.at(1i32), 2.0);
        assert_eq!(row.at(2i32), 3.0);
        assert_eq!(row.at(3i32), 4.0);
        assert_eq!(tensor.at(tuple![1i32, 0i32]), 1.0);
        assert_eq!(tensor.at(tuple![0i32, 0i32]), 0.0);
    }
    assert_eq!(storage, [9.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 8.0]);
}

#[test]
#[should_panic(
    expected = "tensor view is not a dense contiguous range starting at its effective offset"
)]
fn contiguous_slice_mut_rejects_sparse_overlapping_layout() {
    let mut buf = [0.0f32; 8];
    let layout = Layout::new(
        int_tuple![Int::<2>, Int::<2>, Int::<2>],
        int_tuple![Int::<1>, Int::<1>, Int::<5>],
    );
    let mut tensor = Tensor::from_slice_mut_exclusive(&mut buf, layout);
    let _ = tensor.contiguous_slice_mut();
}

#[test]
fn contiguous_slice_mut_accepts_dense_permuted_layout() {
    let mut buf = [0.0f32, 1.0, 2.0, 3.0];
    let layout = Layout::new(
        int_tuple![Int::<2>, Int::<2>],
        int_tuple![Int::<2>, Int::<1>],
    );
    let mut tensor = Tensor::from_slice_mut_exclusive(&mut buf, layout);
    assert_eq!(tensor.contiguous_slice_mut(), &mut [0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn empty_exclusive_subviews_keep_parent_offset() {
    let mut empty: [f32; 0] = [];
    let layout = Layout::new(int_tuple![2i32, 0i32], int_tuple![1i32, 1i32]);
    let mut tensor = make_tensor_mut(&mut empty, layout);
    {
        let mut row = tensor.at_mut(tuple![1i32, ..]);
        assert_eq!(row.accessor.offset_index(), 0);
        assert!(row.contiguous_slice_mut().is_empty());
    }
    let row = tensor.into_at(tuple![1i32, ..]);
    assert_eq!(row.accessor.offset_index(), 0);

    let mut storage = [1.0f32, 2.0, 3.0];
    let mut parent = make_tensor_mut(
        SliceMutAccessor::new(&mut storage).offset_into(2i32),
        Layout::new(int_tuple![1i32, 0i32], int_tuple![1i32, 1i32]),
    );
    {
        let mut row = parent.at_mut(tuple![0i32, ..]);
        assert_eq!(row.accessor.offset_index(), 2);
        assert!(row.contiguous_slice_mut().is_empty());
    }
    let row = parent.into_at(tuple![0i32, ..]);
    assert_eq!(row.accessor.offset_index(), 2);
}

#[test]
fn exclusive_tensor_validate_layout_accepts_non_copy_accessor() {
    let mut buf = [0.0f32; 4];
    let tensor = make_tensor_mut(&mut buf, 4i32).validate_layout();
    assert_eq!(tensor.size(), 4);
}

#[test]
fn make_tensor_mut_checks_capacity_of_offset_accessor() {
    let layout = Layout::new(4i32, -1i32);
    let mut ok = [10.0f32, 20.0, 30.0, 40.0];
    let tensor = make_tensor_mut(SliceMutAccessor::new(&mut ok).offset_into(3i32), layout);
    assert_eq!(tensor.at(0i32), 40.0);
    assert_eq!(tensor.at(3i32), 10.0);

    let mut too_small = [10.0f32, 20.0, 30.0, 40.0];
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        make_tensor_mut(
            SliceMutAccessor::new(&mut too_small).offset_into(2i32),
            layout,
        );
    }));
    assert!(rejected.is_err());
}

#[test]
fn exclusive_static_coordinates_and_f2_complete_coordinates() {
    let mut buf = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let layout = Layout::new(
        int_tuple![Int::<2>, Int::<4>],
        int_tuple![Int::<4>, Int::<1>],
    );
    let mut tensor = make_tensor_mut(&mut buf, layout);

    tensor.set(tuple![Int::<1>, Int::<2>], 42.0);
    assert_eq!(tensor.at_mut(tuple![Int::<1>, Int::<2>]), 42.0);
    {
        let mut row = tensor.at_mut(tuple![Int::<1>, ..]);
        assert_eq!(row.accessor.offset_index(), 4);
        assert_eq!(row.at(Int::<2>), 42.0);
        row.set(Int::<3>, 43.0);
    }
    assert_eq!(tensor.at(tuple![Int::<1>, Int::<3>]), 43.0);

    let consumed = make_tensor_mut(&mut buf, layout);
    assert_eq!(consumed.into_at(tuple![Int::<1>, Int::<2>]), 42.0);
    let consumed = make_tensor_mut(&mut buf, layout);
    let row = consumed.into_at(tuple![Int::<1>, ..]);
    assert_eq!(row.accessor.offset_index(), 4);
    assert_eq!(row.at(Int::<3>), 43.0);

    let mut empty: [f32; 0] = [];
    let empty_layout = Layout::new(
        int_tuple![Int::<2>, Int::<0>],
        int_tuple![Int::<1>, Int::<1>],
    );
    let mut empty_tensor = make_tensor_mut(&mut empty, empty_layout);
    {
        let mut row = empty_tensor.at_mut(tuple![Int::<1>, ..]);
        assert_eq!(row.accessor.offset_index(), 0);
        assert!(row.contiguous_slice_mut().is_empty());
    }
    let row = empty_tensor.into_at(tuple![Int::<1>, ..]);
    assert_eq!(row.accessor.offset_index(), 0);

    let mut f2_buf: [f32; 16] = core::array::from_fn(|i| i as f32);
    let f2_layout = Layout::new(
        int_tuple![Int::<4>, Int::<4>],
        tuple![f2!(Int::<1>), f2!(Int::<4>)],
    );
    let mut f2_tensor = make_tensor_mut(&mut f2_buf, f2_layout);
    let expected = f2_tensor.at(tuple![1i32, 2i32]);
    assert_eq!(f2_tensor.at_mut(tuple![1i32, 2i32]), expected);
    assert_eq!(f2_tensor.at_mut(tuple![Int::<1>, Int::<2>]), expected);

    let f2_consumed = make_tensor_mut(&mut f2_buf, f2_layout);
    assert_eq!(f2_consumed.into_at(tuple![1i32, 2i32]), expected);
    let f2_consumed = make_tensor_mut(&mut f2_buf, f2_layout);
    assert_eq!(f2_consumed.into_at(tuple![Int::<1>, Int::<2>]), expected);
}

#[test]
fn exclusive_offset_methods_accept_integer_and_zero_offsets() {
    let mut buf = [1i32, 2, 3, 4];
    let mut acc = SliceMutAccessor::new(&mut buf);
    {
        let shifted = acc.offset_mut(1i32);
        assert_eq!(shifted.offset_index(), 1);
    }
    {
        let zero = acc.offset_mut(Nil);
        assert_eq!(zero.offset_index(), 0);
    }
    {
        let zero = acc.offset_mut(BasisCombination::<Nil>::default());
        assert_eq!(zero.offset_index(), 0);
    }

    let into_int = SliceMutAccessor::new(&mut buf).offset_into(2i32);
    assert_eq!(into_int.offset_index(), 2);

    let mut buf2 = [1i32, 2, 3, 4];
    let into_nil = SliceMutAccessor::new(&mut buf2).offset_into(Nil);
    assert_eq!(into_nil.offset_index(), 0);

    let mut buf3 = [1i32, 2, 3, 4];
    let into_basis =
        SliceMutAccessor::new(&mut buf3).offset_into(BasisCombination::<Nil>::default());
    assert_eq!(into_basis.offset_index(), 0);
}

#[test]
fn exclusive_accessor_offset_mut_and_into_preserve_base() {
    let mut buf = [10i32, 20, 30, 40];
    let mut acc = SliceMutAccessor::new(&mut buf);
    {
        let mut shifted = acc.offset_mut(2i32);
        assert_eq!(shifted.offset_index(), 2);
        shifted.store(1i32, 99);
        assert_eq!(shifted.load(0i32), 30);
    }
    assert_eq!(acc.load(3i32), 99);

    let shifted = acc.offset_into(1i32);
    assert_eq!(shifted.offset_index(), 1);
    assert_eq!(shifted.load(0i32), 20);
}

#[test]
fn static_empty_slices_skip_overflowing_offset() {
    // The selected row is in bounds, but its unused offset would be 2^31.
    let layout = Layout::new(
        int_tuple![Int::<65536>, Int::<0>],
        int_tuple![Int::<65536>, Int::<1>],
    );
    let coord = tuple![Int::<32768>, ..];
    let mut storage = [0u8; 2];
    let mut t = make_tensor_mut(
        SliceMutAccessor::new(&mut storage).offset_into(2i32),
        layout,
    );
    let mut row = t.at_mut(coord);
    assert_eq!(row.accessor.offset_index(), 2);
    assert!(row.contiguous_slice_mut().is_empty());
    assert!(t.try_slice_mut(tuple![Int::<65536>, ..]).is_none());
    assert_eq!(t.slice_in_bounds_mut(coord).accessor.offset_index(), 2);
    assert_eq!(t.into_at(coord).accessor.offset_index(), 2);

    let mut empty = [0u8; 0];
    let t = make_tensor_mut(&mut empty, layout);
    assert!(
        t.try_into_slice(coord)
            .unwrap()
            .contiguous_slice_mut()
            .is_empty()
    );
}
