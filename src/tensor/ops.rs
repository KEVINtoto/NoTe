//! Tensor indexing, slicing, layout-algebra pass-through, [`domain_offset`], and partitioning.
//!
//! # Main Interfaces
//!
//! - **Indexing & slicing**: [`TensorIndex`] (`Tensor::at` and `const` `Fn` call syntax for
//!   1–6 arguments), [`TensorSet`] (`Tensor::set`), [`TensorIndexMut`] (`Tensor::at_mut`),
//!   and [`TensorIndexInto`] (`Tensor::into_at`).
//! - **Bounds-checked integer access**: [`Tensor::validate_layout`], [`Tensor::try_get`],
//!   [`Tensor::get_in_bounds`], [`Tensor::try_set`], [`Tensor::set_in_bounds`],
//!   [`Tensor::try_slice`], [`Tensor::slice_in_bounds`], [`Tensor::try_slice_mut`],
//!   [`Tensor::slice_in_bounds_mut`], and [`Tensor::contiguous_slice_mut`].
//! - **Layout-algebra pass-through**: `Tensor` implementations of
//!   [`CoalesceTarget`], [`CoalesceProfile`], [`CoalesceExtended`], [`Composition`], [`ComposeTile`],
//!   [`LogicalDivide`], [`LogicalDivideAt`], [`RegroupTiled`], [`RegroupFlat`], and
//!   [`IntoGcdShape`] (with [`ZippedDivide`], [`ZippedDivideAt`], [`TiledDivide`], and
//!   [`FlatDivide`] inherited automatically via blanket impls).
//! - **Origin shift**: [`domain_offset`] / [`Tensor::domain_offset`].
//! - **Partitioning & tiling**:
//!   - [`local_tile`] / [`Tensor::local_tile`] (`zipped_divide(tensor, tiler).at(tuple!(.., coord))`,
//!     keeping mode 0 grouped as `Tile` per PyCuTe);
//!   - [`inner_partition`] / [`Tensor::inner_partition`] (unpacks `Tile` modes and pads shorter
//!     tuple `coord` with `..` per CuTe `tensor_impl.hpp`);
//!   - [`outer_partition`] / [`Tensor::outer_partition`] (slices `Tile` at `coord` and unpacks
//!     `Rest` modes);
//!   - [`local_tile_proj`] / [`Tensor::local_tile_proj`] (`dice_by` projection + [`inner_partition`]);
//!   - [`local_partition`] / [`Tensor::local_partition`] and [`local_partition_proj`] /
//!     [`Tensor::local_partition_proj`] (thread-layout partitioning via [`outer_partition`]).
//!
//! # Usage
//!
//! ```
//! # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
//! # #![allow(incomplete_features)]
//! use noodte::integer::Int;
//! use noodte::tensor::{local_tile, make_tensor};
//! use noodte::{int_tuple, tuple};
//!
//! let mut buf = [0i32; 16];
//! let mut t = make_tensor(&mut buf, int_tuple![Int::<4>, Int::<4>]);
//! assert!(t.try_set(int_tuple![2i32, 1i32], 7));
//! assert_eq!(t.try_get(int_tuple![2i32, 1i32]), Some(7));
//! assert_eq!(t.try_get(int_tuple![4i32, 0i32]), None);
//!
//! let tile = local_tile(t, int_tuple![Int::<2>, Int::<2>], int_tuple![1i32, 0i32]);
//! assert_eq!(tile(tuple!((0i32, 1i32))), 7);
//! ```
//!
//! # Notes
//!
//! - Complete coordinates (no `..` wildcards) slice the layout to `Layout<Nil, Nil>` (rank 0)
//!   and dereference the accessor; coordinates containing `..` produce a rank-`> 0` sliced
//!   layout and return a sub-[`Tensor`] sharing the underlying storage.
//! - Calling [`Tensor::set`] with a partial coordinate (containing `..`) or on a read-only
//!   accessor fails at compile time.
//! - [`TensorIndex`], [`TensorSet`], [`domain_offset`], and the partitioning helpers work
//!   uniformly on integer, [`F2`](crate::f2::F2)-swizzled (producing
//!   [`F2OffsetAccessor`](super::F2OffsetAccessor)), and coordinate-basis
//!   ([`identity_tensor`](super::identity_tensor)) layouts; [`Tensor::try_get`],
//!   [`Tensor::get_in_bounds`], [`Tensor::try_set`], [`Tensor::set_in_bounds`],
//!   [`Tensor::try_slice`], and [`Tensor::slice_in_bounds`] operate specifically on
//!   integer-coordinate, integer-offset (`int`) layouts.

use core::ops::RangeFull;

use crate::algebra::coalesce::{CoalesceExtended, CoalesceProfile, CoalesceTarget};
use crate::algebra::composition::{ComposeTile, Composition};
use crate::algebra::greatest_common_domain::IntoGcdShape;
use crate::algebra::logical_divide::{
    FlatDivide, LogicalDivide, LogicalDivideAt, RegroupFlat, RegroupTiled, TiledDivide,
    ZippedDivide, ZippedDivideAt,
};
use crate::basis::BasisCombination;
use crate::integer::{Integer, add, int, int64, mul};
use crate::layout::{GetFlatCoord, Layout, OffsetAndSlice};
use crate::shape::{InBounds, IndexToCoord, IntegerCoordinate, Shape, ShapeScalar};
use crate::stride::{
    InnerProduct, IntegerOffset, IntegerOffset64, LinearBounds, LinearBounds64, Stride,
};
use crate::tuple::{
    DiceBy, Flatten, Get, GetOutput, Item, Nil, PadCoord, ProductEach, RepeatModes, SliceBy, Til,
    Tuple, WeaklyCongruent, Wrap, dice_by, product_each, slice_by,
};

use super::accessor::{
    Accessor, AccessorOffset, AccessorOffsetInto, AccessorOffsetMut, LinearOffset, MutableAccessor,
    SliceMutAccessor,
};
use super::{AccessorBase, Tensor};

/// Compile-time dispatch on the residual sliced layout from [`OffsetAndSlice`]:
/// - `Layout<Nil, Nil>` (rank 0, complete coordinate) dereferences the accessor.
/// - `Layout<Til<SH, ST>, Til<DH, DT>>` (rank > 0, partial coordinate)
///   shifts the accessor and returns a sub-[`Tensor`].
#[doc(hidden)]
pub const trait TensorIndexDispatch<A, Off> {
    type Output;

    fn index_dispatch(self, accessor: &A, offset: Off) -> Self::Output;
}

const impl<A, Off> TensorIndexDispatch<A, Off> for Layout<Nil, Nil>
where
    A: [const] Accessor<Off>,
{
    type Output = A::Item;

    fn index_dispatch(self, accessor: &A, offset: Off) -> Self::Output {
        accessor.load(offset)
    }
}

const impl<A, Off, SH, ST, DH, DT> TensorIndexDispatch<A, Off> for Layout<Til<SH, ST>, Til<DH, DT>>
where
    A: [const] AccessorOffset<Off>,
    SH: Shape,
    ST: Tuple + Shape,
    DH: Stride<SH>,
    DT: Tuple + Stride<ST>,
{
    type Output = Tensor<A::Output, Layout<Til<SH, ST>, Til<DH, DT>>>;

    fn index_dispatch(self, accessor: &A, offset: Off) -> Self::Output {
        Tensor {
            accessor: accessor.offset(offset),
            layout: self,
        }
    }
}

/// Unified read/slice indexing on a [`Tensor`] with coordinate `C`.
///
/// Mirrors PyCuTe's `Tensor.__getitem__`: a complete coordinate evaluates to the element
/// value, while a coordinate containing one or more `..` wildcards evaluates to a
/// sub-[`Tensor`] over the unnamed modes.
pub const trait TensorIndex<C> {
    /// Element value (for complete coordinates) or sub-[`Tensor`] (for slicing coordinates).
    type Output;

    /// Evaluates or slices `self` at `coord`.
    fn tensor_at(&self, coord: C) -> Self::Output;
}

const impl<A, S, D, C> TensorIndex<C> for Tensor<A, Layout<S, D>>
where
    S: [const] Shape,
    D: [const] Stride<S>,
    Layout<S, D>: [const] OffsetAndSlice<C>,
    Layout<
        <Layout<S, D> as OffsetAndSlice<C>>::SlicedShape,
        <Layout<S, D> as OffsetAndSlice<C>>::SlicedStride,
    >: [const] TensorIndexDispatch<A, <Layout<S, D> as OffsetAndSlice<C>>::Offset>,
{
    type Output = <Layout<
        <Layout<S, D> as OffsetAndSlice<C>>::SlicedShape,
        <Layout<S, D> as OffsetAndSlice<C>>::SlicedStride,
    > as TensorIndexDispatch<A, <Layout<S, D> as OffsetAndSlice<C>>::Offset>>::Output;

    fn tensor_at(&self, coord: C) -> Self::Output {
        let (offset, sliced) = self.layout.offset_and_slice(coord);
        sliced.index_dispatch(&self.accessor, offset)
    }
}

/// Element write on a mutable [`Tensor`] requiring a complete coordinate `C`.
///
/// Mirrors PyCuTe's `Tensor.__setitem__`: incomplete coordinates (containing `..`) fail at
/// compile time because their residual sliced layout is not `Layout<Nil, Nil>`.
pub const trait TensorSet<C> {
    /// Element type written to the backing accessor.
    type Item;

    /// Writes `value` at complete coordinate `coord`.
    fn tensor_set(&mut self, coord: C, value: Self::Item);
}

const impl<A, S, D, C> TensorSet<C> for Tensor<A, Layout<S, D>>
where
    S: [const] Shape,
    D: [const] Stride<S>,
    Layout<S, D>: [const] OffsetAndSlice<C, SlicedShape = Nil, SlicedStride = Nil>,
    A: [const] MutableAccessor<<Layout<S, D> as OffsetAndSlice<C>>::Offset>,
{
    type Item = A::Item;

    fn tensor_set(&mut self, coord: C, value: Self::Item) {
        let (offset, _) = self.layout.offset_and_slice(coord);
        self.accessor.store(offset, value);
    }
}

// A lazy closure alone cannot avoid overflow in the type of a static inner
// product. Select the empty case before requiring the coordinate product.
const EMPTY_SLICE<S: Shape, C: SliceBy<S, Output: Shape>>: bool =
    <C as SliceBy<S>>::Output::STATIC_HAS_ZERO;

#[doc(hidden)]
pub trait ExclusiveProduct<D, const EMPTY: bool>: Copy {
    type Offset;
    fn exclusive_product(self, stride: D) -> Self::Offset;
}

impl<C: InnerProduct<D>, D> ExclusiveProduct<D, false> for C {
    type Offset = C::Output;

    fn exclusive_product(self, stride: D) -> Self::Offset {
        crate::stride::inner_product(self, stride)
    }
}

// Keep the same integer-only subview restriction even when no offset is used.
trait ExclusiveStride {}
impl<I: Integer> ExclusiveStride for I {}
impl ExclusiveStride for BasisCombination<Nil> {}
impl ExclusiveStride for Nil {}
impl<H: ExclusiveStride, T: ExclusiveStride> ExclusiveStride for Til<H, T> {}

impl<C: Copy, D: ExclusiveStride> ExclusiveProduct<D, true> for C {
    type Offset = int;

    fn exclusive_product(self, _: D) -> int {
        0
    }
}

type ExclusiveOffset<S, D, C> =
    <<C as IndexToCoord<S>>::Output as ExclusiveProduct<D, { EMPTY_SLICE::<S, C> }>>::Offset;

/// Exclusive mutable indexing/slicing dispatch for accessors that reborrow through `&mut self`.
///
/// `offset` is evaluated lazily so empty exclusive slices can skip layout evaluation.
#[doc(hidden)]
pub trait TensorIndexMutDispatch<A, Off> {
    /// Element value (complete coordinate) or exclusive sub-[`Tensor`] (slicing coordinate).
    type Output<'short>
    where
        A: 'short;

    /// Evaluates or slices `accessor`, calling `offset` only when the offset is needed.
    fn index_dispatch_mut<'short, GetOffset>(
        self,
        accessor: &'short mut A,
        offset: GetOffset,
    ) -> Self::Output<'short>
    where
        A: 'short,
        GetOffset: FnOnce() -> Off;
}

impl<A, Off> TensorIndexMutDispatch<A, Off> for Layout<Nil, Nil>
where
    A: Accessor<Off>,
{
    type Output<'short>
        = A::Item
    where
        A: 'short;

    fn index_dispatch_mut<'short, GetOffset>(
        self,
        accessor: &'short mut A,
        offset: GetOffset,
    ) -> Self::Output<'short>
    where
        A: 'short,
        GetOffset: FnOnce() -> Off,
    {
        accessor.load(offset())
    }
}

impl<A, Off, SH, ST, DH, DT> TensorIndexMutDispatch<A, Off> for Layout<Til<SH, ST>, Til<DH, DT>>
where
    A: AccessorOffsetMut<int>,
    Off: ExclusiveSliceOffset,
    SH: Shape,
    ST: Tuple + Shape,
    DH: Stride<SH>,
    DT: Tuple + Stride<ST>,
{
    type Output<'short>
        = Tensor<A::Output<'short>, Layout<Til<SH, ST>, Til<DH, DT>>>
    where
        A: 'short;

    fn index_dispatch_mut<'short, GetOffset>(
        self,
        accessor: &'short mut A,
        offset: GetOffset,
    ) -> Self::Output<'short>
    where
        A: 'short,
        GetOffset: FnOnce() -> Off,
    {
        let delta = if self.has_zero() {
            0
        } else {
            offset().exclusive_slice_offset()
        };
        Tensor {
            accessor: accessor.offset_mut(delta),
            layout: self,
        }
    }
}

/// Exclusive indexing/slicing on a [`Tensor`] by borrowing it mutably.
pub trait TensorIndexMut<C> {
    /// Element value or exclusive sub-[`Tensor`].
    type Output<'short>
    where
        Self: 'short;

    /// Evaluates or slices `self` at `coord` through a mutable borrow.
    fn tensor_at_mut<'short>(&'short mut self, coord: C) -> Self::Output<'short>;
}

impl<A, S, D, C> TensorIndexMut<C> for Tensor<A, Layout<S, D>>
where
    S: Shape,
    D: Stride<S>,
    C: IndexToCoord<S> + SliceBy<S> + SliceBy<D>,
    <C as SliceBy<S>>::Output: Shape,
    <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    <C as IndexToCoord<S>>::Output: ExclusiveProduct<D, { EMPTY_SLICE::<S, C> }>,
    SlicedLayout<S, D, C>: TensorIndexMutDispatch<A, ExclusiveOffset<S, D, C>>,
{
    type Output<'short>
        = <SlicedLayout<S, D, C> as TensorIndexMutDispatch<A, ExclusiveOffset<S, D, C>>>::Output<
        'short,
    >
    where
        Self: 'short;

    fn tensor_at_mut<'short>(&'short mut self, coord: C) -> Self::Output<'short> {
        let sliced = Layout::new(
            slice_by(&coord, &self.layout.shape),
            slice_by(&coord, &self.layout.stride),
        );
        sliced.index_dispatch_mut(&mut self.accessor, || {
            coord
                .index_to_coord(&self.layout.shape)
                .exclusive_product(self.layout.stride)
        })
    }
}

/// Consuming exclusive indexing/slicing dispatch.
///
/// `offset` is evaluated lazily so empty exclusive slices can skip layout evaluation.
#[doc(hidden)]
pub trait TensorIndexIntoDispatch<A, Off> {
    /// Element value or consumed exclusive sub-[`Tensor`].
    type Output;

    /// Evaluates or slices a consumed `accessor`, calling `offset` only when needed.
    fn index_dispatch_into<GetOffset>(self, accessor: A, offset: GetOffset) -> Self::Output
    where
        GetOffset: FnOnce() -> Off;
}

impl<A, Off> TensorIndexIntoDispatch<A, Off> for Layout<Nil, Nil>
where
    A: Accessor<Off>,
{
    type Output = A::Item;

    fn index_dispatch_into<GetOffset>(self, accessor: A, offset: GetOffset) -> Self::Output
    where
        GetOffset: FnOnce() -> Off,
    {
        accessor.load(offset())
    }
}

impl<A, Off, SH, ST, DH, DT> TensorIndexIntoDispatch<A, Off> for Layout<Til<SH, ST>, Til<DH, DT>>
where
    A: AccessorOffsetInto<int>,
    Off: ExclusiveSliceOffset,
    SH: Shape,
    ST: Tuple + Shape,
    DH: Stride<SH>,
    DT: Tuple + Stride<ST>,
{
    type Output = Tensor<A::Output, Layout<Til<SH, ST>, Til<DH, DT>>>;

    fn index_dispatch_into<GetOffset>(self, accessor: A, offset: GetOffset) -> Self::Output
    where
        GetOffset: FnOnce() -> Off,
    {
        let delta = if self.has_zero() {
            0
        } else {
            offset().exclusive_slice_offset()
        };
        Tensor {
            accessor: accessor.offset_into(delta),
            layout: self,
        }
    }
}

/// Consuming exclusive indexing/slicing on a [`Tensor`].
pub trait TensorIndexInto<C> {
    /// Element value or consumed exclusive sub-[`Tensor`].
    type Output;

    /// Evaluates or slices `self` at `coord` by consuming the tensor.
    fn tensor_into_at(self, coord: C) -> Self::Output;
}

impl<A, S, D, C> TensorIndexInto<C> for Tensor<A, Layout<S, D>>
where
    S: Shape,
    D: Stride<S>,
    C: IndexToCoord<S> + SliceBy<S> + SliceBy<D>,
    <C as SliceBy<S>>::Output: Shape,
    <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    <C as IndexToCoord<S>>::Output: ExclusiveProduct<D, { EMPTY_SLICE::<S, C> }>,
    SlicedLayout<S, D, C>: TensorIndexIntoDispatch<A, ExclusiveOffset<S, D, C>>,
{
    type Output =
        <SlicedLayout<S, D, C> as TensorIndexIntoDispatch<A, ExclusiveOffset<S, D, C>>>::Output;

    fn tensor_into_at(self, coord: C) -> Self::Output {
        let sliced = Layout::new(
            slice_by(&coord, &self.layout.shape),
            slice_by(&coord, &self.layout.stride),
        );
        sliced.index_dispatch_into(self.accessor, || {
            coord
                .index_to_coord(&self.layout.shape)
                .exclusive_product(self.layout.stride)
        })
    }
}

/// Integer-like layout offsets that exclusive slicing can flatten to [`int`].
///
/// [`F2`](crate::f2::F2) offsets are excluded so exclusive subviews cannot drop XOR origins.
trait ExclusiveSliceOffset: LinearOffset {
    fn exclusive_slice_offset(self) -> int {
        self.linear_offset()
    }
}

impl<I: Integer> ExclusiveSliceOffset for I {}

impl ExclusiveSliceOffset for Nil {}

impl ExclusiveSliceOffset for BasisCombination<Nil> {}

// ------------------------------------------------------------------
// Callable const Fn/FnMut/FnOnce on Tensor (1 to 6 coordinate arguments)
// ------------------------------------------------------------------

const impl<A, S, D, C> FnOnce<(C,)> for Tensor<A, Layout<S, D>>
where
    A: Copy,
    S: Copy,
    D: Copy,
    C: Copy,
    Self: [const] TensorIndex<C>,
{
    type Output = <Self as TensorIndex<C>>::Output;

    extern "rust-call" fn call_once(self, args: (C,)) -> Self::Output {
        let (c0,) = args;
        self.tensor_at(c0)
    }
}

const impl<A, S, D, C> FnMut<(C,)> for Tensor<A, Layout<S, D>>
where
    A: Copy,
    S: Copy,
    D: Copy,
    C: Copy,
    Self: [const] TensorIndex<C>,
{
    extern "rust-call" fn call_mut(&mut self, args: (C,)) -> Self::Output {
        let (c0,) = args;
        self.tensor_at(c0)
    }
}

const impl<A, S, D, C> Fn<(C,)> for Tensor<A, Layout<S, D>>
where
    A: Copy,
    S: Copy,
    D: Copy,
    C: Copy,
    Self: [const] TensorIndex<C>,
{
    extern "rust-call" fn call(&self, args: (C,)) -> Self::Output {
        let (c0,) = args;
        self.tensor_at(c0)
    }
}

macro_rules! impl_tensor_fn_multi {
    ($($param:ident : $idx:tt),+) => {
        impl_tensor_fn_multi!(@build [$($param : $idx),+] []);
    };
    (@build [$param:ident : $idx:tt] [$($rev:ident : $ridx:tt),*]) => {
        impl_tensor_fn_multi!(@emit [$param : $idx $(, $rev : $ridx)*]);
    };
    (@build [$head:ident : $hidx:tt, $($tail:ident : $tidx:tt),+] [$($rev:ident : $ridx:tt),*]) => {
        impl_tensor_fn_multi!(@build [$($tail : $tidx),+] [$head : $hidx $(, $rev : $ridx)*]);
    };
    (@emit [$($rparam:ident : $ridx:tt),+]) => {
        impl_tensor_fn_multi!(@nested_ty [$($rparam),+] Nil => @final [$($rparam : $ridx),+]);
    };
    (@nested_ty [$head:ident] $acc:ty => @final [$($rparam:ident : $ridx:tt),+]) => {
        impl_tensor_fn_multi!(@impl_with Til<$head, $acc>; [$($rparam : $ridx),+]);
    };
    (@nested_ty [$head:ident, $($tail:ident),+] $acc:ty => @final [$($rparam:ident : $ridx:tt),+]) => {
        impl_tensor_fn_multi!(@nested_ty [$($tail),+] Til<$head, $acc> => @final [$($rparam : $ridx),+]);
    };
    (@impl_with $CoordTy:ty; [$($rparam:ident : $ridx:tt),+]) => {
        impl_tensor_fn_multi!(@reverse_back [$($rparam : $ridx),+] [] $CoordTy);
    };
    (@reverse_back [$last:ident : $lidx:tt] [$($fwd:ident : $fidx:tt),*] $CoordTy:ty) => {
        impl_tensor_fn_multi!(@emit_impl [$last : $lidx $(, $fwd : $fidx)*] $CoordTy);
    };
    (@reverse_back [$head:ident : $hidx:tt, $($tail:ident : $tidx:tt),+] [$($fwd:ident : $fidx:tt),*] $CoordTy:ty) => {
        impl_tensor_fn_multi!(@reverse_back [$($tail : $tidx),+] [$head : $hidx $(, $fwd : $fidx)*] $CoordTy);
    };
    (@emit_impl [$($param:ident : $idx:tt),+] $CoordTy:ty) => {
        const impl<A, S, D, $($param),+> FnOnce<($($param,)+)> for Tensor<A, Layout<S, D>>
        where
            A: Copy,
            S: Copy,
            D: Copy,
            $($param: Item,)+
            Self: [const] TensorIndex<$CoordTy>,
        {
            type Output = <Self as TensorIndex<$CoordTy>>::Output;

            extern "rust-call" fn call_once(self, args: ($($param,)+)) -> Self::Output {
                let crd: $CoordTy = impl_tensor_fn_multi!(@pack args; $($idx),+);
                self.tensor_at(crd)
            }
        }

        const impl<A, S, D, $($param),+> FnMut<($($param,)+)> for Tensor<A, Layout<S, D>>
        where
            A: Copy,
            S: Copy,
            D: Copy,
            $($param: Item,)+
            Self: [const] TensorIndex<$CoordTy>,
        {
            extern "rust-call" fn call_mut(&mut self, args: ($($param,)+)) -> Self::Output {
                let crd: $CoordTy = impl_tensor_fn_multi!(@pack args; $($idx),+);
                self.tensor_at(crd)
            }
        }

        const impl<A, S, D, $($param),+> Fn<($($param,)+)> for Tensor<A, Layout<S, D>>
        where
            A: Copy,
            S: Copy,
            D: Copy,
            $($param: Item,)+
            Self: [const] TensorIndex<$CoordTy>,
        {
            extern "rust-call" fn call(&self, args: ($($param,)+)) -> Self::Output {
                let crd: $CoordTy = impl_tensor_fn_multi!(@pack args; $($idx),+);
                self.tensor_at(crd)
            }
        }
    };
    (@pack $args:ident; $head:tt) => {
        Til($args.$head, Nil)
    };
    (@pack $args:ident; $head:tt, $($tail:tt),+) => {
        Til($args.$head, impl_tensor_fn_multi!(@pack $args; $($tail),+))
    };
}

impl_tensor_fn_multi!(C0: 0, C1: 1);
impl_tensor_fn_multi!(C0: 0, C1: 1, C2: 2);
impl_tensor_fn_multi!(C0: 0, C1: 1, C2: 2, C3: 3);
impl_tensor_fn_multi!(C0: 0, C1: 1, C2: 2, C3: 3, C4: 4);
impl_tensor_fn_multi!(C0: 0, C1: 1, C2: 2, C3: 3, C4: 4, C5: 5);

// ------------------------------------------------------------------
// Layout-algebra pass-through for Tensor
// ------------------------------------------------------------------

const impl<A: Copy, S: Copy, D: Copy, const EXTENDED: bool> CoalesceTarget<EXTENDED>
    for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] CoalesceTarget<EXTENDED>,
{
    type Output = Tensor<A, <Layout<S, D> as CoalesceTarget<EXTENDED>>::Output>;

    fn coalesce_target(self) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.coalesce_target(),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy, P> CoalesceProfile<P> for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] CoalesceProfile<P>,
{
    type Output = Tensor<A, <Layout<S, D> as CoalesceProfile<P>>::Output>;

    fn coalesce_with_profile(self) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.coalesce_with_profile(),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy, P> CoalesceExtended<P> for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] CoalesceExtended<P>,
{
    type Output = Tensor<A, <Layout<S, D> as CoalesceExtended<P>>::Output>;

    fn coalesce_z(self) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.coalesce_z(),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy, B> Composition<B> for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] Composition<B>,
{
    type Output = Tensor<A, <Layout<S, D> as Composition<B>>::Output>;

    fn composition(self, b: B) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.composition(b),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy, T> ComposeTile<T> for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] ComposeTile<T>,
{
    type Output = Tensor<A, <Layout<S, D> as ComposeTile<T>>::Output>;

    fn compose_tile(self, tile: T) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.compose_tile(tile),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy> RegroupTiled for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] RegroupTiled,
{
    type Output = Tensor<A, <Layout<S, D> as RegroupTiled>::Output>;

    fn regroup_tiled(self) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.regroup_tiled(),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy> RegroupFlat for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] RegroupFlat,
{
    type Output = Tensor<A, <Layout<S, D> as RegroupFlat>::Output>;

    fn regroup_flat(self) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.regroup_flat(),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy, B> LogicalDivide<B> for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] LogicalDivide<B>,
{
    type Output = Tensor<A, <Layout<S, D> as LogicalDivide<B>>::Output>;

    fn logical_divide(self, b: B) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.logical_divide(b),
        }
    }
}

const impl<A: Copy, S: Copy, D: Copy, B, Path> LogicalDivideAt<B, Path> for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: [const] LogicalDivideAt<B, Path>,
{
    type Output = Tensor<A, <Layout<S, D> as LogicalDivideAt<B, Path>>::Output>;

    fn logical_divide_at(self, b: B) -> Self::Output {
        Tensor {
            accessor: self.accessor,
            layout: self.layout.logical_divide_at(b),
        }
    }
}

const impl<A: Copy, S: [const] Shape, D: Stride<S>> IntoGcdShape for Tensor<A, Layout<S, D>> {
    type Shape = S;

    fn into_gcd_shape(self) -> S {
        self.layout.shape
    }
}

const impl<A, S: [const] Shape, D: Stride<S>> IntoGcdShape for &Tensor<A, Layout<S, D>> {
    type Shape = S;

    fn into_gcd_shape(self) -> S {
        self.layout.shape
    }
}

// ------------------------------------------------------------------
// Inherent Tensor indexing and algebra methods
// ------------------------------------------------------------------

impl<A, L> Tensor<A, L> {
    /// Reads the element at complete coordinate `coord`, or returns the sub-[`Tensor`]
    /// over the modes marked with `..` in `coord`.
    pub const fn at<C>(&self, coord: C) -> <Self as TensorIndex<C>>::Output
    where
        Self: [const] TensorIndex<C>,
    {
        self.tensor_at(coord)
    }

    /// Writes `value` at complete coordinate `coord`.
    ///
    /// Incomplete coordinates containing `..` and read-only accessors are rejected at compile time.
    pub const fn set<C>(&mut self, coord: C, value: <Self as TensorSet<C>>::Item)
    where
        Self: [const] TensorSet<C>,
    {
        self.tensor_set(coord, value);
    }

    /// Reads or exclusively slices `self` at `coord` by borrowing the tensor mutably.
    ///
    /// Exclusive accessors such as [`SliceMutAccessor`] use this path so a child view keeps
    /// the parent borrowed. Shared `Copy` accessors continue to use [`at`](Self::at).
    /// Empty exclusive slices keep the parent offset. Exclusive subviews shift by a flattened
    /// [`int`] offset, so custom accessors must implement [`AccessorOffsetMut`] for [`int`].
    pub fn at_mut<C>(&mut self, coord: C) -> <Self as TensorIndexMut<C>>::Output<'_>
    where
        Self: TensorIndexMut<C>,
    {
        self.tensor_at_mut(coord)
    }

    /// Reads or exclusively slices `self` at `coord` by consuming the tensor.
    ///
    /// Empty exclusive slices keep the parent offset. Exclusive subviews shift by a flattened
    /// [`int`] offset, so custom accessors must implement [`AccessorOffsetInto`] for [`int`].
    pub fn into_at<C>(self, coord: C) -> <Self as TensorIndexInto<C>>::Output
    where
        Self: TensorIndexInto<C>,
    {
        self.tensor_into_at(coord)
    }

    /// Coalesces the tensor's layout while keeping its accessor unchanged.
    pub const fn coalesce(self) -> <Self as CoalesceTarget<false>>::Output
    where
        Self: [const] CoalesceTarget<false>,
    {
        self.coalesce_target()
    }

    /// Coalesces the tensor's layout over its extended domain while keeping its accessor unchanged.
    pub const fn coalesce_extended(self) -> <Self as CoalesceTarget<true>>::Output
    where
        Self: [const] CoalesceTarget<true>,
    {
        self.coalesce_target()
    }

    /// Coalesces the tensor's layout mode-by-mode according to profile `P` (dropping
    /// trailing unit modes inside each `LeafProfile` subtree).
    pub const fn coalesce_with_profile<P>(self) -> <Self as CoalesceProfile<P>>::Output
    where
        Self: [const] CoalesceProfile<P>,
    {
        CoalesceProfile::<P>::coalesce_with_profile(self)
    }

    /// Profile-guided extended-domain coalescing (`coalesce_z`) of the tensor's layout.
    pub const fn coalesce_z<P>(self) -> <Self as CoalesceExtended<P>>::Output
    where
        Self: [const] CoalesceExtended<P>,
    {
        CoalesceExtended::<P>::coalesce_z(self)
    }

    /// Composes the tensor's layout with `b` while keeping its accessor unchanged.
    pub const fn composition<B>(self, b: B) -> <Self as Composition<B>>::Output
    where
        Self: [const] Composition<B>,
    {
        Composition::composition(self, b)
    }

    /// Composes the tensor's layout mode by mode with tuple tile `tile`, keeping `..` modes.
    pub const fn compose_tile<T>(self, tile: T) -> <Self as ComposeTile<T>>::Output
    where
        Self: [const] ComposeTile<T>,
    {
        ComposeTile::compose_tile(self, tile)
    }

    /// Logically divides the tensor's layout by `b` while keeping its accessor unchanged.
    pub const fn logical_divide<B>(self, b: B) -> <Self as LogicalDivide<B>>::Output
    where
        Self: [const] LogicalDivide<B>,
    {
        LogicalDivide::logical_divide(self, b)
    }

    /// Logically divides only the sub-mode at `Path` (`mode![...]`) by `b`.
    pub const fn logical_divide_at<Path, B>(
        self,
        b: B,
    ) -> <Self as LogicalDivideAt<B, Path>>::Output
    where
        Self: [const] LogicalDivideAt<B, Path>,
    {
        LogicalDivideAt::logical_divide_at(self, b)
    }

    /// Promotes `b` via [`tiler_to_layout`](crate::layout::tiler_to_layout) and divides the
    /// tensor into `(Tile, Grid)` modes while keeping its accessor unchanged.
    pub const fn zipped_divide<B>(self, b: B) -> <Self as ZippedDivide<B>>::Output
    where
        Self: [const] ZippedDivide<B>,
    {
        ZippedDivide::zipped_divide(self, b)
    }

    /// Divides the tensor into `(Tile, Rest_0, ...)` while keeping its accessor unchanged.
    pub const fn tiled_divide<B>(self, b: B) -> <Self as TiledDivide<B>>::Output
    where
        Self: [const] TiledDivide<B>,
    {
        TiledDivide::tiled_divide(self, b)
    }

    /// Divides the tensor into `(Tile_0, ..., Rest_0, ...)` while keeping its accessor unchanged.
    pub const fn flat_divide<B>(self, b: B) -> <Self as FlatDivide<B>>::Output
    where
        Self: [const] FlatDivide<B>,
    {
        FlatDivide::flat_divide(self, b)
    }

    /// Promotes `b` and zipped-divides only the sub-mode at `Path` (`mode![...]`).
    pub const fn zipped_divide_at<Path, B>(self, b: B) -> <Self as ZippedDivideAt<B, Path>>::Output
    where
        Self: [const] ZippedDivideAt<B, Path>,
    {
        ZippedDivideAt::zipped_divide_at(self, b)
    }
}

impl<A, S, D> Tensor<A, Layout<S, D>> {
    /// Moves the tensor's origin to complete coordinate `coord`, keeping `self.layout` unchanged
    /// (CuTe `domain_offset`).
    pub const fn domain_offset<C>(self, coord: C) -> DomainOffsetOutput<A, S, D, C>
    where
        S: [const] Shape,
        D: [const] Stride<S>,
        Layout<S, D>: [const] OffsetAndSlice<C, SlicedShape = Nil, SlicedStride = Nil>,
        A: Copy + [const] AccessorOffset<<Layout<S, D> as OffsetAndSlice<C>>::Offset>,
    {
        domain_offset(self, coord)
    }

    /// 64-bit counterpart of [`Tensor::domain_offset`].
    ///
    /// Requires a complete coordinate `coord` (coordinates containing `..` fail at compile time).
    ///
    /// ```compile_fail,E0271
    /// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
    /// # #![allow(incomplete_features)]
    /// use noodte::tensor::{domain_offset64, make_tensor64};
    /// use noodte::{int_tuple, tuple};
    ///
    /// let data = [0i32; 12];
    /// let t = make_tensor64(&data, int_tuple![3i32, 4i32]);
    /// let _ = t.domain_offset64(tuple![1i32, ..]);
    /// ```
    pub const fn domain_offset64<C>(self, coord: C) -> Tensor<A::Output, Layout<S, D>>
    where
        A: Copy,
        S: [const] Shape,
        D: [const] Stride<S>,
        C: Copy
            + [const] crate::shape::IndexToCoord<S>
            + [const] SliceBy<S, Output = Nil>
            + [const] SliceBy<D, Output = Nil>,
        <C as crate::shape::IndexToCoord<S>>::Output: [const] crate::stride::InnerProduct64<D>,
        A: [const] AccessorOffset<int64>,
    {
        domain_offset64(self, coord)
    }

    /// Returns the tile of `self` at `coord` (forwarding to [`local_tile`]).
    pub const fn local_tile<B, C, TS, TD>(self, tiler: B, coord: C) -> LocalTileOutput<A, TS, TD, C>
    where
        A: Copy,
        S: Shape,
        D: Stride<S>,
        Self: [const] ZippedDivide<B, Output = Tensor<A, Layout<TS, TD>>>,
        TS: Shape + [const] Wrap,
        TD: Stride<TS>,
        TS::Wrapped: [const] Get<1>,
        C: Item + WeaklyCongruent<GetOutput<TS::Wrapped, 1>>,
        Tensor<A, Layout<TS, TD>>: [const] TensorIndex<LocalTileCoord<C>>,
    {
        local_tile(self, tiler, coord)
    }

    /// CuTe `inner_partition(self, tiler, coord)`: selects tile `coord` with unpacked tile modes
    /// and `..`-padded trailing rest modes.
    pub const fn inner_partition<B, C, TS, TD>(
        self,
        tiler: B,
        coord: C,
    ) -> InnerPartitionOutput<A, TS, TD, C>
    where
        A: Copy,
        S: Shape,
        D: Stride<S>,
        Self: [const] ZippedDivide<B, Output = Tensor<A, Layout<TS, TD>>>,
        TS: Shape + [const] InnerCoord<C>,
        TD: Stride<TS>,
        Tensor<A, Layout<TS, TD>>: [const] TensorIndex<<TS as InnerCoord<C>>::Output>,
    {
        inner_partition(self, tiler, coord)
    }

    /// CuTe `outer_partition(self, tiler, coord)`: selects element `coord` of every tile with
    /// unpacked rest modes.
    pub const fn outer_partition<B, C, TS, TD>(
        self,
        tiler: B,
        coord: C,
    ) -> OuterPartitionOutput<A, TS, TD, C>
    where
        A: Copy,
        S: Shape,
        D: Stride<S>,
        Self: [const] ZippedDivide<B, Output = Tensor<A, Layout<TS, TD>>>,
        TS: Shape + [const] OuterCoord<C>,
        TD: Stride<TS>,
        Tensor<A, Layout<TS, TD>>: [const] TensorIndex<<TS as OuterCoord<C>>::Output>,
    {
        outer_partition(self, tiler, coord)
    }

    /// CuTe `local_tile(self, tiler, coord, proj)`: dices `tiler` and `coord` with `proj`, then
    /// delegates to [`inner_partition`].
    pub const fn local_tile_proj<B, C, P, TS, TD>(
        self,
        tiler: B,
        coord: C,
        proj: P,
    ) -> InnerPartitionOutput<A, TS, TD, <P as DiceBy<C>>::Output>
    where
        A: Copy,
        S: Shape,
        D: Stride<S>,
        B: [const] Item,
        C: [const] Item,
        P: [const] DiceBy<B> + [const] DiceBy<C>,
        Self: [const] ZippedDivide<<P as DiceBy<B>>::Output, Output = Tensor<A, Layout<TS, TD>>>,
        TS: Shape + [const] InnerCoord<<P as DiceBy<C>>::Output>,
        TD: Stride<TS>,
        Tensor<A, Layout<TS, TD>>:
            [const] TensorIndex<<TS as InnerCoord<<P as DiceBy<C>>::Output>>::Output>,
    {
        local_tile_proj(self, tiler, coord, proj)
    }

    /// CuTe `local_partition(self, thr_layout, index)`: returns the strided share of thread `index`.
    pub const fn local_partition<LS, LD, X, TS, TD>(
        self,
        thr_layout: &Layout<LS, LD>,
        index: X,
    ) -> LocalPartitionOutput<A, LS, LD, X, TS, TD>
    where
        A: Copy,
        S: Shape,
        D: Stride<S>,
        LS: Shape + [const] ProductEach,
        LD: Stride<LS>,
        Layout<LS, LD>: [const] GetFlatCoord<X>,
        Self: [const] ZippedDivide<<LS as ProductEach>::Output, Output = Tensor<A, Layout<TS, TD>>>,
        TS: Shape + [const] OuterCoord<<Layout<LS, LD> as GetFlatCoord<X>>::Output>,
        TD: Stride<TS>,
        Tensor<A, Layout<TS, TD>>: [const] TensorIndex<
            <TS as OuterCoord<<Layout<LS, LD> as GetFlatCoord<X>>::Output>>::Output,
        >,
    {
        local_partition(self, thr_layout, index)
    }

    /// CuTe `local_partition(self, thr_layout, index, proj)`: dices `thr_layout` with `proj`, then
    /// delegates to [`local_partition`].
    pub const fn local_partition_proj<LS, LD, X, P, TS, TD>(
        self,
        thr_layout: &Layout<LS, LD>,
        index: X,
        proj: P,
    ) -> LocalPartitionOutput<A, <P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output, X, TS, TD>
    where
        A: Copy,
        S: Shape,
        D: Stride<S>,
        LS: [const] Item,
        LD: [const] Item,
        P: [const] DiceBy<LS> + [const] DiceBy<LD>,
        <P as DiceBy<LS>>::Output: Shape + [const] ProductEach,
        <P as DiceBy<LD>>::Output: Stride<<P as DiceBy<LS>>::Output>,
        Layout<<P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output>: [const] GetFlatCoord<X>,
        Self: [const] ZippedDivide<
                <<P as DiceBy<LS>>::Output as ProductEach>::Output,
                Output = Tensor<A, Layout<TS, TD>>,
            >,
        TS: Shape
            + [const] OuterCoord<
                <Layout<<P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output> as GetFlatCoord<X>>::Output,
            >,
        TD: Stride<TS>,
        Tensor<A, Layout<TS, TD>>: [const] TensorIndex<
                <TS as OuterCoord<
                    <Layout<<P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output> as GetFlatCoord<X>>::Output,
                >>::Output,
            >,
{
        local_partition_proj(self, thr_layout, index, proj)
    }
}

// ------------------------------------------------------------------
// domain_offset
// ------------------------------------------------------------------

/// Resulting shifted [`Tensor`] type of [`domain_offset`].
pub type DomainOffsetOutput<A, S, D, C> = Tensor<
    <A as AccessorOffset<<Layout<S, D> as OffsetAndSlice<C>>::Offset>>::Output,
    Layout<S, D>,
>;

/// Shifts `tensor`'s accessor origin by `tensor.layout(coord)` while keeping `tensor.layout`
/// unchanged (CuTe `domain_offset`).
///
/// Requires a complete coordinate `coord` (coordinates containing `..` fail at compile time).
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::int_tuple;
/// use noodte::integer::Int;
/// use noodte::tensor::{domain_offset, make_tensor};
///
/// let data: [i32; 12] = core::array::from_fn(|i| i as i32);
/// let t = make_tensor(&data, int_tuple![Int::<3>, Int::<4>]);
/// let shifted = domain_offset(t, int_tuple![1i32, 1i32]);
/// assert_eq!(shifted.layout, t.layout);
/// assert_eq!(shifted(0i32, 0i32), 4);
/// assert_eq!(shifted(1i32, 2i32), 11);
/// ```
///
/// Partial slicing coordinates containing `..` fail at compile time:
///
/// ```compile_fail,E0271
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::integer::Int;
/// use noodte::tensor::{domain_offset, make_tensor};
/// use noodte::{int_tuple, tuple};
///
/// let data = [0i32; 12];
/// let t = make_tensor(&data, int_tuple![Int::<3>, Int::<4>]);
/// let _ = domain_offset(t, tuple![1i32, ..]);
/// ```
pub const fn domain_offset<A, S, D, C>(
    tensor: Tensor<A, Layout<S, D>>,
    coord: C,
) -> DomainOffsetOutput<A, S, D, C>
where
    S: [const] Shape,
    D: [const] Stride<S>,
    Layout<S, D>: [const] OffsetAndSlice<C, SlicedShape = Nil, SlicedStride = Nil>,
    A: Copy + [const] AccessorOffset<<Layout<S, D> as OffsetAndSlice<C>>::Offset>,
{
    let (offset, _) = tensor.layout.offset_and_slice(coord);
    Tensor {
        accessor: tensor.accessor.offset(offset),
        layout: tensor.layout,
    }
}

/// 64-bit origin shift. The layout is unchanged; the accessor is advanced by the
/// checked 64-bit offset of `coord`.
///
/// Requires a complete coordinate `coord` (coordinates containing `..` fail at compile time).
///
/// ```compile_fail,E0271
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::tensor::{domain_offset64, make_tensor64};
/// use noodte::{int_tuple, tuple};
///
/// let data = [0i32; 12];
/// let t = make_tensor64(&data, int_tuple![3i32, 4i32]);
/// let _ = domain_offset64(t, tuple![1i32, ..]);
/// ```
pub const fn domain_offset64<A, S, D, C>(
    tensor: Tensor<A, Layout<S, D>>,
    coord: C,
) -> Tensor<A::Output, Layout<S, D>>
where
    A: Copy,
    S: [const] Shape,
    D: [const] Stride<S>,
    C: Copy
        + [const] crate::shape::IndexToCoord<S>
        + [const] SliceBy<S, Output = Nil>
        + [const] SliceBy<D, Output = Nil>,
    <C as crate::shape::IndexToCoord<S>>::Output: [const] crate::stride::InnerProduct64<D>,
    A: [const] AccessorOffset<int64>,
{
    let offset = tensor.layout.call64(coord);
    Tensor {
        accessor: tensor.accessor.offset(offset),
        layout: tensor.layout,
    }
}

// ------------------------------------------------------------------
// Partitioning: inner_partition, outer_partition, local_tile, local_tile_proj,
//               local_partition, local_partition_proj
// ------------------------------------------------------------------

/// Constructs the slicing coordinate `(.., coord)` (repeating `..` across `Tile` and
/// padding `coord` with trailing `..` to match `Rest`) for [`inner_partition`].
#[doc(hidden)]
pub const trait InnerCoord<C>: Copy {
    type Output: Copy;
    fn inner_coord(coord: C) -> Self::Output;
}

const impl<S0, S1, C> InnerCoord<C> for Til<S0, Til<S1, Nil>>
where
    S0: [const] RepeatModes<RangeFull>,
    S1: [const] Item,
    C: [const] PadCoord<S1>,
{
    type Output = Til<S0::Output, Til<C::Output, Nil>>;

    fn inner_coord(coord: C) -> Self::Output {
        Til(S0::repeat_modes(..), Til(coord.pad_coord(), Nil))
    }
}

/// Constructs the slicing coordinate `(coord, ..)` (padding `coord` with trailing `..`
/// to match `Tile` and repeating `..` across `Rest`) for [`outer_partition`].
#[doc(hidden)]
pub const trait OuterCoord<C>: Copy {
    type Output: Copy;
    fn outer_coord(coord: C) -> Self::Output;
}

const impl<S0, S1, C> OuterCoord<C> for Til<S0, Til<S1, Nil>>
where
    S0: [const] Item,
    S1: [const] RepeatModes<RangeFull>,
    C: [const] PadCoord<S0>,
{
    type Output = Til<C::Output, Til<S1::Output, Nil>>;

    fn outer_coord(coord: C) -> Self::Output {
        Til(coord.pad_coord(), Til(S1::repeat_modes(..), Nil))
    }
}

/// Output sub-[`Tensor`] type returned by [`inner_partition`] and [`local_tile_proj`].
pub type InnerPartitionOutput<A, TS, TD, C> =
    <Tensor<A, Layout<TS, TD>> as TensorIndex<<TS as InnerCoord<C>>::Output>>::Output;

/// Output sub-[`Tensor`] type returned by [`outer_partition`].
pub type OuterPartitionOutput<A, TS, TD, C> =
    <Tensor<A, Layout<TS, TD>> as TensorIndex<<TS as OuterCoord<C>>::Output>>::Output;

/// Output sub-[`Tensor`] type returned by [`local_partition`] and [`local_partition_proj`].
pub type LocalPartitionOutput<A, LS, LD, X, TS, TD> =
    OuterPartitionOutput<A, TS, TD, <Layout<LS, LD> as GetFlatCoord<X>>::Output>;

/// CuTe `inner_partition(tensor, tiler, coord)`: selects tile `coord` with unpacked tile modes.
///
/// Splits `tensor` via [`zipped_divide`](crate::algebra::zipped_divide) into `(Tile, Rest)`
/// and slices with `..` over every `Tile` mode and `coord` over `Rest` (a shorter tuple `coord` is
/// padded with trailing `..`):
/// - `Tile`'s top-level modes are unpacked directly into the output's leading modes;
/// - a scalar integer `coord` indexes the entire `Rest` mode colexicographically.
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::int_tuple;
/// use noodte::integer::Int;
/// use noodte::tensor::{inner_partition, make_tensor};
///
/// let data: [i32; 96] = core::array::from_fn(|i| i as i32);
/// let t = make_tensor(&data, int_tuple![12i32, 8i32]);
/// let tile = inner_partition(t, int_tuple![Int::<4>, Int::<2>], int_tuple![2i32, 3i32]);
/// assert_eq!(tile.shape(), int_tuple![Int::<4>, Int::<2>]);
/// assert_eq!(tile(1i32, 1i32), 9 + 7 * 12);
/// ```
pub const fn inner_partition<A, S, D, B, C, TS, TD>(
    tensor: Tensor<A, Layout<S, D>>,
    tiler: B,
    coord: C,
) -> InnerPartitionOutput<A, TS, TD, C>
where
    A: Copy,
    S: Shape,
    D: Stride<S>,
    Tensor<A, Layout<S, D>>: [const] ZippedDivide<B, Output = Tensor<A, Layout<TS, TD>>>,
    TS: Shape + [const] InnerCoord<C>,
    TD: Stride<TS>,
    Tensor<A, Layout<TS, TD>>: [const] TensorIndex<<TS as InnerCoord<C>>::Output>,
{
    let tiled = tensor.zipped_divide(tiler);
    tiled.at(<TS as InnerCoord<C>>::inner_coord(coord))
}

/// CuTe `outer_partition(tensor, tiler, coord)`: selects element `coord` of every tile with
/// unpacked rest modes.
///
/// Splits `tensor` via [`zipped_divide`](crate::algebra::zipped_divide) into `(Tile, Rest)`
/// and slices with `coord` over `Tile` (a shorter tuple `coord` is padded with trailing `..`) and
/// `..` over every `Rest` mode.
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::int_tuple;
/// use noodte::integer::Int;
/// use noodte::tensor::{make_tensor, outer_partition};
///
/// let data: [i32; 96] = core::array::from_fn(|i| i as i32);
/// let t = make_tensor(&data, int_tuple![12i32, 8i32]);
/// let spread = outer_partition(t, int_tuple![Int::<4>, Int::<2>], int_tuple![1i32, 1i32]);
/// assert_eq!(spread.shape(), int_tuple![3i32, 4i32]);
/// assert_eq!(spread(2i32, 3i32), 9 + 7 * 12);
/// ```
pub const fn outer_partition<A, S, D, B, C, TS, TD>(
    tensor: Tensor<A, Layout<S, D>>,
    tiler: B,
    coord: C,
) -> OuterPartitionOutput<A, TS, TD, C>
where
    A: Copy,
    S: Shape,
    D: Stride<S>,
    Tensor<A, Layout<S, D>>: [const] ZippedDivide<B, Output = Tensor<A, Layout<TS, TD>>>,
    TS: Shape + [const] OuterCoord<C>,
    TD: Stride<TS>,
    Tensor<A, Layout<TS, TD>>: [const] TensorIndex<<TS as OuterCoord<C>>::Output>,
{
    let tiled = tensor.zipped_divide(tiler);
    tiled.at(<TS as OuterCoord<C>>::outer_coord(coord))
}

/// CuTe `local_tile(tensor, tiler, coord, proj)`: projects `tiler` and `coord` with
/// [`dice_by`] (`..` drops a mode, any non-wildcard keeps it) and delegates to [`inner_partition`].
///
/// Allows a single `(BLK_M, BLK_N, BLK_K)` tiler and `(bx, by, ..)` block coordinate to serve
/// `A`, `B`, and `C` tensors uniformly.
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::integer::Int;
/// use noodte::tensor::{local_tile_proj, make_tensor};
/// use noodte::{int_tuple, tuple};
///
/// let a_data = [0f32; 64 * 32];
/// let a = make_tensor(&a_data, int_tuple![64i32, 32i32]);
/// let cta_tiler = int_tuple![Int::<16>, Int::<32>, Int::<8>];
/// let cta_coord = tuple![1i32, 0i32, ..];
/// let g_a = local_tile_proj(a, cta_tiler, cta_coord, tuple![Int::<1>, .., Int::<1>]);
/// assert_eq!(g_a.shape(), int_tuple![Int::<16>, Int::<8>, 4i32]);
/// ```
pub const fn local_tile_proj<A, S, D, B, C, P, TS, TD>(
    tensor: Tensor<A, Layout<S, D>>,
    tiler: B,
    coord: C,
    proj: P,
) -> InnerPartitionOutput<A, TS, TD, <P as DiceBy<C>>::Output>
where
    A: Copy,
    S: Shape,
    D: Stride<S>,
    B: [const] Item,
    C: [const] Item,
    P: [const] DiceBy<B> + [const] DiceBy<C>,
    Tensor<A, Layout<S, D>>:
        [const] ZippedDivide<<P as DiceBy<B>>::Output, Output = Tensor<A, Layout<TS, TD>>>,
    TS: Shape + [const] InnerCoord<<P as DiceBy<C>>::Output>,
    TD: Stride<TS>,
    Tensor<A, Layout<TS, TD>>:
        [const] TensorIndex<<TS as InnerCoord<<P as DiceBy<C>>::Output>>::Output>,
{
    inner_partition(tensor, dice_by(&proj, &tiler), dice_by(&proj, &coord))
}

/// CuTe `local_partition(tensor, thr_layout, index)`: returns the strided elements owned by
/// thread `index`.
///
/// Divides `tensor` by `product_each(&thr_layout.shape)` and slices the tile mode at
/// `thr_layout.get_flat_coord(index)` via [`outer_partition`].
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodte::int_tuple;
/// use noodte::integer::Int;
/// use noodte::layout::Layout;
/// use noodte::tensor::{local_partition, make_tensor};
///
/// let data: [i32; 16 * 8] = core::array::from_fn(|i| i as i32);
/// let tile = make_tensor(&data, int_tuple![Int::<16>, Int::<8>]);
/// let threads = Layout::from_shape(int_tuple![Int::<4>, Int::<2>]);
/// let mine = local_partition(tile, &threads, 5i32);
/// assert_eq!(mine.shape(), int_tuple![Int::<4>, Int::<4>]);
/// assert_eq!(mine(2i32, 3i32), 9 + 7 * 16);
/// ```
pub const fn local_partition<A, S, D, LS, LD, X, TS, TD>(
    tensor: Tensor<A, Layout<S, D>>,
    thr_layout: &Layout<LS, LD>,
    index: X,
) -> LocalPartitionOutput<A, LS, LD, X, TS, TD>
where
    A: Copy,
    S: Shape,
    D: Stride<S>,
    LS: Shape + [const] ProductEach,
    LD: Stride<LS>,
    Layout<LS, LD>: [const] GetFlatCoord<X>,
    Tensor<A, Layout<S, D>>:
        [const] ZippedDivide<<LS as ProductEach>::Output, Output = Tensor<A, Layout<TS, TD>>>,
    TS: Shape + [const] OuterCoord<<Layout<LS, LD> as GetFlatCoord<X>>::Output>,
    TD: Stride<TS>,
    Tensor<A, Layout<TS, TD>>: [const] TensorIndex<
        <TS as OuterCoord<<Layout<LS, LD> as GetFlatCoord<X>>::Output>>::Output,
    >,
{
    outer_partition(
        tensor,
        product_each(&thr_layout.shape),
        thr_layout.get_flat_coord(index),
    )
}

/// CuTe `local_partition(tensor, thr_layout, index, proj)`: projects `thr_layout` with
/// [`Layout::dice`] and delegates to [`local_partition`].
pub const fn local_partition_proj<A, S, D, LS, LD, X, P, TS, TD>(
    tensor: Tensor<A, Layout<S, D>>,
    thr_layout: &Layout<LS, LD>,
    index: X,
    proj: P,
) -> LocalPartitionOutput<A, <P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output, X, TS, TD>
where
    A: Copy,
    S: Shape,
    D: Stride<S>,
    LS: [const] Item,
    LD: [const] Item,
    P: [const] DiceBy<LS> + [const] DiceBy<LD>,
    <P as DiceBy<LS>>::Output: Shape + [const] ProductEach,
    <P as DiceBy<LD>>::Output: Stride<<P as DiceBy<LS>>::Output>,
    Layout<<P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output>: [const] GetFlatCoord<X>,
    Tensor<A, Layout<S, D>>: [const] ZippedDivide<
            <<P as DiceBy<LS>>::Output as ProductEach>::Output,
            Output = Tensor<A, Layout<TS, TD>>,
        >,
    TS: Shape
        + [const] OuterCoord<
            <Layout<<P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output> as GetFlatCoord<X>>::Output,
        >,
    TD: Stride<TS>,
    Tensor<A, Layout<TS, TD>>: [const] TensorIndex<
            <TS as OuterCoord<
                <Layout<<P as DiceBy<LS>>::Output, <P as DiceBy<LD>>::Output> as GetFlatCoord<X>>::Output,
            >>::Output,
        >,
{
    local_partition(tensor, &thr_layout.dice(&proj), index)
}

/// Slicing coordinate `(.., coord)` used internally by [`local_tile`].
#[doc(hidden)]
pub type LocalTileCoord<C> = Til<RangeFull, Til<C, Nil>>;

/// Output sub-[`Tensor`] type returned by [`local_tile`].
pub type LocalTileOutput<A, TS, TD, C> =
    <Tensor<A, Layout<TS, TD>> as TensorIndex<LocalTileCoord<C>>>::Output;

/// Returns the tile of `tensor` at `coord` in the grid of `tiler`-shaped tiles.
///
/// Splits `tensor` via [`zipped_divide`](crate::algebra::zipped_divide) into `(Tile, Grid)`
/// and slices `Grid` with `coord` (`tiled.at(tuple!(.., coord))`), so mode 0 of the
/// result is `Tile` followed by any grid modes marked `..` in `coord`.
///
/// # Compile-Time Checks
///
/// - `tensor` must be a [`Tensor`] (passing a [`Layout`] fails to type-check).
/// - `coord` must be [`WeaklyCongruent`] with `Grid` (mode 1 of `zipped_divide(tensor, tiler)`).
///
/// # Examples
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl, const_ops, const_cmp)]
/// # #![allow(incomplete_features)]
/// use noodte::basis::as_tuple;
/// use noodte::integer::Int;
/// use noodte::tensor::{identity_tensor, local_tile};
/// use noodte::{int_tuple, tuple};
///
/// let id = identity_tensor(int_tuple![Int::<8>, Int::<12>]);
/// let tile = local_tile(id, int_tuple![Int::<4>, Int::<6>], int_tuple![1i32, 1i32]);
/// assert_eq!(tile.shape(), int_tuple![(Int::<4>, Int::<6>)]);
/// assert_eq!(as_tuple(tile.at(tuple!((3i32, 5i32)))), int_tuple![7i32, 11i32]);
/// ```
pub const fn local_tile<A, S, D, B, C, TS, TD>(
    tensor: Tensor<A, Layout<S, D>>,
    tiler: B,
    coord: C,
) -> LocalTileOutput<A, TS, TD, C>
where
    A: Copy,
    S: Shape,
    D: Stride<S>,
    Tensor<A, Layout<S, D>>: [const] ZippedDivide<B, Output = Tensor<A, Layout<TS, TD>>>,
    TS: Shape + [const] Wrap,
    TD: Stride<TS>,
    TS::Wrapped: [const] Get<1>,
    C: Item + WeaklyCongruent<GetOutput<TS::Wrapped, 1>>,
    Tensor<A, Layout<TS, TD>>: [const] TensorIndex<LocalTileCoord<C>>,
{
    let tiled = tensor.zipped_divide(tiler);
    tiled.at(Til(.., Til(coord, Nil)))
}

// ------------------------------------------------------------------
// Bounds-checked access for integer layouts
// ------------------------------------------------------------------

type SlicedLayout<S, D, C> = Layout<<C as SliceBy<S>>::Output, <C as SliceBy<D>>::Output>;
type SlicedTensor<A, S, D, C> = Tensor<<A as AccessorOffset<int>>::Output, SlicedLayout<S, D, C>>;
type SlicedTensor64<A, S, D, C> =
    Tensor<<A as AccessorOffset<int64>>::Output, SlicedLayout<S, D, C>>;

#[inline(always)]
#[track_caller]
fn require_in_bounds<T>(value: Option<T>) -> T {
    match value {
        Some(value) => value,
        None => panic!("coordinate is outside the layout domain"),
    }
}

impl<A, S, D> Tensor<A, Layout<S, D>>
where
    S: Shape,
    D: Stride<S>,
{
    /// Checks every reachable signed offset and returns the tensor.
    ///
    /// Panics if a shape extent is negative or a reachable offset does not fit in `int`.
    /// The backing storage must still follow the accessor's own contract.
    pub const fn validate_layout(self) -> Self
    where
        A: AccessorBase,
        S: [const] LinearBounds<D>,
    {
        let _ = self.layout.linear_bounds();
        self
    }

    /// Checks every reachable signed offset with the opt-in 64-bit path.
    pub const fn validate_layout64(self) -> Self
    where
        A: AccessorBase,
        S: [const] LinearBounds64<D>,
    {
        let _ = self.layout.linear_bounds64();
        self
    }

    /// Reads the element at a complete coordinate, or returns `None` if it is out of bounds.
    ///
    /// Shape and offset arithmetic are checked. The accessor handles backing storage bounds.
    #[inline(always)]
    pub fn try_get<C>(&self, coord: C) -> Option<A::Item>
    where
        A: Accessor<int>,
        C: IntegerCoordinate + InBounds<S> + IntegerOffset<D>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return None;
        }
        Some(self.accessor.load(coord.integer_offset(self.layout.stride)))
    }

    /// Reads the element at a complete coordinate, panicking if it is out of bounds.
    #[inline(always)]
    #[track_caller]
    pub fn get_in_bounds<C>(&self, coord: C) -> A::Item
    where
        A: Accessor<int>,
        C: IntegerCoordinate + InBounds<S> + IntegerOffset<D>,
    {
        require_in_bounds(self.try_get(coord))
    }

    /// Writes at a complete coordinate, returning whether it was in bounds.
    #[inline(always)]
    pub fn try_set<C>(&mut self, coord: C, value: A::Item) -> bool
    where
        A: MutableAccessor<int>,
        C: IntegerCoordinate + InBounds<S> + IntegerOffset<D>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return false;
        }
        self.accessor
            .store(coord.integer_offset(self.layout.stride), value);
        true
    }

    /// Writes at a complete coordinate, panicking if it is out of bounds.
    #[inline(always)]
    #[track_caller]
    pub fn set_in_bounds<C>(&mut self, coord: C, value: A::Item)
    where
        A: MutableAccessor<int>,
        C: IntegerCoordinate + InBounds<S> + IntegerOffset<D>,
    {
        assert!(
            self.try_set(coord, value),
            "coordinate is outside the layout domain"
        );
    }

    /// Slices at `coord` if each fixed coordinate is in bounds, retaining the `..` axes.
    /// A slice with an empty domain keeps the accessor's original offset.
    #[inline(always)]
    pub fn try_slice<C>(&self, coord: C) -> Option<SlicedTensor<A, S, D, C>>
    where
        A: AccessorOffset<int>,
        C: InBounds<S> + IntegerOffset<D> + SliceBy<S> + SliceBy<D>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return None;
        }
        let shape = slice_by(&coord, &self.layout.shape);
        let stride = slice_by(&coord, &self.layout.stride);
        let offset = if shape.has_zero() {
            0
        } else {
            coord.integer_offset(self.layout.stride)
        };
        Some(Tensor::new(
            self.accessor.offset(offset),
            Layout::new(shape, stride),
        ))
    }

    /// Slices at `coord`, panicking if a fixed coordinate is out of bounds.
    #[inline(always)]
    #[track_caller]
    pub fn slice_in_bounds<C>(&self, coord: C) -> SlicedTensor<A, S, D, C>
    where
        A: AccessorOffset<int>,
        C: InBounds<S> + IntegerOffset<D> + SliceBy<S> + SliceBy<D>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        require_in_bounds(self.try_slice(coord))
    }

    /// 64-bit counterpart of [`Tensor::try_slice`].
    ///
    /// Coordinate-stride products and accessor offsets are computed in [`int64`].
    #[inline(always)]
    pub fn try_slice64<C>(&self, coord: C) -> Option<SlicedTensor64<A, S, D, C>>
    where
        A: AccessorOffset<int64>,
        C: InBounds<S> + IntegerOffset64<D> + SliceBy<S> + SliceBy<D>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return None;
        }
        let shape = slice_by(&coord, &self.layout.shape);
        let stride = slice_by(&coord, &self.layout.stride);
        let offset = if shape.has_zero() {
            0
        } else {
            coord.integer_offset64(self.layout.stride)
        };
        Some(Tensor::new(
            self.accessor.offset(offset),
            Layout::new(shape, stride),
        ))
    }

    /// 64-bit counterpart of [`Tensor::slice_in_bounds`].
    #[inline(always)]
    #[track_caller]
    pub fn slice_in_bounds64<C>(&self, coord: C) -> SlicedTensor64<A, S, D, C>
    where
        A: AccessorOffset<int64>,
        C: InBounds<S> + IntegerOffset64<D> + SliceBy<S> + SliceBy<D>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        require_in_bounds(self.try_slice64(coord))
    }

    /// 64-bit counterpart of [`Tensor::try_get`].
    #[inline(always)]
    pub fn try_get64<C>(&self, coord: C) -> Option<A::Item>
    where
        A: Accessor<int64>,
        C: IntegerCoordinate + InBounds<S> + IntegerOffset64<D>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return None;
        }
        Some(
            self.accessor
                .load(coord.integer_offset64(self.layout.stride)),
        )
    }
}

type SlicedMutTensor<'short, T, S, D, C> =
    Tensor<SliceMutAccessor<'short, T>, SlicedLayout<S, D, C>>;

impl<'a, T, S, D> Tensor<SliceMutAccessor<'a, T>, Layout<S, D>>
where
    S: Shape,
    D: Stride<S>,
{
    /// Exclusively slices at `coord` if each fixed coordinate is in bounds.
    ///
    /// The child reborrows `self`, so the parent stays mutably borrowed while the child lives.
    /// A slice with an empty domain keeps the accessor's original offset.
    #[inline(always)]
    pub fn try_slice_mut<'short, C>(
        &'short mut self,
        coord: C,
    ) -> Option<SlicedMutTensor<'short, T, S, D, C>>
    where
        C: InBounds<S>
            + SliceBy<S>
            + SliceBy<D>
            + ExclusiveProduct<D, { EMPTY_SLICE::<S, C> }, Offset: Integer>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return None;
        }
        let shape = slice_by(&coord, &self.layout.shape);
        let stride = slice_by(&coord, &self.layout.stride);
        let offset = if shape.has_zero() {
            0
        } else {
            coord.exclusive_product(self.layout.stride).value()
        };
        Some(Tensor::new(
            self.accessor.offset_mut(offset),
            Layout::new(shape, stride),
        ))
    }

    /// Exclusively slices at `coord`, panicking if a fixed coordinate is out of bounds.
    #[inline(always)]
    #[track_caller]
    pub fn slice_in_bounds_mut<'short, C>(
        &'short mut self,
        coord: C,
    ) -> SlicedMutTensor<'short, T, S, D, C>
    where
        C: InBounds<S>
            + SliceBy<S>
            + SliceBy<D>
            + ExclusiveProduct<D, { EMPTY_SLICE::<S, C> }, Offset: Integer>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        require_in_bounds(self.try_slice_mut(coord))
    }

    /// Consumes `self` and exclusively slices at `coord` if each fixed coordinate is in bounds.
    #[inline(always)]
    pub fn try_into_slice<C>(
        self,
        coord: C,
    ) -> Option<Tensor<SliceMutAccessor<'a, T>, SlicedLayout<S, D, C>>>
    where
        C: InBounds<S>
            + SliceBy<S>
            + SliceBy<D>
            + ExclusiveProduct<D, { EMPTY_SLICE::<S, C> }, Offset: Integer>,
        <C as SliceBy<S>>::Output: Shape,
        <C as SliceBy<D>>::Output: Stride<<C as SliceBy<S>>::Output>,
    {
        if !coord.in_bounds(&self.layout.shape) {
            return None;
        }
        let shape = slice_by(&coord, &self.layout.shape);
        let stride = slice_by(&coord, &self.layout.stride);
        let offset = if shape.has_zero() {
            0
        } else {
            coord.exclusive_product(self.layout.stride).value()
        };
        Some(Tensor::new(
            self.accessor.offset_into(offset),
            Layout::new(shape, stride),
        ))
    }

    /// Borrows the exact contiguous mutable range covering this view.
    ///
    /// Succeeds only when the layout maps its domain bijectively onto `[0, size)`, so the
    /// returned slice starts at the effective offset, has length `size`, and contains only
    /// elements of this view. Empty views return an empty slice at the preserved offset.
    /// Panics if the view is not dense and contiguous, or if the range is outside backing
    /// storage.
    #[inline(always)]
    #[track_caller]
    pub fn contiguous_slice_mut(&mut self) -> &mut [T]
    where
        S: LinearBounds<D> + Flatten,
        D: Flatten,
        S::Output: DenseIntegerModes<D::Output>,
    {
        let len = self.layout.size();
        if len == 0 {
            return self.accessor.contiguous_range_mut(0);
        }
        assert!(
            layout_maps_densely_from_zero(&self.layout),
            "tensor view is not a dense contiguous range starting at its effective offset"
        );
        self.accessor.contiguous_range_mut(len)
    }
}

/// Integer shape/stride modes that can be checked for a dense `[0, size)` image.
#[doc(hidden)]
pub trait DenseIntegerModes<D> {
    /// Number of modes whose extent is greater than 1.
    fn nonunit_mode_count(&self, stride: &D) -> int;

    /// `(match_count, matched_extent)` for non-unit modes whose stride equals `target`.
    fn stride_match(&self, stride: &D, target: int) -> (int, int);
}

impl DenseIntegerModes<Nil> for Nil {
    fn nonunit_mode_count(&self, _: &Nil) -> int {
        0
    }

    fn stride_match(&self, _: &Nil, _: int) -> (int, int) {
        (0, 0)
    }
}

impl<S, D> DenseIntegerModes<D> for S
where
    S: ShapeScalar,
    D: Integer,
{
    fn nonunit_mode_count(&self, _: &D) -> int {
        if self.size() > 1 { 1 } else { 0 }
    }

    fn stride_match(&self, stride: &D, target: int) -> (int, int) {
        if self.size() > 1 && stride.value() == target {
            (1, self.size())
        } else {
            (0, 0)
        }
    }
}

impl<SH, ST, DH, DT> DenseIntegerModes<Til<DH, DT>> for Til<SH, ST>
where
    SH: Shape + DenseIntegerModes<DH>,
    ST: Shape + DenseIntegerModes<DT>,
    DH: Stride<SH>,
    DT: Stride<ST>,
{
    fn nonunit_mode_count(&self, stride: &Til<DH, DT>) -> int {
        add(
            self.0.nonunit_mode_count(&stride.0),
            self.1.nonunit_mode_count(&stride.1),
        )
    }

    fn stride_match(&self, stride: &Til<DH, DT>, target: int) -> (int, int) {
        let (left_count, left_size) = self.0.stride_match(&stride.0, target);
        let (right_count, right_size) = self.1.stride_match(&stride.1, target);
        let count = add(left_count, right_count);
        let size = if right_count > 0 {
            right_size
        } else {
            left_size
        };
        (count, size)
    }
}

/// Returns `true` iff `layout` maps its domain bijectively onto `[0, size)`.
fn layout_maps_densely_from_zero<S, D>(layout: &Layout<S, D>) -> bool
where
    S: Shape + LinearBounds<D> + Flatten,
    D: Stride<S> + Flatten,
    S::Output: DenseIntegerModes<D::Output>,
{
    let size = layout.size();
    if size == 0 {
        return true;
    }
    let Some((min_off, max_off)) = layout.linear_bounds() else {
        return false;
    };
    if min_off != 0 || max_off != size - 1 {
        return false;
    }

    let flat = layout.flatten();
    let mut remaining = flat.shape.nonunit_mode_count(&flat.stride);
    let mut expected = 1;
    while remaining > 0 {
        let (count, mode_size) = flat.shape.stride_match(&flat.stride, expected);
        if count != 1 {
            return false;
        }
        expected = mul(expected, mode_size);
        remaining -= 1;
    }
    expected == size
}
