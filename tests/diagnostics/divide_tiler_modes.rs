#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl
)]
#![allow(incomplete_features)]

use noodte::algebra::logical_divide;
use noodte::int_tuple;
use noodte::integer::Int;
use noodte::layout::Layout;

fn main() {
    let _ = logical_divide(
        Layout::new(Int::<4>, Int::<1>),
        int_tuple![Int::<2>, Int::<2>],
    );
}
