#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl
)]
#![allow(incomplete_features)]

use noodte::algebra::logical_product;
use noodte::integer::Int;
use noodte::layout::Layout;
use noodte::tuple::Nil;

fn main() {
    let _ = logical_product(Nil, Layout::new(Int::<2>, Int::<1>));
}
