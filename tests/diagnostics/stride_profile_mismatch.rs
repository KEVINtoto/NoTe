#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl
)]
#![allow(incomplete_features)]

use noodte::int_tuple;
use noodte::integer::Int;
use noodte::layout::Layout;

fn main() {
    let _ = Layout::new(int_tuple![Int::<2>, Int::<3>], Int::<1>);
}
