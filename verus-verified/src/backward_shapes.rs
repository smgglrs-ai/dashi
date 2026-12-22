//! Verus-verified backward-pass shape algebra -- unbounded proofs
//!
//! Round 2 of the deductive tier: the recorded round-1 gap ("the
//! backward-pass SHAPE ALGEBRA (matmul/attention adjoint extents) is
//! still Kani-only") closes here. Mirrors dashi-kernels/src/
//! {matmul,linear,embedding,glu,loss,attention,rmsnorm}.rs -- the
//! forward/backward kernels' EXTENT and INDEX arithmetic, modeled
//! exactly as the Rust sources compute it.
//!
//! What is proven, for ALL inputs (every m,k,n,t,d,vocab >= 1 -- NOT
//! the Kani-bounded instances):
//! - MATMUL: given a:[m,k], b:[k,n], d_out:[m,n], the backward's
//!   d_a:[m,k] / d_b:[k,n] extents are DETERMINED by the forward
//!   shapes: every index expression the loops compute is in bounds,
//!   every element of the extent is written (the row-major map
//!   (i,l) |-> i*k+l is SURJECTIVE), and no element is written twice
//!   (the map is INJECTIVE) -- the write set is exactly the extent.
//! - LINEAR: d_x:[k] / d_w:[m,k] extents with the same
//!   bounds/coverage/injectivity story (d_w is row-major (m,k),
//!   d_x is the input extent k).
//! - EMBEDDING: d_table:[vocab*d]; the scatter index ids[t]*d + e
//!   < vocab*d whenever ids[t] < vocab, for every t/e/vocab/d.
//! - RMSNORM: x,w,d_out,d_x,d_w share ONE extent n (the backward
//!   preserves the forward's extent), the dot-accumulation reads are
//!   in bounds, every index is written.
//! - SOFTMAX_CE / SILU_GLU: elementwise -- all buffers share one
//!   extent, target < n, every index read/written in bounds.
//! - ATTENTION: the causal index algebra for the generic STRIDED core
//!   (row_stride/offset -- the multi-head [t][n_heads][hd] layout):
//!   score indices i*row_stride+offset+e / j*row_stride+offset+e in
//!   bounds for j <= i < t; the backward's dP/dS/dQ/dK/dV index
//!   bounds; probs/dp/ds need exactly t slots; the single-head
//!   instantiation (extent == t*d) and the multi-head composition
//!   (every head's extent fits the [t][H][hd] buffer, for all h < H).
//!
//! Kani mirrors (bounded instances in dashi-kernels -- the lemmas here
//! cover the unbounded class):
//! matmul_forward_bounded_no_panic / matmul_backward_bounded_no_panic
//! (M=3,K=4,N=2), linear_backward_bounded_no_panic (M=3,K=4),
//! embedding_backward_bounded_no_panic (T=4,vocab=8,d=3),
//! rmsnorm_forward_backward_bounded_no_panic (N=8),
//! softmax_ce_backward_bounded_no_panic (N=8),
//! silu_glu_backward_bounded_no_panic (N=8),
//! attention_head_forward_backward_bounded_no_panic (T=3,D=2) and
//! attention_multi_head_forward_backward_bounded_no_panic
//! (T=2,H=2,D=2).
//!
//! Tier split (adamw.rs idiom): the FLOAT values are the proptest
//! tier's (finite-difference gradient gates); buffers are Seq<u32>
//! bit-pattern stand-ins where a buffer appears at all -- only the
//! index/extent arithmetic lives here, and those facts are
//! value-independent by construction. The RMSNorm/softmax/glu
//! elementwise MATH (s, dot, silu') is opaque here on purpose.
//!
//! Verus lessons (round 1) applied here: variable*variable
//! inequalities do NOT close under the default arithmetic -- each
//! gets an explicit `by (nonlinear_arith)` assert (which is
//! real-valid for the monotone products used here) or a vstd
//! mul/div_mod lemma chain; coverage needs
//! lemma_multiply_divide_lt + lemma_mod_division_less_than_divisor +
//! lemma_fundamental_div_mod (plus mul commutativity, which z3 does
//! not know on its own); injectivity rides
//! lemma_fundamental_div_mod_converse_div.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

// ============================================================================
// Shared row-major algebra: the (row, col) |-> row*cols + col map
// ============================================================================

// Every element of a [rows, cols] extent is reachable: the map is
// surjective, with the div/mod witnesses the loops' nested indices
// produce. (matmul d_a/out, linear d_w, attention dq/dk/dv all ride
// this -- with (rows, cols) := (m,k), (m,n), (t,d) respectively.)
proof fn row_major_index_surjective(rows: nat, cols: nat, idx: nat)
    requires
        1 <= cols,
        (idx as int) < (rows as int) * (cols as int),
    ensures
        ({
            let r = (idx as int) / (cols as int);
            let c = (idx as int) % (cols as int);
            &&& 0 <= r < (rows as int)
            &&& 0 <= c < (cols as int)
            &&& r * (cols as int) + c == (idx as int)
        }),
{
    let r = (idx as int) / (cols as int);
    let c = (idx as int) % (cols as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(rows as int, cols as int);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(idx as int, cols as int, rows as int);
    vstd::arithmetic::div_mod::lemma_mod_division_less_than_divisor(idx as int, cols as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx as int, cols as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(cols as int, r);
}

// Distinct (row, col) pairs land on distinct elements: the map is
// injective, so a [rows, cols] write loop never writes a cell twice.
proof fn row_major_index_map_injective(
    rows: nat,
    cols: nat,
    r1: nat,
    c1: nat,
    r2: nat,
    c2: nat,
)
    requires
        1 <= cols,
        c1 < cols,
        c2 < cols,
        (r1 as int) * (cols as int) + (c1 as int)
            == (r2 as int) * (cols as int) + (c2 as int),
    ensures
        r1 == r2,
        c1 == c2,
{
    let x = (r1 as int) * (cols as int) + (c1 as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse_div(
        x,
        cols as int,
        r1 as int,
        c1 as int,
    );
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse_div(
        x,
        cols as int,
        r2 as int,
        c2 as int,
    );
}

// ============================================================================
// matmul: a [m,k] . b [k,n] -> out [m,n]; d_a [m,k], d_b [k,n]
// ============================================================================

proof fn matmul_f32_indices_in_bounds(m: nat, k: nat, n: nat, i: nat, l: nat, j: nat)
    requires
        1 <= m,
        1 <= k,
        1 <= n,
        i < m,
        l < k,
        j < n,
    ensures
        0 <= (i as int) * (k as int) + (l as int) < (m as int) * (k as int),
        0 <= (l as int) * (n as int) + (j as int) < (k as int) * (n as int),
        0 <= (i as int) * (n as int) + (j as int) < (m as int) * (n as int),
{
    assert(0 <= (i as int) * (k as int) + (l as int) < (m as int) * (k as int)) by (nonlinear_arith)
        requires
            (i as int) < (m as int),
            (l as int) < (k as int),
            0 < (k as int),
            0 <= (i as int),
            0 <= (l as int);
    assert(0 <= (l as int) * (n as int) + (j as int) < (k as int) * (n as int)) by (nonlinear_arith)
        requires
            (l as int) < (k as int),
            (j as int) < (n as int),
            0 < (n as int),
            0 <= (l as int),
            0 <= (j as int);
    assert(0 <= (i as int) * (n as int) + (j as int) < (m as int) * (n as int)) by (nonlinear_arith)
        requires
            (i as int) < (m as int),
            (j as int) < (n as int),
            0 < (n as int),
            0 <= (i as int),
            0 <= (j as int);
}

// Every element of out:[m,n] is written -- the (i,j) loops cover the
// whole extent (converse direction of the bounds proof above).
proof fn matmul_f32_out_coverage(m: nat, n: nat, idx: nat)
    requires
        1 <= n,
        (idx as int) < (m as int) * (n as int),
    ensures
        ({
            let i = (idx as int) / (n as int);
            let j = (idx as int) % (n as int);
            &&& 0 <= i < (m as int)
            &&& 0 <= j < (n as int)
            &&& i * (n as int) + j == (idx as int)
        }),
{
    row_major_index_surjective(m, n, idx);
}

// The backward's every index expression, for all loop indices: d_out
// reads at i*n+j, b reads at l*n+j, a reads at i*k+l, d_a writes at
// i*k+l, d_b writes at l*n+j.
proof fn matmul_backward_f32_indices_in_bounds(
    m: nat,
    k: nat,
    n: nat,
    a: Seq<u32>,
    b: Seq<u32>,
    d_out: Seq<u32>,
    d_a: Seq<u32>,
    d_b: Seq<u32>,
    i: nat,
    l: nat,
    j: nat,
)
    requires
        1 <= m,
        1 <= k,
        1 <= n,
        a.len() == (m as int) * (k as int),
        b.len() == (k as int) * (n as int),
        d_out.len() == (m as int) * (n as int),
        d_a.len() == (m as int) * (k as int),
        d_b.len() == (k as int) * (n as int),
        i < m,
        l < k,
        j < n,
    ensures
        0 <= (i as int) * (n as int) + (j as int) < d_out.len(),
        0 <= (l as int) * (n as int) + (j as int) < b.len(),
        0 <= (i as int) * (k as int) + (l as int) < a.len(),
        0 <= (i as int) * (k as int) + (l as int) < d_a.len(),
        0 <= (l as int) * (n as int) + (j as int) < d_b.len(),
{
    matmul_f32_indices_in_bounds(m, k, n, i, l, j);
}

// THE SHAPE ALGEBRA: the adjoint extents are determined by the
// forward shapes -- d_a has exactly a's extent [m,k], d_b exactly
// b's extent [k,n], and the d_out extent [m,n] is the forward's out
// extent. (The requires are the source's asserts; the ensures pin
// the equality of adjoint and forward extents -- no shape can change
// across the backward.)
proof fn matmul_backward_f32_extents_determined(
    m: nat,
    k: nat,
    n: nat,
    a: Seq<u32>,
    b: Seq<u32>,
    d_out: Seq<u32>,
    d_a: Seq<u32>,
    d_b: Seq<u32>,
)
    requires
        1 <= m,
        1 <= k,
        1 <= n,
        a.len() == (m as int) * (k as int),
        b.len() == (k as int) * (n as int),
        d_out.len() == (m as int) * (n as int),
        d_a.len() == (m as int) * (k as int),
        d_b.len() == (k as int) * (n as int),
    ensures
        d_a.len() == a.len(),
        d_b.len() == b.len(),
        d_a.len() == (m as int) * (k as int),
        d_b.len() == (k as int) * (n as int),
        1 <= d_a.len(),
        1 <= d_b.len(),
{
    assert((a.len() as int) >= 1) by (nonlinear_arith)
        requires
            a.len() == (m as int) * (k as int),
            0 < (m as int),
            0 < (k as int);
    assert((b.len() as int) >= 1) by (nonlinear_arith)
        requires
            b.len() == (k as int) * (n as int),
            0 < (k as int),
            0 < (n as int);
}

// Every element of d_a:[m,k] is written (surjective), and no element
// is written twice (injective) -- the (i,l) loops' write set is
// EXACTLY the extent.
proof fn matmul_backward_f32_da_coverage(m: nat, k: nat, idx: nat)
    requires
        1 <= k,
        (idx as int) < (m as int) * (k as int),
    ensures
        ({
            let i = (idx as int) / (k as int);
            let l = (idx as int) % (k as int);
            &&& 0 <= i < (m as int)
            &&& 0 <= l < (k as int)
            &&& i * (k as int) + l == (idx as int)
        }),
{
    row_major_index_surjective(m, k, idx);
}

proof fn matmul_backward_f32_db_coverage(k: nat, n: nat, idx: nat)
    requires
        1 <= n,
        (idx as int) < (k as int) * (n as int),
    ensures
        ({
            let l = (idx as int) / (n as int);
            let j = (idx as int) % (n as int);
            &&& 0 <= l < (k as int)
            &&& 0 <= j < (n as int)
            &&& l * (n as int) + j == (idx as int)
        }),
{
    row_major_index_surjective(k, n, idx);
}

proof fn matmul_backward_f32_da_index_map_injective(
    m: nat,
    k: nat,
    i1: nat,
    l1: nat,
    i2: nat,
    l2: nat,
)
    requires
        1 <= k,
        l1 < k,
        l2 < k,
        (i1 as int) * (k as int) + (l1 as int)
            == (i2 as int) * (k as int) + (l2 as int),
    ensures
        i1 == i2,
        l1 == l2,
{
    row_major_index_map_injective(m, k, i1, l1, i2, l2);
}

proof fn matmul_backward_f32_db_index_map_injective(
    k: nat,
    n: nat,
    l1: nat,
    j1: nat,
    l2: nat,
    j2: nat,
)
    requires
        1 <= n,
        j1 < n,
        j2 < n,
        (l1 as int) * (n as int) + (j1 as int)
            == (l2 as int) * (n as int) + (j2 as int),
    ensures
        l1 == l2,
        j1 == j2,
{
    row_major_index_map_injective(k, n, l1, j1, l2, j2);
}

// ============================================================================
// linear: y = W.x with w [m,k]; d_x [k], d_w [m,k]
// ============================================================================

// The `TrainableLayer` face's shape fields (dashi-kernels/src/linear.rs
// `Linear { m, k, w }` -- w is the float tier, dropped by the same
// rule as every float buffer here).
#[derive(PartialEq, Eq)]
pub struct Linear {
    pub m: nat,
    pub k: nat,
}

pub open spec fn linear_wf(l: &Linear) -> bool {
    l.m >= 1 && l.k >= 1
}

proof fn linear_forward_indices_in_bounds(
    m: nat,
    k: nat,
    x: Seq<u32>,
    w: Seq<u32>,
    y: Seq<u32>,
    i: nat,
    l: nat,
)
    requires
        1 <= m,
        1 <= k,
        x.len() == (k as int),
        w.len() == (m as int) * (k as int),
        y.len() == (m as int),
        i < m,
        l < k,
    ensures
        0 <= (i as int) * (k as int) + (l as int) < w.len(),
        0 <= (l as int) < x.len(),
        0 <= (i as int) < y.len(),
{
    matmul_f32_indices_in_bounds(m, k, 1, i, l, 0);
}

proof fn linear_backward_indices_in_bounds(
    m: nat,
    k: nat,
    x: Seq<u32>,
    w: Seq<u32>,
    d_y: Seq<u32>,
    d_x: Seq<u32>,
    d_w: Seq<u32>,
    i: nat,
    l: nat,
)
    requires
        1 <= m,
        1 <= k,
        x.len() == (k as int),
        w.len() == (m as int) * (k as int),
        d_y.len() == (m as int),
        d_x.len() == (k as int),
        d_w.len() == (m as int) * (k as int),
        i < m,
        l < k,
    ensures
        // d_x[l] = sum_i w[i*k+l] * d_y[i]: the reduction reads
        0 <= (i as int) * (k as int) + (l as int) < w.len(),
        0 <= (i as int) < d_y.len(),
        // the write
        0 <= (l as int) < d_x.len(),
        // d_w[i*k+l] = d_y[i] * x[l]
        0 <= (i as int) * (k as int) + (l as int) < d_w.len(),
        0 <= (l as int) < x.len(),
{
    matmul_f32_indices_in_bounds(m, k, 1, i, l, 0);
}

// d_x takes the INPUT extent k; d_w takes the WEIGHT extent m*k --
// the adjoint extents are exactly the forward operands' extents.
proof fn linear_backward_extents_determined(
    lin: Linear,
    x: Seq<u32>,
    w: Seq<u32>,
    d_y: Seq<u32>,
    d_x: Seq<u32>,
    d_w: Seq<u32>,
)
    requires
        linear_wf(&lin),
        x.len() == (lin.k as int),
        w.len() == (lin.m as int) * (lin.k as int),
        d_y.len() == (lin.m as int),
        d_x.len() == (lin.k as int),
        d_w.len() == (lin.m as int) * (lin.k as int),
    ensures
        d_x.len() == x.len(),
        d_w.len() == w.len(),
        (lin.m as int) * (lin.k as int) == w.len(),
        1 <= d_x.len(),
        1 <= d_w.len(),
{
    assert(1 <= (lin.m as int) * (lin.k as int)) by (nonlinear_arith)
        requires 0 < (lin.m as int), 0 < (lin.k as int);
}

// Every element of d_x:[k] is written (l == idx directly -- the
// index map is the identity), and d_w:[m,k] coverage is the shared
// row-major surjection.
proof fn linear_backward_dx_coverage(k: nat, idx: nat)
    requires 1 <= k, (idx as int) < (k as int),
    ensures 0 <= idx < k,
{
}

proof fn linear_backward_dw_coverage(m: nat, k: nat, idx: nat)
    requires
        1 <= k,
        (idx as int) < (m as int) * (k as int),
    ensures
        ({
            let i = (idx as int) / (k as int);
            let l = (idx as int) % (k as int);
            &&& 0 <= i < (m as int)
            &&& 0 <= l < (k as int)
            &&& i * (k as int) + l == (idx as int)
        }),
{
    row_major_index_surjective(m, k, idx);
}

// ============================================================================
// embedding: out[t*d+e] = table[ids[t]*d+e]; scatter-add backward
// ============================================================================

// The source's guard is `ids[t] < vocab as u32` (a u32 id cast to
// usize for the index). The model takes ids as nat already < vocab:
// the u32->usize cast is total, and `id < vocab as u32 <= vocab`
// holds for EVERY vocab (the u32 cast can only truncate), so the
// model's precondition is exactly what the source's assert
// guarantees.
proof fn embedding_forward_indices_in_bounds(
    ids: Seq<nat>,
    table: Seq<u32>,
    out: Seq<u32>,
    vocab: nat,
    d: nat,
    t: nat,
    e: nat,
)
    requires
        1 <= vocab,
        1 <= d,
        table.len() == (vocab as int) * (d as int),
        out.len() == (ids.len() as int) * (d as int),
        t < ids.len(),
        e < d,
        (ids[t as int] as int) < (vocab as int),
    ensures
        // the gather read: table[ids[t]*d + e]
        0 <= (ids[t as int] as int) * (d as int) + (e as int) < table.len(),
        // the write: out[t*d + e]
        0 <= (t as int) * (d as int) + (e as int) < out.len(),
{
    assert(0 <= (ids[t as int] as int) * (d as int) + (e as int) < (vocab as int) * (d as int)) by (nonlinear_arith)
        requires
            (ids[t as int] as int) < (vocab as int),
            (e as int) < (d as int),
            0 < (d as int),
            0 <= (ids[t as int] as int),
            0 <= (e as int);
    assert(0 <= (t as int) * (d as int) + (e as int) < (ids.len() as int) * (d as int)) by (nonlinear_arith)
        requires
            (t as int) < (ids.len() as int),
            (e as int) < (d as int),
            0 < (d as int),
            0 <= (t as int),
            0 <= (e as int);
}

// The scatter-add backward: d_table[ids[t]*d+e] += d_out[t*d+e] --
// both index expressions in bounds for every position/element.
proof fn embedding_backward_indices_in_bounds(
    ids: Seq<nat>,
    d_out: Seq<u32>,
    d_table: Seq<u32>,
    vocab: nat,
    d: nat,
    t: nat,
    e: nat,
)
    requires
        1 <= vocab,
        1 <= d,
        d_out.len() == (ids.len() as int) * (d as int),
        d_table.len() == (vocab as int) * (d as int),
        t < ids.len(),
        e < d,
        (ids[t as int] as int) < (vocab as int),
    ensures
        // the scatter write: d_table[ids[t]*d + e]
        0 <= (ids[t as int] as int) * (d as int) + (e as int) < d_table.len(),
        // the read: d_out[t*d + e]
        0 <= (t as int) * (d as int) + (e as int) < d_out.len(),
{
    embedding_forward_indices_in_bounds(ids, d_table, d_out, vocab, d, t, e);
}

// d_table takes exactly table's extent vocab*d (the scatter can only
// touch rows whose id passed the vocab guard, and every gathered row
// lives in that extent).
proof fn embedding_backward_extents_determined(
    ids: Seq<nat>,
    table: Seq<u32>,
    d_out: Seq<u32>,
    d_table: Seq<u32>,
    vocab: nat,
    d: nat,
)
    requires
        1 <= vocab,
        1 <= d,
        table.len() == (vocab as int) * (d as int),
        d_out.len() == (ids.len() as int) * (d as int),
        d_table.len() == (vocab as int) * (d as int),
    ensures
        d_table.len() == table.len(),
        d_out.len() == (ids.len() as int) * (d as int),
        1 <= d_table.len(),
{
    assert(1 <= (vocab as int) * (d as int)) by (nonlinear_arith)
        requires 0 < (vocab as int), 0 < (d as int);
}

// Every element of out:[ids.len(),d] is written by the forward --
// coverage of the [t_len, d] extent.
proof fn embedding_forward_out_coverage(ids: Seq<nat>, d: nat, idx: nat)
    requires
        1 <= d,
        (idx as int) < (ids.len() as int) * (d as int),
    ensures
        ({
            let t = (idx as int) / (d as int);
            let e = (idx as int) % (d as int);
            &&& 0 <= t < (ids.len() as int)
            &&& 0 <= e < (d as int)
            &&& t * (d as int) + e == (idx as int)
        }),
{
    row_major_index_surjective(ids.len(), d, idx);
}

// ============================================================================
// rmsnorm: x,w,out (and x,w,d_out,d_x,d_w backward) share ONE extent
// ============================================================================

// The forward: out[i] = w[i]*s*x[i] -- x, w, out all at extent n, the
// ms accumulation reads every x[i], for ALL n >= 1.
proof fn rmsnorm_forward_f32_indices_in_bounds(
    n: nat,
    x: Seq<u32>,
    w: Seq<u32>,
    out: Seq<u32>,
    i: nat,
)
    requires
        1 <= n,
        x.len() == (n as int),
        w.len() == (n as int),
        out.len() == (n as int),
        i < n,
    ensures
        x.len() == w.len(),
        w.len() == out.len(),
        0 <= (i as int) < x.len(),
        0 <= (i as int) < w.len(),
        0 <= (i as int) < out.len(),
{
}

// The five-buffer same-length discipline: given the forward input
// extent n, every buffer the backward touches has exactly extent n --
// the adjoint preserves the forward's extent (for ALL n >= 1, the
// empty input the source rejects is excluded by 1 <= n).
proof fn rmsnorm_backward_f32_all_extents_equal(
    n: nat,
    x: Seq<u32>,
    w: Seq<u32>,
    d_out: Seq<u32>,
    d_x: Seq<u32>,
    d_w: Seq<u32>,
)
    requires
        1 <= n,
        x.len() == (n as int),
        w.len() == (n as int),
        d_out.len() == (n as int),
        d_x.len() == (n as int),
        d_w.len() == (n as int),
    ensures
        x.len() == w.len(),
        w.len() == d_out.len(),
        d_out.len() == d_x.len(),
        d_x.len() == d_w.len(),
        d_w.len() == (n as int),
{
}

// Every index expression of the backward: the ms/dot accumulation
// reads x[i], w[i], d_out[i]; the writes touch d_x[i], d_w[i] -- all
// the SAME i, all in bounds.
proof fn rmsnorm_backward_f32_indices_in_bounds(
    n: nat,
    x: Seq<u32>,
    w: Seq<u32>,
    d_out: Seq<u32>,
    d_x: Seq<u32>,
    d_w: Seq<u32>,
    i: nat,
)
    requires
        1 <= n,
        x.len() == (n as int),
        w.len() == (n as int),
        d_out.len() == (n as int),
        d_x.len() == (n as int),
        d_w.len() == (n as int),
        i < n,
    ensures
        0 <= (i as int) < x.len(),
        0 <= (i as int) < w.len(),
        0 <= (i as int) < d_out.len(),
        0 <= (i as int) < d_x.len(),
        0 <= (i as int) < d_w.len(),
{
    rmsnorm_backward_f32_all_extents_equal(n, x, w, d_out, d_x, d_w);
}

// Coverage: every element of d_x and d_w is written (the loops run
// i over the full extent), and every element of x, w, d_out is read
// by both the ms sum and the dot sum.
proof fn rmsnorm_backward_f32_coverage(n: nat, idx: nat)
    requires 1 <= n, (idx as int) < (n as int),
    ensures 0 <= idx < n,
{
}

// ============================================================================
// softmax_ce: logits [n], target < n, d_logits [n]
// ============================================================================

proof fn softmax_ce_forward_indices_in_bounds(logits: Seq<u32>, target: nat)
    requires
        1 <= logits.len(),
        (target as int) < logits.len(),
    ensures
        // the read logits[target] (the source casts target: u32 ->
        // usize; the cast is total, so the model's nat is faithful)
        0 <= (target as int) < logits.len(),
        // the m = max / s = sum loops read every element
        forall |i: int| 0 <= i < logits.len() ==> #[trigger] logits[i] == logits[i],
{
}

proof fn softmax_ce_backward_indices_in_bounds(logits: Seq<u32>, d_logits: Seq<u32>, target: nat)
    requires
        1 <= logits.len(),
        (target as int) < logits.len(),
        d_logits.len() == logits.len(),
    ensures
        d_logits.len() == logits.len(),
        // every d_logits[i] written / every logits[i] read, target in
        // range -- for ALL n >= 1 (elementwise: the extent is the
        // forward's own)
        forall |i: int| 0 <= i < d_logits.len() ==> #[trigger] logits[i] == logits[i],
        0 <= (target as int) < logits.len(),
{
}

// ============================================================================
// silu_glu: g, u, out (and g, u, d_out, d_g, d_u backward) -- all one
// extent, elementwise
// ============================================================================

proof fn silu_glu_extents_all_equal(
    n: nat,
    g: Seq<u32>,
    u: Seq<u32>,
    d_out: Seq<u32>,
    d_g: Seq<u32>,
    d_u: Seq<u32>,
)
    requires
        1 <= n,
        g.len() == (n as int),
        u.len() == (n as int),
        d_out.len() == (n as int),
        d_g.len() == (n as int),
        d_u.len() == (n as int),
    ensures
        g.len() == u.len(),
        u.len() == d_out.len(),
        d_out.len() == d_g.len(),
        d_g.len() == d_u.len(),
        d_u.len() == (n as int),
{
}

proof fn silu_glu_forward_indices_in_bounds(
    n: nat,
    g: Seq<u32>,
    u: Seq<u32>,
    out: Seq<u32>,
    i: nat,
)
    requires
        1 <= n,
        g.len() == (n as int),
        u.len() == (n as int),
        out.len() == (n as int),
        i < n,
    ensures
        0 <= (i as int) < g.len(),
        0 <= (i as int) < u.len(),
        0 <= (i as int) < out.len(),
{
}

proof fn silu_glu_backward_indices_in_bounds(
    n: nat,
    g: Seq<u32>,
    u: Seq<u32>,
    d_out: Seq<u32>,
    d_g: Seq<u32>,
    d_u: Seq<u32>,
    i: nat,
)
    requires
        1 <= n,
        g.len() == (n as int),
        u.len() == (n as int),
        d_out.len() == (n as int),
        d_g.len() == (n as int),
        d_u.len() == (n as int),
        i < n,
    ensures
        0 <= (i as int) < g.len(),
        0 <= (i as int) < u.len(),
        0 <= (i as int) < d_out.len(),
        0 <= (i as int) < d_g.len(),
        0 <= (i as int) < d_u.len(),
{
    silu_glu_extents_all_equal(n, g, u, d_out, d_g, d_u);
}

// ============================================================================
// attention: the generic strided core + causal index algebra
// ============================================================================

// The source's assert_extent: a [t, row_stride, offset] view of a
// buffer needs (t-1)*row_stride + offset + d elements -- the last
// row must fit. Modeled with int arithmetic (nat subtraction would
// truncate); callers carry t >= 1 exactly as the source asserts.
pub open spec fn attention_extent(t: nat, row_stride: nat, offset: nat, d: nat) -> int {
    ((t as int) - 1) * (row_stride as int) + (offset as int) + (d as int)
}

// Any row access the core makes: row i (< t), element e (< d), at
// base i*row_stride + offset -- strictly inside the extent. This is
// the load-bearing row bound: EVERY q/k/v/out/d_out/dq/dk/dv access
// in the forward and backward cores has this shape.
proof fn assert_extent_row_in_bounds(
    t: nat,
    row_stride: nat,
    offset: nat,
    d: nat,
    i: nat,
    e: nat,
)
    requires
        1 <= d,
        i < t,
        e < d,
    ensures
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int)
            < attention_extent(t, row_stride, offset, d),
{
    assert((i as int) * (row_stride as int) <= ((t as int) - 1) * (row_stride as int)) by (nonlinear_arith)
        requires
            (i as int) <= (t as int) - 1,
            0 <= (row_stride as int),
            0 <= (i as int);
}

// The single-head instantiation: q/k/v/out are exactly [t, d]
// (row_stride = d, offset = 0), and the extent IS t*d -- the source's
// `assert_eq!(q.len(), t * d)` is the same fact.
proof fn attention_head_extent_is_td(t: nat, d: nat)
    requires
        1 <= t,
        1 <= d,
    ensures attention_extent(t, d, 0, d) == (t as int) * (d as int),
{
    assert(((t as int) - 1) * (d as int) + (d as int) == (t as int) * (d as int)) by (nonlinear_arith)
        requires
            0 < (d as int),
            1 <= (t as int);
}

// The multi-head composition: layout [t][n_heads][hd], head h's core
// call runs with row_stride = n_heads*hd and offset = h*hd -- and
// every head's extent fits the flat [t*n_heads*hd] buffer, for ALL
// h < n_heads (so the per-head strided calls never leave the buffer
// the multi-head wrappers assert on).
proof fn attention_forward_multihead_extents_fit(t: nat, n_heads: nat, hd: nat, h: nat)
    requires
        1 <= t,
        1 <= hd,
        1 <= n_heads,
        h < n_heads,
    ensures
        ((t as int) - 1) * ((n_heads as int) * (hd as int)) + (h as int) * (hd as int) + (hd as int)
            <= (t as int) * (n_heads as int) * (hd as int),
        // the head's offset + d lands inside one row: heads partition
        // each row into disjoint [h*hd, (h+1)*hd) slices
        (h as int) * (hd as int) + (hd as int) <= (n_heads as int) * (hd as int),
{
    assert(
        ((t as int) - 1) * ((n_heads as int) * (hd as int)) + (h as int) * (hd as int) + (hd as int)
            <= (t as int) * (n_heads as int) * (hd as int)
    ) by (nonlinear_arith)
        requires
            1 <= (t as int),
            (h as int) + 1 <= (n_heads as int),
            0 < (hd as int),
            0 <= (h as int);
    assert((h as int) * (hd as int) + (hd as int) <= (n_heads as int) * (hd as int)) by (nonlinear_arith)
        requires
            (h as int) + 1 <= (n_heads as int),
            0 < (hd as int),
            0 <= (h as int);
}

// causal_row_probs: the scores' index algebra -- q at row i, k at row
// j <= i, probs[j] with j < t. THE causal fact: j <= i < t keeps
// every expression in bounds for ALL t, d >= 1.
proof fn causal_row_probs_indices_in_bounds(
    t: nat,
    d: nat,
    row_stride: nat,
    offset: nat,
    q: Seq<u32>,
    k: Seq<u32>,
    probs: Seq<u32>,
    i: nat,
    j: nat,
    e: nat,
)
    requires
        1 <= t,
        1 <= d,
        (q.len() as int) >= attention_extent(t, row_stride, offset, d),
        (k.len() as int) >= attention_extent(t, row_stride, offset, d),
        probs.len() >= (t as int),
        i < t,
        j <= i,
        e < d,
    ensures
        // the score dot: q[i*rs+off+e] . k[j*rs+off+e]
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < q.len(),
        0 <= (j as int) * (row_stride as int) + (offset as int) + (e as int) < k.len(),
        // probs[j] -- and the row has <= t terms
        0 <= (j as int) < probs.len(),
        (j as int) < (t as int),
{
    assert_extent_row_in_bounds(t, row_stride, offset, d, i, e);
    assert_extent_row_in_bounds(t, row_stride, offset, d, j, e);
}

// The forward core: out row i zeroed then accumulated over j <= i
// against v's rows -- all accesses in bounds.
proof fn attention_core_forward_indices_in_bounds(
    t: nat,
    d: nat,
    row_stride: nat,
    offset: nat,
    q: Seq<u32>,
    k: Seq<u32>,
    v: Seq<u32>,
    out: Seq<u32>,
    probs: Seq<u32>,
    i: nat,
    j: nat,
    e: nat,
)
    requires
        1 <= t,
        1 <= d,
        (q.len() as int) >= attention_extent(t, row_stride, offset, d),
        (k.len() as int) >= attention_extent(t, row_stride, offset, d),
        (v.len() as int) >= attention_extent(t, row_stride, offset, d),
        (out.len() as int) >= attention_extent(t, row_stride, offset, d),
        probs.len() >= (t as int),
        i < t,
        j <= i,
        e < d,
    ensures
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < out.len(),
        0 <= (j as int) * (row_stride as int) + (offset as int) + (e as int) < v.len(),
        0 <= (j as int) < probs.len(),
{
    causal_row_probs_indices_in_bounds(t, d, row_stride, offset, q, k, probs, i, j, e);
    assert_extent_row_in_bounds(t, row_stride, offset, d, i, e);
    assert_extent_row_in_bounds(t, row_stride, offset, d, j, e);
}

// The backward core: EVERY index expression -- the zero-init writes
// (dq/dk/dv rows), the dP dot (d_out row i . v row j), the ds row
// (probs/dp slots j <= i), the dQ accumulation (k rows j <= i), and
// the dV/dK scatter-accumulation (rows j, reading d_out/q row i).
// probs/dp/ds need exactly t slots -- j <= i < t pins j < t.
proof fn attention_core_backward_indices_in_bounds(
    t: nat,
    d: nat,
    row_stride: nat,
    offset: nat,
    q: Seq<u32>,
    k: Seq<u32>,
    v: Seq<u32>,
    d_out: Seq<u32>,
    dq: Seq<u32>,
    dk: Seq<u32>,
    dv: Seq<u32>,
    probs: Seq<u32>,
    dp: Seq<u32>,
    ds: Seq<u32>,
    i: nat,
    j: nat,
    e: nat,
)
    requires
        1 <= t,
        1 <= d,
        (q.len() as int) >= attention_extent(t, row_stride, offset, d),
        (k.len() as int) >= attention_extent(t, row_stride, offset, d),
        (v.len() as int) >= attention_extent(t, row_stride, offset, d),
        (d_out.len() as int) >= attention_extent(t, row_stride, offset, d),
        (dq.len() as int) >= attention_extent(t, row_stride, offset, d),
        (dk.len() as int) >= attention_extent(t, row_stride, offset, d),
        (dv.len() as int) >= attention_extent(t, row_stride, offset, d),
        probs.len() >= (t as int),
        dp.len() >= (t as int),
        ds.len() >= (t as int),
        i < t,
        j <= i,
        e < d,
    ensures
        // zero-init + dq write row i
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < dq.len(),
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < dk.len(),
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < dv.len(),
        // the dP dot: d_out row i, v row j, dp[j]
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < d_out.len(),
        0 <= (j as int) * (row_stride as int) + (offset as int) + (e as int) < v.len(),
        0 <= (j as int) < dp.len(),
        // the ds row: probs[j] (recomputed), ds[j]
        0 <= (j as int) < probs.len(),
        0 <= (j as int) < ds.len(),
        // the dQ accumulation: k row j (j <= i), write dq row i
        0 <= (j as int) * (row_stride as int) + (offset as int) + (e as int) < k.len(),
        // the dV/dK scatter-accumulate: rows j, reading d_out / q row i
        0 <= (j as int) * (row_stride as int) + (offset as int) + (e as int) < dv.len(),
        0 <= (j as int) * (row_stride as int) + (offset as int) + (e as int) < dk.len(),
        0 <= (i as int) * (row_stride as int) + (offset as int) + (e as int) < q.len(),
        // every slot index used stays under t
        (j as int) < (t as int),
{
    causal_row_probs_indices_in_bounds(t, d, row_stride, offset, q, k, probs, i, j, e);
    assert_extent_row_in_bounds(t, row_stride, offset, d, i, e);
    assert_extent_row_in_bounds(t, row_stride, offset, d, j, e);
}

// The adjoint extents: dq/dk/dv take exactly the forward q/k/v
// extents ([t,d] single-head -- the same buffers the forward read),
// for every t, d >= 1.
proof fn attention_backward_extents_determined(
    t: nat,
    d: nat,
    q: Seq<u32>,
    k: Seq<u32>,
    v: Seq<u32>,
    d_out: Seq<u32>,
    dq: Seq<u32>,
    dk: Seq<u32>,
    dv: Seq<u32>,
)
    requires
        1 <= t,
        1 <= d,
        q.len() == (t as int) * (d as int),
        k.len() == (t as int) * (d as int),
        v.len() == (t as int) * (d as int),
        d_out.len() == (t as int) * (d as int),
        dq.len() == (t as int) * (d as int),
        dk.len() == (t as int) * (d as int),
        dv.len() == (t as int) * (d as int),
    ensures
        dq.len() == q.len(),
        dk.len() == k.len(),
        dv.len() == v.len(),
        d_out.len() == q.len(),
        1 <= dq.len(),
{
    attention_head_extent_is_td(t, d);
}

// Coverage: the zero-init pass writes EVERY element of the [t,d]
// extents before any accumulation -- so the backward's write set is
// exactly the extent (with the accumulation order the spec pins).
proof fn attention_backward_dq_coverage(t: nat, d: nat, idx: nat)
    requires
        1 <= d,
        (idx as int) < (t as int) * (d as int),
    ensures
        ({
            let i = (idx as int) / (d as int);
            let e = (idx as int) % (d as int);
            &&& 0 <= i < (t as int)
            &&& 0 <= e < (d as int)
            &&& i * (d as int) + e == (idx as int)
        }),
{
    row_major_index_surjective(t, d, idx);
}

fn main() {}

} // verus!
