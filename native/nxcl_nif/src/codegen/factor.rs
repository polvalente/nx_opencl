//! Matrix factorizations: `lu`.
//!
//! `lu` runs one work group per matrix, right-looking with partial pivoting:
//! per column, find the pivot, swap rows, scale the column below it, update the
//! trailing columns, with a barrier after each part. The pivot is the first
//! row of the largest magnitude, as in the reference.
//!
//! The result is one buffer per matrix, `{p, l, u}` stacked on a new axis
//! before the last two, always `f32`. `p` is the permutation matrix, `l` has a
//! unit diagonal. The working matrix lives in the `u` part of the output, so
//! the only scratch is the row permutation. Integer input converts to `f32`
//! on load. A NaN counts as larger than any number, as in the reference, so
//! the last NaN of a column is its pivot.

use super::linalg::square_batch;
use super::movement::Kernel;
use super::types::{load_as, math_of, type_info, Class, DType, Kind};
use super::{checked_product, expect_operands, Instr, KernelArg, Limits, Plan};

const F32: DType = DType::new(Kind::F, 32);

/// A small matrix still gets a group this wide: a narrower one would idle lanes.
const MIN_GROUP: usize = 32;

/// Placeholders: `@WG@` (group size) and `@LOAD@` (element `in0[abase + idx]`
/// as a float). `IT` is the index type, a `typedef` ahead of the body.
const SOURCE: &str = "\
  const IT lid = (IT)get_local_id(0);
  const long grp = (long)get_group_id(0);
  const long nn = n * n;
  const long abase = grp * nn;
  const IT ni = (IT)n;
  __global float* o = out + grp * 3 * nn;
  __global float* w = o + 2 * nn;
  __global int* perm = perm_all + grp * n;
  __local float pval[@WG@];
  __local float psgn[@WG@];
  __local int pidx[@WG@];
  for (IT idx = lid; idx < nn; idx += @WG@) w[idx] = @LOAD@;
  for (IT i = lid; i < ni; i += @WG@) perm[i] = (int)i;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  for (IT k = 0; k < ni; k++) {
    float best = -1.0f, bs = 0.0f;
    IT bi = ni;
    bool bn = false;
    for (IT i = k + lid; i < ni; i += @WG@) {
      float x = w[i * ni + k];
      float v = fabs(x);
      bool nan = x != x;
      if (nan || (!bn && v > best)) { best = v; bi = i; bs = x; bn = nan; }
    }
    pval[lid] = best;
    psgn[lid] = bs;
    pidx[lid] = (int)bi;
    const float kk = w[k * ni + k];
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float bv = -1.0f, pv = 0.0f;
    IT p = ni;
    bool pn = false;
    for (int t = 0; t < @WG@; t++) {
      float v = pval[t];
      IT ix = pidx[t];
      bool tn = psgn[t] != psgn[t];
      bool take = pn ? (tn && ix > p) : (tn || v > bv || (v == bv && ix < p));
      if (take) { bv = v; p = ix; pv = psgn[t]; pn = tn; }
    }
    // A column always has a pivot row, so this holds; it keeps a stray index off the swap.
    if (p >= ni) { p = k; pv = kk; }
    if (lid == 0 && p != k) { int t = perm[k]; perm[k] = perm[p]; perm[p] = t; }
    for (IT i = k + 1 + lid; i < ni; i += @WG@) {
      float raw = (i == p) ? kk : w[i * ni + k];
      w[i * ni + k] = (pv != 0.0f) ? raw / pv : raw;
    }
    if (lid == 0) w[k * ni + k] = pv;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    for (IT j = lid; j < ni; j += @WG@) {
      if (j == k) continue;
      if (p != k) { float t = w[k * ni + j]; w[k * ni + j] = w[p * ni + j]; w[p * ni + j] = t; }
      if (j > k) {
        const float u = w[k * ni + j];
        for (IT i = k + 1; i < ni; i++) w[i * ni + j] -= w[i * ni + k] * u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  }
  for (IT idx = lid; idx < nn; idx += @WG@) {
    IT i = idx / ni, j = idx % ni;
    float x = w[idx];
    o[idx] = (perm[j] == i) ? 1.0f : 0.0f;
    o[nn + idx] = j < i ? x : (j == i ? 1.0f : 0.0f);
    w[idx] = j >= i ? x : 0.0f;
  }
";

/// No attrs. One group per matrix.
pub fn lu(instr: &Instr, limits: &Limits) -> Result<Plan, String> {
    expect_operands(instr, 1)?;
    let a = &instr.operands[0];
    let info = type_info(a.dtype)?;
    if !(info.is_signed() || info.class == Class::Unsigned || a.dtype == F32) {
        return Err(format!("lu: needs f32 or an integer type, got {}", a.dtype));
    }
    if instr.out != F32 {
        return Err(format!("lu: the output is f32, got {}", instr.out));
    }
    let (batch, n) = square_batch(&instr.op, &a.shape)?;
    let mut expect = a.shape.clone();
    expect.insert(a.shape.len() - 2, 3);
    if instr.out_shape != expect {
        return Err(format!(
            "lu: the output shape must be {:?}, got {:?}",
            expect, instr.out_shape
        ));
    }
    // The permutation holds row numbers as `int`.
    if n > i32::MAX as usize {
        return Err(format!("lu: the matrix order {} is too large", n));
    }
    let nn = checked_product("the lu matrix size", &[n, n])?;
    // Indices stay in `int` while a matrix is small: `long` math costs about
    // a fifth of the time at n = 64.
    let index = if nn < 1 << 30 { "int" } else { "long" };
    let wg = limits
        .group_size(12)
        .min(n.next_power_of_two().max(MIN_GROUP));

    let mut k = Kernel::new(instr);
    k.operand(0)?;
    k.output()?;
    k.params.push("__global int* perm_all".to_string());
    k.args.push(KernelArg::Scratch(0));
    k.long("n".to_string(), n as i64);
    let guard = k.guard_groups(batch)?;
    let load = load_as(&info, "in0[abase + idx]", &math_of(F32)?)?;
    let body = format!(
        "{guard}  typedef {index} IT;\n{}",
        SOURCE
            .replace("@WG@", &wg.to_string())
            .replace("@LOAD@", &load)
    );

    let entry = format!(
        "lu_{}{}",
        a.dtype.name(),
        if index == "long" { "_l" } else { "" }
    );
    let global = checked_product("the lu launch size", &[batch.max(1), wg])?;
    let scratch = checked_product("the lu scratch size", &[batch, n, 4])?;
    // A fused multiply-add rounds once where the reference rounds twice, and a
    // determinant of whole numbers then lands off the reference by more than the
    // tolerance. The pragma covers this source only.
    let mut plan = Plan::single(k.into_spec(
        "#pragma OPENCL FP_CONTRACT OFF\n",
        entry,
        &body,
        vec![global],
        vec![wg],
    ));
    plan.scratch = vec![scratch];
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{buf, instr, kernel_body, plan, plan_err, starts_guarded};
    use super::*;

    const F64: DType = DType::new(Kind::F, 64);
    const S32: DType = DType::new(Kind::S, 32);

    fn lu_of(dtype: DType, shape: &[usize]) -> Instr {
        let mut out = shape.to_vec();
        out.insert(shape.len() - 2, 3);
        instr("lu", vec![buf(dtype, shape)], F32, &out, vec![])
    }

    #[test]
    fn lu_runs_one_group_per_matrix_and_keeps_n_out_of_the_source() {
        let p = plan(&lu_of(F32, &[4, 7, 7]));
        assert_eq!(p.passes.len(), 1);
        assert_eq!(p.passes[0].local, vec![32]);
        assert_eq!(p.passes[0].global, vec![4 * 32]);
        let q = plan(&lu_of(F32, &[2, 40, 40]));
        assert_eq!(q.passes[0].local, vec![64]);
        assert_ne!(p.passes[0].source, q.passes[0].source);
        let same = |a: usize, b: usize| {
            plan(&lu_of(F32, &[a, a])).passes[0].source
                == plan(&lu_of(F32, &[b, b])).passes[0].source
        };
        // Orders with one group size share one source and one kernel build.
        assert!(same(33, 40));
        assert!(!p.passes[0].source.contains('@'));
        // A NaN outranks every number, and the last one wins, as in the reference.
        assert!(p.passes[0].source.contains("bool nan = x != x;"));
        // Local arrays are sized by the group, never by n.
        assert!(p.passes[0].source.contains("__local float pval[32];"));
    }

    #[test]
    fn lu_turns_off_multiply_add_fusion() {
        // The pragma heads the source, ahead of the kernel.
        for dtype in [F32, S32] {
            let source = &plan(&lu_of(dtype, &[4, 7, 7])).passes[0].source;
            assert!(source.starts_with("#pragma OPENCL FP_CONTRACT OFF\n"));
        }
    }

    #[test]
    fn lu_caps_the_group_at_the_limit_and_at_the_order() {
        assert_eq!(plan(&lu_of(F32, &[1, 1])).passes[0].local, vec![32]);
        assert_eq!(plan(&lu_of(F32, &[300, 300])).passes[0].local, vec![256]);
        let small = Limits::new(64, 32 * 1024);
        let p = super::super::generate_plan(
            &lu_of(F32, &[300, 300]),
            &super::super::Caps::all(),
            &small,
        )
        .unwrap();
        assert_eq!(p.passes[0].local, vec![64]);
        // Local memory bounds it too: 12 bytes per item.
        let tight = Limits::new(256, 12 * 64);
        let p = super::super::generate_plan(
            &lu_of(F32, &[300, 300]),
            &super::super::Caps::all(),
            &tight,
        )
        .unwrap();
        assert_eq!(p.passes[0].local, vec![64]);
    }

    #[test]
    fn lu_scratch_holds_only_the_permutation() {
        let p = plan(&lu_of(F32, &[3, 5, 5]));
        assert_eq!(p.scratch, vec![3 * 5 * 4]);
        assert_eq!(
            p.passes[0].args,
            vec![
                KernelArg::Operand(0),
                KernelArg::Output,
                KernelArg::Scratch(0),
                KernelArg::Scalar(5i64.to_ne_bytes().to_vec()),
                KernelArg::Scalar(3i64.to_ne_bytes().to_vec()),
            ]
        );
    }

    #[test]
    fn lu_starts_with_the_group_guard_and_handles_an_empty_batch() {
        let p = plan(&lu_of(F32, &[2, 3, 3]));
        assert!(starts_guarded(&p.passes[0].source));
        assert!(kernel_body(&p.passes[0].source)
            .starts_with("  if ((long)get_group_id(0) >= groups) return;\n"));
        // No matrices: still one group launched, but the guard ends it, and no scratch is asked for.
        let e = plan(&lu_of(F32, &[0, 4, 4]));
        assert_eq!(e.passes[0].global, vec![32]);
        assert_eq!(e.scratch, vec![0]);
        assert!(starts_guarded(&e.passes[0].source));
        assert_eq!(
            e.passes[0].args.last(),
            Some(&KernelArg::Scalar(0i64.to_ne_bytes().to_vec()))
        );
        // A matrix of order 0 has an empty output.
        assert_eq!(plan(&lu_of(F32, &[2, 0, 0])).scratch, vec![0]);
    }

    #[test]
    fn lu_takes_rank_two_and_higher() {
        assert_eq!(plan(&lu_of(F32, &[5, 5])).scratch, vec![5 * 4]);
        let p = plan(&lu_of(F32, &[2, 3, 4, 4]));
        assert_eq!(p.scratch, vec![2 * 3 * 4 * 4]);
        assert_eq!(p.passes[0].global, vec![6 * 32]);
    }

    #[test]
    fn lu_converts_integer_input_on_load() {
        let f = plan(&lu_of(F32, &[3, 3]));
        let i = plan(&lu_of(S32, &[3, 3]));
        assert!(f.passes[0].source.contains("__global const float* in0"));
        assert!(i.passes[0].source.contains("__global const int* in0"));
        assert!(i.passes[0].source.contains("((float)(in0[abase + idx]))"));
        assert_ne!(f.passes[0].entry, i.passes[0].entry);
        for dtype in [
            DType::new(Kind::U, 8),
            DType::new(Kind::S, 64),
            DType::new(Kind::U, 64),
        ] {
            assert!(super::super::generate_plan(
                &lu_of(dtype, &[2, 2]),
                &super::super::Caps::all(),
                &Limits::apple()
            )
            .is_ok());
        }
    }

    #[test]
    fn lu_uses_long_indices_for_a_huge_matrix() {
        let small = plan(&lu_of(F32, &[8, 8]));
        let huge = plan(&lu_of(F32, &[40000, 40000]));
        assert!(small.passes[0].source.contains("typedef int IT;"));
        assert!(huge.passes[0].source.contains("typedef long IT;"));
        assert_ne!(small.passes[0].entry, huge.passes[0].entry);
    }

    #[test]
    fn lu_rejects_other_types_shapes_and_operand_counts() {
        for dtype in [
            F64,
            DType::new(Kind::F, 16),
            DType::new(Kind::Bf, 16),
            DType::new(Kind::C, 64),
        ] {
            let err = plan_err(&lu_of(dtype, &[3, 3]));
            assert!(err.contains("f32 or an integer"), "{err}");
        }
        let mut bad = lu_of(F32, &[3, 3]);
        bad.out = F64;
        assert!(plan_err(&bad).contains("the output is f32"));
        let err = plan_err(&lu_of(F32, &[3, 4]));
        assert!(err.contains("square"), "{err}");
        let vector = instr("lu", vec![buf(F32, &[3])], F32, &[3, 3, 3], vec![]);
        assert!(plan_err(&vector).contains("square"));
        let mut bad = lu_of(F32, &[2, 3, 3]);
        bad.out_shape = vec![2, 3, 3];
        assert!(plan_err(&bad).contains("output shape"));
        let mut bad = lu_of(F32, &[3, 3]);
        bad.out_shape = vec![3, 3, 3, 3];
        assert!(plan_err(&bad).contains("output shape"));
        let mut bad = lu_of(F32, &[3, 3]);
        bad.operands.push(buf(F32, &[3, 3]));
        assert!(plan_err(&bad).contains("takes 1 operand"));
        let huge = lu_of(F32, &[1 << 40, 1 << 40]);
        assert!(plan_err(&huge).contains("too large"));
    }
}
