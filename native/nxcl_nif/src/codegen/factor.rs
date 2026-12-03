//! Matrix factorizations: `lu` and `qr`.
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
//!
//! `qr` also runs one group per matrix, with Householder reflections. The
//! result is one `f32` row per matrix: `q` and `r`, cropped for the mode and
//! flattened one after the other. A column that needs no reflection (its
//! entries below the diagonal are smaller than `eps` in total) stays as it is.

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

/// Placeholders: `@WG@` (group size) and `@LOAD@` (element `in0[abase + idx]` as
/// a float). `IT` is the index type, a `typedef` ahead of the body.
///
/// One group per matrix, Householder reflections with the same formulas as the
/// default expression. `R` and `Qt` (Q transposed, so both products with it walk
/// rows) live in scratch, with the reflector `v` behind them; the outputs get
/// the cropped result in the last pass. The update of `R` and `Q` is fused: a
/// thread owns one column of `R` or one row of `Q`, and reads `v` only after a
/// barrier that follows its staging. No local array depends on `m` or `n`.
const QR_SOURCE: &str = "\
  const IT lid = (IT)get_local_id(0);
  const long grp = (long)get_group_id(0);
  const long abase = grp * m * n;
  const IT mi = (IT)m, ni = (IT)n, qci = (IT)qc, rri = (IT)rr;
  const IT mn = mi * ni, mm = mi * mi;
  const float eps = in1;
  __global float* o = out + grp * (qc * m + rr * n);
  __global float* R = scratch + grp * (m * n + m * m + m);
  __global float* Qt = R + mn;
  __global float* vl = Qt + mm;
  __local float part[@WG@];
  for (IT idx = lid; idx < mn; idx += @WG@) R[idx] = @LOAD@;
  for (IT idx = lid; idx < mm; idx += @WG@) Qt[idx] = (idx / mi == idx % mi) ? 1.0f : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  // Column i needs a reflector while rows lie below its diagonal entry: min(m - 1, n) columns.
  const IT reflectors = (mi - 1 < ni) ? mi - 1 : ni;
  for (IT i = 0; i < reflectors; i++) {
    // `tail` is the squared norm of x below the diagonal. It stands for the default's
    // `|x|^2 - x_i^2`, which is the same number without the rounding error that
    // difference has when x_i dominates: with that error v no longer maps x onto
    // the first axis, and zeroing the column below the diagonal would cost accuracy.
    float s = 0.0f;
    for (IT r = i + 1 + lid; r < mi; r += @WG@) { float x = R[r * ni + i]; s += x * x; }
    part[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float tail = 0.0f;
    for (int t = 0; t < @WG@; t++) tail += part[t];
    const float xi = R[i * ni + i];
    // Every thread has the same tail, so all of them take this branch or none does.
    if (tail < eps) { barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE); continue; }
    const float nrm = sqrt(xi * xi + tail);
    const float v0 = (xi <= 0.0f) ? xi - nrm : -tail / (xi + nrm);
    const float iv0 = 1.0f / v0;
    const float scale = 2.0f / (1.0f + tail * iv0 * iv0);
    for (IT r = i + lid; r < mi; r += @WG@) vl[r] = (r == i) ? 1.0f : R[r * ni + i] * iv0;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    for (IT j = i + lid; j < ni; j += @WG@) {
      // Four partial sums: shorter chains of additions round less and run faster.
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      IT p = i;
      for (; p + 3 < mi; p += 4) {
        a0 += vl[p] * R[p * ni + j];
        a1 += vl[p + 1] * R[(p + 1) * ni + j];
        a2 += vl[p + 2] * R[(p + 2) * ni + j];
        a3 += vl[p + 3] * R[(p + 3) * ni + j];
      }
      for (; p < mi; p++) a0 += vl[p] * R[p * ni + j];
      const float wj = scale * ((a0 + a1) + (a2 + a3));
      for (IT r = i; r < mi; r++) R[r * ni + j] -= vl[r] * wj;
      if (j == i) for (IT r = i + 1; r < mi; r++) R[r * ni + i] = 0.0f;
    }
    for (IT r = lid; r < mi; r += @WG@) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      IT d = i;
      for (; d + 3 < mi; d += 4) {
        a0 += Qt[d * mi + r] * vl[d];
        a1 += Qt[(d + 1) * mi + r] * vl[d + 1];
        a2 += Qt[(d + 2) * mi + r] * vl[d + 2];
        a3 += Qt[(d + 3) * mi + r] * vl[d + 3];
      }
      for (; d < mi; d++) a0 += Qt[d * mi + r] * vl[d];
      const float ur = scale * ((a0 + a1) + (a2 + a3));
      for (IT c = i; c < mi; c++) Qt[c * mi + r] -= ur * vl[c];
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  }
  for (IT idx = lid; idx < mi * qci; idx += @WG@) {
    IT i = idx / qci, j = idx % qci;
    float q = Qt[j * mi + i];
    o[idx] = fabs(q) <= eps ? 0.0f : q;
  }
  for (IT idx = lid; idx < rri * ni; idx += @WG@) {
    float x = R[idx];
    o[mi * qci + idx] = fabs(x) <= eps ? 0.0f : x;
  }
";

/// Two operands: the matrices and a constant `f32` `eps`. One group per matrix.
/// The output is one `f32` row per matrix, `q` then `r` flattened: `m * qc`
/// then `rr * n` values, for `q` of `m x qc` and `r` of `rr x n`. Reduced mode
/// of a tall matrix has `qc = rr = min(m, n)`; every other shape has `qc = rr = m`.
pub fn qr(instr: &Instr, limits: &Limits) -> Result<Plan, String> {
    expect_operands(instr, 2)?;
    let a = &instr.operands[0];
    let info = type_info(a.dtype)?;
    if !(info.is_signed() || info.class == Class::Unsigned || a.dtype == F32) {
        return Err(format!("qr: needs f32 or an integer type, got {}", a.dtype));
    }
    let eps = &instr.operands[1];
    if eps.dtype != F32 || eps.constant.is_none() || !eps.shape.is_empty() {
        return Err("qr: eps must be a constant f32 scalar".to_string());
    }
    if instr.out != F32 {
        return Err(format!("qr: the output is f32, got {}", instr.out));
    }
    let (batch_dims, m, n) = match a.shape.as_slice() {
        [batch @ .., m, n] => (batch, *m, *n),
        _ => {
            return Err(format!(
                "qr: needs a matrix or a batch of matrices, got shape {:?}",
                a.shape
            ))
        }
    };
    let batch = checked_product("the matrix batch", batch_dims)?;
    let k = m.min(n);
    let per_matrix = |cols: usize| checked_product("the qr output size", &[cols, m + n]);
    let (full, reduced) = (per_matrix(m)?, per_matrix(k)?);
    let split = match instr.out_shape.split_last() {
        Some((&len, lead)) if lead == batch_dims => len,
        _ => {
            return Err(format!(
                "qr: the output shape must be {:?} plus one axis, got {:?}",
                batch_dims, instr.out_shape
            ))
        }
    };
    // For m <= n the two modes give the same sizes.
    let (qc, rr) = if split == full {
        (m, m)
    } else if split == reduced {
        (k, k)
    } else {
        return Err(format!(
            "qr: the q and r parts of a {}x{} matrix take {} or {} values, got {}",
            m, n, full, reduced, split
        ));
    };

    // Indices stay in `int` while a matrix and its scratch are small: `long`
    // math costs 1.3 to 1.8 times as much. `span` is the scratch of one matrix:
    // `R` (m x n), `Qt` (m x m) and `v` (m).
    let span = checked_product("the qr scratch size", &[m, m + n + 1])?;
    let index = if span < 1 << 30 { "int" } else { "long" };
    let wg = limits
        .group_size(4)
        .min(m.max(n).next_power_of_two().max(MIN_GROUP));

    let mut kernel = Kernel::new(instr);
    kernel.operand(0)?;
    kernel.operand(1)?;
    kernel.output()?;
    kernel.params.push("__global float* scratch".to_string());
    kernel.args.push(KernelArg::Scratch(0));
    for (name, v) in [("m", m), ("n", n), ("qc", qc), ("rr", rr)] {
        kernel.long(name.to_string(), long_value(v)?);
    }
    let guard = kernel.guard_groups(batch)?;
    let load = load_as(&info, "in0[abase + idx]", &math_of(F32)?)?;
    let body = format!(
        "{guard}  typedef {index} IT;\n{}",
        QR_SOURCE
            .replace("@WG@", &wg.to_string())
            .replace("@LOAD@", &load)
    );

    let entry = format!(
        "qr_{}{}",
        a.dtype.name(),
        if index == "long" { "_l" } else { "" }
    );
    let global = checked_product("the qr launch size", &[batch.max(1), wg])?;
    let floats = checked_product("the qr scratch size", &[batch, span])?;
    let mut plan = Plan::single(kernel.into_spec("", entry, &body, vec![global], vec![wg]));
    plan.scratch = vec![checked_product("the qr scratch size", &[floats, 4])?];
    Ok(plan)
}

fn long_value(v: usize) -> Result<i64, String> {
    i64::try_from(v).map_err(|_| format!("qr: the size {} is too large", v))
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

    /// An `eps` operand: a constant `f32` scalar.
    fn eps_operand(eps: f32) -> super::super::Operand {
        super::super::Operand {
            dtype: F32,
            shape: vec![],
            constant: Some(eps.to_ne_bytes().to_vec()),
        }
    }

    /// A reduced (`complete == false`) or complete `qr` of `shape`.
    fn qr_of(dtype: DType, shape: &[usize], complete: bool) -> Instr {
        let (m, n) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let cols = if complete { m } else { m.min(n) };
        let mut out = shape[..shape.len() - 2].to_vec();
        out.push(cols * (m + n));
        instr(
            "qr",
            vec![buf(dtype, shape), eps_operand(1.0e-10)],
            F32,
            &out,
            vec![],
        )
    }

    #[test]
    fn qr_runs_one_group_per_matrix_and_keeps_the_sizes_out_of_the_source() {
        let p = plan(&qr_of(F32, &[4, 7, 7], false));
        assert_eq!(p.passes.len(), 1);
        assert_eq!(p.passes[0].local, vec![32]);
        assert_eq!(p.passes[0].global, vec![4 * 32]);
        let q = plan(&qr_of(F32, &[2, 40, 40], false));
        assert_eq!(q.passes[0].local, vec![64]);
        assert_ne!(p.passes[0].source, q.passes[0].source);
        let same = |a: (usize, usize), b: (usize, usize), complete: bool| {
            plan(&qr_of(F32, &[a.0, a.1], complete)).passes[0].source
                == plan(&qr_of(F32, &[b.0, b.1], complete)).passes[0].source
        };
        // Shapes with one group size share one source and one kernel build, in
        // both modes and for wide and tall input.
        assert!(same((33, 33), (40, 50), false));
        assert!(same((60, 5), (5, 60), true));
        assert!(same((60, 40), (60, 40), false));
        assert!(!p.passes[0].source.contains('@'));
        // `eps` reaches the kernel as an argument.
        assert!(p.passes[0].source.contains("const float in1"));
        assert!(!p.passes[0].source.contains("1e-10"));
        // The only local array is sized by the group, never by m or n.
        assert!(p.passes[0].source.contains("__local float part[32];"));
        assert_eq!(p.passes[0].source.matches("__local").count(), 1);
        // A skipped column holds a barrier that every thread reaches.
        assert!(p.passes[0].source.contains(
            "if (tail < eps) { barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE); continue; }"
        ));
    }

    #[test]
    fn qr_keeps_the_default_multiply_add_fusion() {
        // Only lu turns it off; qr keeps the compiler default.
        let source = &plan(&qr_of(F32, &[4, 7, 7], false)).passes[0].source;
        assert!(!source.contains("FP_CONTRACT"));
    }

    #[test]
    fn qr_caps_the_group_at_the_limit_and_at_the_larger_side() {
        assert_eq!(plan(&qr_of(F32, &[1, 1], false)).passes[0].local, vec![32]);
        assert_eq!(
            plan(&qr_of(F32, &[300, 300], false)).passes[0].local,
            vec![256]
        );
        assert_eq!(
            plan(&qr_of(F32, &[5, 300], false)).passes[0].local,
            vec![256]
        );
        assert_eq!(
            plan(&qr_of(F32, &[300, 5], false)).passes[0].local,
            vec![256]
        );
        let small = Limits::new(64, 32 * 1024);
        let p = super::super::generate_plan(
            &qr_of(F32, &[300, 300], false),
            &super::super::Caps::all(),
            &small,
        )
        .unwrap();
        assert_eq!(p.passes[0].local, vec![64]);
        // Local memory bounds it too: 4 bytes per item.
        let tight = Limits::new(256, 4 * 64);
        let p = super::super::generate_plan(
            &qr_of(F32, &[300, 300], false),
            &super::super::Caps::all(),
            &tight,
        )
        .unwrap();
        assert_eq!(p.passes[0].local, vec![64]);
    }

    #[test]
    fn qr_scratch_holds_r_qt_and_v() {
        let p = plan(&qr_of(F32, &[3, 5, 4], false));
        // r (5 x 4), qt (5 x 5) and v (5) in f32, for each of 3 matrices.
        assert_eq!(p.scratch, vec![3 * (5 * 4 + 5 * 5 + 5) * 4]);
        assert_eq!(
            p.passes[0].args,
            vec![
                KernelArg::Operand(0),
                KernelArg::Scalar(1.0e-10f32.to_ne_bytes().to_vec()),
                KernelArg::Output,
                KernelArg::Scratch(0),
                KernelArg::Scalar(5i64.to_ne_bytes().to_vec()),
                KernelArg::Scalar(4i64.to_ne_bytes().to_vec()),
                // Reduced mode of a tall matrix: q is 5 x 4, r is 4 x 4.
                KernelArg::Scalar(4i64.to_ne_bytes().to_vec()),
                KernelArg::Scalar(4i64.to_ne_bytes().to_vec()),
                KernelArg::Scalar(3i64.to_ne_bytes().to_vec()),
            ]
        );
    }

    #[test]
    fn qr_splits_the_output_by_mode_and_shape() {
        let cols = |shape: &[usize], complete: bool| {
            let args = plan(&qr_of(F32, shape, complete)).passes[0].args.clone();
            let get = |k: usize| match &args[k] {
                KernelArg::Scalar(b) => i64::from_ne_bytes(b.clone().try_into().unwrap()),
                other => panic!("{:?}", other),
            };
            (get(6), get(7))
        };
        assert_eq!(cols(&[6, 3], false), (3, 3));
        assert_eq!(cols(&[6, 3], true), (6, 6));
        // Square and wide input give q of m x m in both modes.
        assert_eq!(cols(&[4, 4], false), (4, 4));
        assert_eq!(cols(&[3, 6], false), (3, 3));
        assert_eq!(cols(&[3, 6], true), (3, 3));
    }

    #[test]
    fn qr_starts_with_the_group_guard_and_handles_an_empty_batch() {
        let p = plan(&qr_of(F32, &[2, 3, 3], false));
        assert!(starts_guarded(&p.passes[0].source));
        assert!(kernel_body(&p.passes[0].source)
            .starts_with("  if ((long)get_group_id(0) >= groups) return;\n"));
        // No matrices: one group is launched, the guard ends it, and no scratch is asked for.
        let e = plan(&qr_of(F32, &[0, 4, 4], false));
        assert_eq!(e.passes[0].global, vec![32]);
        assert_eq!(e.scratch, vec![0]);
        assert!(starts_guarded(&e.passes[0].source));
        assert_eq!(
            e.passes[0].args.last(),
            Some(&KernelArg::Scalar(0i64.to_ne_bytes().to_vec()))
        );
    }

    #[test]
    fn qr_takes_rank_two_and_higher() {
        assert_eq!(
            plan(&qr_of(F32, &[5, 5], false)).scratch,
            vec![(25 + 25 + 5) * 4]
        );
        let p = plan(&qr_of(F32, &[2, 3, 4, 4], false));
        assert_eq!(p.scratch, vec![2 * 3 * (16 + 16 + 4) * 4]);
        assert_eq!(p.passes[0].global, vec![6 * 32]);
    }

    #[test]
    fn qr_converts_integer_input_on_load() {
        let f = plan(&qr_of(F32, &[3, 3], false));
        let i = plan(&qr_of(S32, &[3, 3], false));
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
                &qr_of(dtype, &[2, 2], false),
                &super::super::Caps::all(),
                &Limits::apple()
            )
            .is_ok());
        }
    }

    #[test]
    fn qr_uses_long_indices_for_a_huge_matrix() {
        let small = plan(&qr_of(F32, &[8, 8], false));
        let huge = plan(&qr_of(F32, &[40000, 40000], false));
        assert!(small.passes[0].source.contains("typedef int IT;"));
        assert!(huge.passes[0].source.contains("typedef long IT;"));
        assert_ne!(small.passes[0].entry, huge.passes[0].entry);
        // The scratch of one matrix decides, not the input alone: this one has
        // fewer than 2^30 input values but more scratch.
        let tall = plan(&qr_of(F32, &[32768, 2], false));
        assert!(tall.passes[0].source.contains("typedef long IT;"));
    }

    #[test]
    fn qr_rejects_other_types_shapes_and_operand_counts() {
        for dtype in [
            F64,
            DType::new(Kind::F, 16),
            DType::new(Kind::Bf, 16),
            DType::new(Kind::C, 64),
        ] {
            let err = plan_err(&qr_of(dtype, &[3, 3], false));
            assert!(err.contains("f32 or an integer"), "{err}");
        }
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.out = F64;
        assert!(plan_err(&bad).contains("the output is f32"));
        let vector = instr(
            "qr",
            vec![buf(F32, &[3]), eps_operand(1.0e-10)],
            F32,
            &[9],
            vec![],
        );
        assert!(plan_err(&vector).contains("matrix"));
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.operands.pop();
        assert!(plan_err(&bad).contains("takes 2 operands"));
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.operands.push(eps_operand(0.5));
        assert!(plan_err(&bad).contains("takes 2 operands"));
        let huge = instr(
            "qr",
            vec![buf(F32, &[1 << 40, 1 << 40]), eps_operand(1.0e-10)],
            F32,
            &[1 << 40],
            vec![],
        );
        assert!(plan_err(&huge).contains("too large"));
    }

    #[test]
    fn qr_rejects_a_bad_eps_operand() {
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.operands[1] = buf(F32, &[]);
        assert!(plan_err(&bad).contains("eps must be a constant"));
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.operands[1].dtype = F64;
        assert!(plan_err(&bad).contains("eps must be a constant"));
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.operands[1].shape = vec![2];
        assert!(plan_err(&bad).contains("eps must be a constant"));
    }

    #[test]
    fn qr_rejects_a_bad_output_shape_and_a_wrong_split() {
        let mut bad = qr_of(F32, &[2, 3, 3], false);
        bad.out_shape = vec![3, 18];
        assert!(plan_err(&bad).contains("output shape"));
        let mut bad = qr_of(F32, &[3, 3], false);
        bad.out_shape = vec![3, 3];
        assert!(plan_err(&bad).contains("output shape"));
        // One value too many.
        let mut bad = qr_of(F32, &[6, 3], false);
        bad.out_shape = vec![3 * 9 + 1];
        let err = plan_err(&bad);
        assert!(err.contains("q and r"), "{err}");
        // Neither mode: a tall matrix has 27 or 54 values per matrix.
        let mut bad = qr_of(F32, &[6, 3], true);
        bad.out_shape = vec![40];
        assert!(plan_err(&bad).contains("q and r"));
    }
}
