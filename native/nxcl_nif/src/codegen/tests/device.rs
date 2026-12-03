//! A sample of generated kernels: every kernel guards its items first, and each
//! one builds on a real OpenCL device. The build test passes without a device:
//! it skips when none opens.

use super::test_support::{buf, device, gemm, instr, ints};
use super::test_support::{plan, starts_guarded};
use super::types::{DType, Kind};
use super::{generate_plan, Attr, Instr, Operand};
use crate::kernel::CompiledKernel;

const F32: DType = DType::new(Kind::F, 32);
const C64: DType = DType::new(Kind::C, 64);
const S32: DType = DType::new(Kind::S, 32);

/// A `qr` of `shape` with the cropped (`cols`) q and r packed into one axis.
fn qr(dtype: DType, shape: &[usize], cols: usize) -> Instr {
    let (m, n) = (shape[shape.len() - 2], shape[shape.len() - 1]);
    let eps = Operand {
        dtype: F32,
        shape: vec![],
        constant: Some(1.0e-10f32.to_ne_bytes().to_vec()),
    };
    let mut out = shape[..shape.len() - 2].to_vec();
    out.push(cols * (m + n));
    instr("qr", vec![buf(dtype, shape), eps], F32, &out, vec![])
}

fn samples() -> Vec<Instr> {
    let window = ints(&[2, 2, 1, 1, 1, 1, 0, 0, 0, 0]);
    // Attributes as `conv` reads them: the spatial rank, strides, padding as
    // low and high per axis, kernel and input dilation, then feature and batch groups.
    let conv = ints(&[2, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
    vec![
        instr(
            "add",
            vec![buf(F32, &[4]), buf(F32, &[4])],
            F32,
            &[4],
            vec![],
        ),
        instr(
            "broadcast",
            vec![buf(F32, &[3, 1])],
            F32,
            &[2, 3, 4],
            ints(&[1, 2]),
        ),
        instr(
            "pad",
            vec![buf(F32, &[3]), buf(F32, &[])],
            F32,
            &[5],
            ints(&[1, 1, 0]),
        ),
        instr(
            "concatenate",
            vec![buf(F32, &[2, 3]), buf(F32, &[2, 2])],
            F32,
            &[2, 5],
            ints(&[1]),
        ),
        instr("sum", vec![buf(F32, &[3, 20])], F32, &[3], ints(&[1])),
        instr("sum", vec![buf(F32, &[2, 100_000])], F32, &[2], ints(&[1])),
        instr(
            "cumulative_sum",
            vec![buf(F32, &[2, 600])],
            F32,
            &[2, 600],
            ints(&[1, 0]),
        ),
        instr(
            "sort",
            vec![buf(F32, &[2, 5000])],
            F32,
            &[2, 5000],
            vec![Attr::Int(1), Attr::Atom("asc".to_string())],
        ),
        instr("window_sum", vec![buf(F32, &[6, 8])], F32, &[5, 7], window),
        gemm(F32, 1, 37, 41, 29),
        gemm(F32, 1, 1, 33, 20),
        instr(
            "conv",
            vec![buf(F32, &[2, 3, 5, 6]), buf(F32, &[4, 3, 3, 2])],
            F32,
            &[4, 2, 3, 5],
            conv,
        ),
        instr("fft", vec![buf(C64, &[64])], C64, &[64], ints(&[0])),
        instr("fft", vec![buf(C64, &[30])], C64, &[30], ints(&[0])),
        instr(
            "lu",
            vec![buf(F32, &[2, 40, 40])],
            F32,
            &[2, 3, 40, 40],
            vec![],
        ),
        instr("lu", vec![buf(S32, &[3, 3])], F32, &[3, 3, 3], vec![]),
        qr(F32, &[40, 40], 40),
        qr(F32, &[2, 70, 33], 33),
        qr(F32, &[2, 70, 33], 70),
        qr(F32, &[33, 70], 33),
        qr(F32, &[3, 5, 5], 5),
        qr(S32, &[3, 3], 3),
        qr(F32, &[256, 256], 256),
        qr(F32, &[257, 257], 257),
    ]
}

#[test]
fn sample_kernels_build_on_a_device_when_there_is_one() {
    let Some(ctx) = device() else {
        eprintln!("no OpenCL device: skipped");
        return;
    };
    for i in samples() {
        let plan =
            generate_plan(&i, &ctx.caps, &ctx.limits).unwrap_or_else(|e| panic!("{}: {}", i.op, e));
        for pass in &plan.passes {
            CompiledKernel::compile(&ctx, &pass.source, &pass.entry, &pass.build_options)
                .unwrap_or_else(|e| panic!("{} / {}: {}", i.op, pass.entry, e));
        }
    }
}

#[test]
fn per_item_and_per_group_kernels_start_with_their_guard() {
    // The tiled GEMM, `conv` and the FFT passes write their own guards or need none.
    for i in samples()
        .iter()
        .filter(|i| !matches!(i.op.as_str(), "batched_gemm" | "conv" | "fft"))
    {
        for pass in &plan(i).passes {
            assert!(starts_guarded(&pass.source), "{} / {}", i.op, pass.entry);
        }
    }
}

/// The device may allow a kernel fewer items per group than the device limit
/// (registers, local memory). A launch above it fails, and nothing else checks.
#[test]
fn factor_kernels_allow_the_group_size_they_launch_with() {
    let Some(ctx) = device() else {
        eprintln!("no OpenCL device: skipped");
        return;
    };
    for i in samples()
        .iter()
        .filter(|i| matches!(i.op.as_str(), "lu" | "qr"))
    {
        let plan = generate_plan(i, &ctx.caps, &ctx.limits).unwrap();
        for pass in &plan.passes {
            let kernel =
                CompiledKernel::compile(&ctx, &pass.source, &pass.entry, &pass.build_options)
                    .unwrap();
            let allowed = kernel.kernel.get_work_group_size(ctx.device.id()).unwrap();
            assert!(
                allowed >= pass.local[0],
                "{} on {:?}: the kernel allows {} items, the launch uses {}",
                pass.entry,
                i.operands[0].shape,
                allowed,
                pass.local[0]
            );
        }
    }
}
