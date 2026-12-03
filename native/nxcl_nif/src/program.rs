//! Straight-line program executor.
//!
//! `Program::decode` turns the wire term from `NxCL.Compiler.Executor.Wire`
//! into steps and builds every kernel through the device cache. `Program::eval`
//! enqueues the steps in order. On the context's own queue it returns after a
//! flush and a read of an output waits; on another queue, or when a kernel
//! reports an error code, it waits once, in `finish`.
//!
//! Wire term: `{inputs, captures, consts, [instr], [out_ref]}` with
//! `inputs = [{type, shape} | nil]`, `captures = [{type, shape}]`,
//! `consts = [{type, value}]`, `instr = {op, [ref], out_type, out_shape, [attr]}`,
//! `type = {kind, bits}`, `ref = {kind, index}`. The decoder keeps each slot's
//! type and shape, so an instruction carries no operand types.
//!
//! A shape whose element count or byte size does not fit in a `long` is an
//! error, so codegen can pass dimensions as kernel arguments without a wrap.

use opencl3::command_queue::CommandQueue;
use opencl3::kernel::ExecuteKernel;
use opencl3::memory::ClMem;
use rustler::types::tuple::get_tuple;
use rustler::{Binary, Term};
use std::sync::{Arc, Mutex};

use crate::buffer::DeviceBuffer;
use crate::codegen::types::{encode_const, type_info, ConstVal, DType};
use crate::codegen::{self, Attr, Instr, KernelArg, Operand};
use crate::device_ctx::{cl_error, lock, DeviceCtx};
use crate::kernel::{self, CompiledKernel};

/// One kernel argument.
enum Arg {
    Slot(usize),
    /// The output buffer of the step.
    Out,
    /// A scratch buffer the passes of the step share.
    Scratch(usize),
    /// A scalar passed by value: the bytes of one element, 1, 2, 4, 8 or 16 long.
    Scalar(Vec<u8>),
    /// A table the host built, uploaded when the program is decoded.
    Table(Arc<DeviceBuffer>),
    /// The one-`int` error flag of the run; a kernel sets it on a bad index.
    ErrorFlag,
}

/// One kernel launch.
struct Pass {
    kernel: Arc<CompiledKernel>,
    args: Vec<Arg>,
    global: Vec<usize>,
    local: Vec<usize>,
}

/// One or more launches in order. `scratch` holds the byte size of each
/// scratch buffer the passes read and write; they live for the step.
struct Launch {
    passes: Vec<Pass>,
    scratch: Vec<usize>,
    out: usize,
    out_bytes: usize,
}

enum Step {
    /// The result shares the operand's buffer.
    Alias {
        src: usize,
        out: usize,
    },
    Launch(Launch),
}

impl Step {
    /// The slots the step reads as buffers.
    fn reads(&self) -> Vec<usize> {
        match self {
            Step::Alias { src, .. } => vec![*src],
            Step::Launch(l) => l
                .passes
                .iter()
                .flat_map(|p| p.args.iter())
                .filter_map(|a| match a {
                    Arg::Slot(s) => Some(*s),
                    _ => None,
                })
                .collect(),
        }
    }

    fn uses_flag(&self) -> bool {
        match self {
            Step::Alias { .. } => false,
            Step::Launch(l) => l
                .passes
                .iter()
                .any(|p| p.args.iter().any(|a| matches!(a, Arg::ErrorFlag))),
        }
    }
}

pub struct Program {
    n_external: usize,
    steps: Vec<Step>,
    outputs: Vec<usize>,
    /// Slots to drop after each step: buffers whose last reader just ran.
    free_after: Vec<Vec<usize>>,
    /// External slots no step or output reads; dropped before the first step.
    free_first: Vec<usize>,
    /// Constant slots a step or output reads as a buffer, uploaded once at
    /// decode. No kernel writes to an input, so every run shares them.
    const_buffers: Vec<(usize, Arc<DeviceBuffer>)>,
    /// True when a kernel reads the error flag: the run allocates it and checks it.
    uses_flag: bool,
}

fn decode_attr(term: Term) -> Result<Attr, String> {
    if let Ok(i) = term.decode::<i64>() {
        return Ok(Attr::Int(i));
    }
    if let Ok(b) = term.decode::<Binary>() {
        return Ok(Attr::Bin(b.as_slice().to_vec()));
    }
    term.atom_to_string()
        .map(Attr::Atom)
        .map_err(|_| "attr is not an integer, atom or binary".to_string())
}

/// What the decoder knows about a slot: its type and shape, and its value if
/// it is a scalar constant. An input the function never reads has no type.
struct SlotInfo {
    dtype: Option<DType>,
    shape: Vec<usize>,
    constant: Option<Vec<u8>>,
}

impl SlotInfo {
    /// A slot with a type and a shape and no constant value.
    fn buffer(dtype: DType, shape: Vec<usize>) -> Self {
        Self {
            dtype: Some(dtype),
            shape,
            constant: None,
        }
    }

    fn dtype(&self) -> Result<DType, String> {
        self.dtype
            .ok_or_else(|| "reads an input the program did not declare".to_string())
    }
}

fn decode_type(term: Term) -> Result<DType, String> {
    let (kind, bits): (Term, u32) = term
        .decode()
        .map_err(|_| "type must be {kind, bits}".to_string())?;
    let kind = kind
        .atom_to_string()
        .map_err(|_| "type kind must be an atom".to_string())?;
    DType::from_wire(&kind, bits)
}

/// A shape tuple. Its element count must fit in a `long`.
fn decode_shape(term: Term) -> Result<Vec<usize>, String> {
    let shape = get_tuple(term)
        .map_err(|_| "shape must be a tuple".to_string())?
        .into_iter()
        .map(|d| {
            d.decode::<usize>()
                .map_err(|_| "shape holds a non-integer".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    codegen::checked_element_count(&shape)?;
    Ok(shape)
}

/// A real part of a complex constant, as `f64`. An integer beyond 2^53 loses
/// its low bits, as it would in the float type it becomes.
fn part_value(v: ConstVal) -> Result<f64, String> {
    match v {
        ConstVal::Int(i) => Ok(i as f64),
        ConstVal::Float(f) => Ok(f),
        ConstVal::Complex(..) => Err("a complex constant holds two real parts".to_string()),
    }
}

fn decode_const_value(term: Term) -> Result<ConstVal, String> {
    // A complex constant is a `{re, im}` pair.
    if let Ok((re, im)) = term.decode::<(Term, Term)>() {
        let (re, im) = (
            part_value(decode_const_value(re)?)?,
            part_value(decode_const_value(im)?)?,
        );
        return Ok(ConstVal::Complex(re, im));
    }
    if let Ok(i) = term.decode::<i64>() {
        return Ok(ConstVal::Int(i as i128));
    }
    if let Ok(u) = term.decode::<u64>() {
        return Ok(ConstVal::Int(u as i128));
    }
    if let Ok(f) = term.decode::<f64>() {
        return Ok(ConstVal::Float(f));
    }
    match term.atom_to_string().as_deref() {
        Ok("nan") => Ok(ConstVal::Float(f64::NAN)),
        Ok("infinity") => Ok(ConstVal::Float(f64::INFINITY)),
        Ok("neg_infinity") => Ok(ConstVal::Float(f64::NEG_INFINITY)),
        _ => Err(
            "constant must be a number, nan, infinity, neg_infinity or a {re, im} pair".to_string(),
        ),
    }
}

/// Bytes of a buffer of `dtype` and `shape`, or an error when the size does not
/// fit in a `long`.
fn byte_size(dtype: DType, shape: &[usize]) -> Result<usize, String> {
    let elements = codegen::checked_element_count(shape)?;
    let bytes = type_info(dtype)?.bytes;
    codegen::checked_product("the buffer size", &[bytes, elements])
        .map_err(|_| format!("a {} buffer of shape {:?} is too large", dtype, shape))
}

struct Layout {
    n_inputs: usize,
    n_captures: usize,
    n_consts: usize,
    n_external: usize,
    /// Info per slot: the externals, then one entry per decoded instruction.
    infos: Vec<SlotInfo>,
}

impl Layout {
    fn slot(&self, term: Term, defined: usize) -> Result<usize, String> {
        let (kind, index): (Term, usize) = term
            .decode()
            .map_err(|_| "ref must be a {kind, index} tuple".to_string())?;
        let kind = kind
            .atom_to_string()
            .map_err(|_| "ref kind must be an atom".to_string())?;
        let (base, limit) = match kind.as_str() {
            "input" => (0, self.n_inputs),
            "capture" => (self.n_inputs, self.n_captures),
            "const" => (self.n_inputs + self.n_captures, self.n_consts),
            "result" => (self.n_external, defined),
            other => return Err(format!("unknown ref kind {}", other)),
        };
        if index >= limit {
            return Err(format!("ref {{{}, {}}} is out of range", kind, index));
        }
        Ok(base + index)
    }
}

type WireParts<'a> = (
    Vec<Term<'a>>,
    Vec<Term<'a>>,
    Vec<Term<'a>>,
    Vec<Term<'a>>,
    Vec<Term<'a>>,
);

/// The slots the wire declares before any instruction: inputs, captures and
/// constants.
fn decode_externals(inputs: &[Term], captures: &[Term], consts: &[Term]) -> Result<Layout, String> {
    let mut infos = Vec::with_capacity(inputs.len() + captures.len() + consts.len());
    for (i, t) in inputs.iter().enumerate() {
        let info = match t.decode::<Option<(Term, Term)>>() {
            Ok(None) => SlotInfo {
                dtype: None,
                shape: Vec::new(),
                constant: None,
            },
            Ok(Some((ty, shape))) => SlotInfo::buffer(
                decode_type(ty).map_err(|e| format!("input {}: {}", i, e))?,
                decode_shape(shape).map_err(|e| format!("input {}: {}", i, e))?,
            ),
            Err(_) => return Err(format!("input {} must be {{type, shape}} or nil", i)),
        };
        infos.push(info);
    }
    for (i, t) in captures.iter().enumerate() {
        let (ty, shape): (Term, Term) = t
            .decode()
            .map_err(|_| format!("capture {} must be {{type, shape}}", i))?;
        infos.push(SlotInfo::buffer(
            decode_type(ty).map_err(|e| format!("capture {}: {}", i, e))?,
            decode_shape(shape).map_err(|e| format!("capture {}: {}", i, e))?,
        ));
    }
    for (i, t) in consts.iter().enumerate() {
        let (ty, value): (Term, Term) = t
            .decode()
            .map_err(|_| format!("constant {} must be {{type, value}}", i))?;
        let dtype = decode_type(ty).map_err(|e| format!("constant {}: {}", i, e))?;
        let value = decode_const_value(value).map_err(|e| format!("constant {}: {}", i, e))?;
        infos.push(SlotInfo {
            dtype: Some(dtype),
            shape: Vec::new(),
            constant: Some(
                encode_const(dtype, value).map_err(|e| format!("constant {}: {}", i, e))?,
            ),
        });
    }
    let (n_inputs, n_captures, n_consts) = (inputs.len(), captures.len(), consts.len());
    Ok(Layout {
        n_inputs,
        n_captures,
        n_consts,
        n_external: n_inputs + n_captures + n_consts,
        infos,
    })
}

/// The device buffers for the constant slots a step or output reads. An
/// elementwise kernel takes a constant by value instead, so those need none.
fn upload_constants(
    ctx: &DeviceCtx,
    layout: &Layout,
    steps: &[Step],
    outputs: &[usize],
) -> Result<Vec<(usize, Arc<DeviceBuffer>)>, String> {
    let const_start = layout.n_inputs + layout.n_captures;
    let mut read = vec![false; layout.n_external];
    let reads = steps
        .iter()
        .flat_map(|step| step.reads())
        .chain(outputs.iter().copied());
    for s in reads {
        if let Some(flag) = read.get_mut(s) {
            *flag = true;
        }
    }
    let mut buffers = Vec::new();
    for (s, info) in layout
        .infos
        .iter()
        .enumerate()
        .take(layout.n_external)
        .skip(const_start)
    {
        if let (true, Some(bytes)) = (read[s], &info.constant) {
            buffers.push((s, Arc::new(DeviceBuffer::create_with_data(ctx, bytes)?)));
        }
    }
    Ok(buffers)
}

impl Program {
    pub fn decode(ctx: &DeviceCtx, wire: Term) -> Result<Self, String> {
        let (inputs, captures, consts, instrs, outs): WireParts = wire.decode().map_err(|_| {
            "program must be {inputs, captures, consts, instrs, outputs}".to_string()
        })?;

        let mut layout = decode_externals(&inputs, &captures, &consts)?;

        let mut steps = Vec::with_capacity(instrs.len());
        for (i, instr) in instrs.into_iter().enumerate() {
            let step = decode_step(ctx, &mut layout, i, instr)
                .map_err(|e| format!("instruction {}: {}", i, e))?;
            steps.push(step);
        }

        let defined = steps.len();
        let outputs = outs
            .into_iter()
            .map(|t| layout.slot(t, defined))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("output: {}", e))?;

        let n_external = layout.n_external;
        let (free_after, free_first) = liveness(n_external, &steps, &outputs);
        let const_buffers = upload_constants(ctx, &layout, &steps, &outputs)?;
        let uses_flag = steps.iter().any(Step::uses_flag);

        Ok(Self {
            n_external,
            steps,
            outputs,
            free_after,
            free_first,
            const_buffers,
            uses_flag,
        })
    }

    /// Run the program. `externals` holds inputs, captures and constants in
    /// slot order; a slot nothing reads may be `None`.
    pub fn eval(
        &self,
        ctx: &DeviceCtx,
        queue: &Mutex<CommandQueue>,
        externals: Vec<Option<Arc<DeviceBuffer>>>,
    ) -> Result<Vec<Arc<DeviceBuffer>>, String> {
        if externals.len() != self.n_external {
            return Err(format!(
                "expected {} input buffers, got {}",
                self.n_external,
                externals.len()
            ));
        }

        let mut slots = self.prepare_slots(externals);
        let flag = if self.uses_flag {
            Some(DeviceBuffer::create_with_data(ctx, &[0u8; 4])?)
        } else {
            None
        };

        let on_default_queue = std::ptr::eq(queue, &ctx.queue);
        // The default queue returns without waiting. A read of an output uses the
        // default queue (`buffer_read` and `buffer_read_many` use no other), so
        // it runs after this run's commands. Any other queue ends in `finish`.
        let lazy = !self.uses_flag && on_default_queue;
        if !on_default_queue {
            // An input may be the output of an earlier run on the default
            // queue that has not finished. This queue does not order itself after
            // that queue, so wait for it first. The lock is released before the
            // run takes this queue's lock, so the two are never held together.
            lock(&ctx.queue)
                .finish()
                .map_err(|e| cl_error("Device error", e))?;
        }
        let queue = lock(queue);

        let run = self.run_steps(ctx, &queue, flag.as_ref(), &mut slots);

        // Drain the queue even after an error, before any buffer goes away.
        let finished = if lazy && run.is_ok() {
            // Flush so the device starts now; a read waits for the rest.
            queue.flush()
        } else {
            queue.finish()
        }
        .map_err(|e| cl_error("Device error", e));
        drop(queue);
        run?;
        finished?;
        if let Some(flag) = &flag {
            check_flag(ctx, flag)?;
        }

        self.outputs
            .iter()
            .map(|&s| {
                slots[s]
                    .clone()
                    .ok_or_else(|| "an output buffer was not given".to_string())
            })
            .collect()
    }

    /// The slots of a run: the externals, the shared constants, and room for
    /// each step's result. Slots nothing reads are dropped at once.
    fn prepare_slots(
        &self,
        externals: Vec<Option<Arc<DeviceBuffer>>>,
    ) -> Vec<Option<Arc<DeviceBuffer>>> {
        let mut slots = externals;
        slots.resize(self.n_external + self.steps.len(), None);
        for (s, buf) in &self.const_buffers {
            slots[*s] = Some(buf.clone());
        }
        for &s in &self.free_first {
            slots[s] = None;
        }
        slots
    }

    /// Enqueue every step in order, with no wait between. OpenCL keeps a buffer
    /// alive until every queued command that uses it finishes, so dropping a slot
    /// at its last reader is safe.
    fn run_steps(
        &self,
        ctx: &DeviceCtx,
        queue: &CommandQueue,
        flag: Option<&DeviceBuffer>,
        slots: &mut [Option<Arc<DeviceBuffer>>],
    ) -> Result<(), String> {
        for (i, step) in self.steps.iter().enumerate() {
            match step {
                Step::Alias { src, out } => slots[*out] = slots[*src].clone(),
                Step::Launch(launch) => launch.run(ctx, queue, flag, slots)?,
            }
            for &s in &self.free_after[i] {
                slots[s] = None;
            }
        }
        Ok(())
    }
}

/// Reads the error flag after a run and turns a nonzero code into an error.
fn check_flag(ctx: &DeviceCtx, flag: &DeviceBuffer) -> Result<(), String> {
    let bytes = flag.read(ctx, 4)?;
    let code = i32::from_ne_bytes(bytes.try_into().map_err(|_| "short flag read")?);
    if code != 0 {
        return Err(codegen::indexing::error_message(code));
    }
    Ok(())
}

impl Launch {
    fn run(
        &self,
        ctx: &DeviceCtx,
        queue: &CommandQueue,
        flag: Option<&DeviceBuffer>,
        slots: &mut [Option<Arc<DeviceBuffer>>],
    ) -> Result<(), String> {
        let out_buf = Arc::new(DeviceBuffer::create(ctx, self.out_bytes)?);
        // An empty output needs no launch. Codegen still builds the kernels, with
        // global size clamped to 1.
        if self.out_bytes > 0 {
            let scratch = self
                .scratch
                .iter()
                .map(|&n| DeviceBuffer::create(ctx, n))
                .collect::<Result<Vec<_>, _>>()?;
            for pass in &self.passes {
                pass.enqueue(queue, slots, &out_buf, &scratch, flag)?;
            }
        }
        slots[self.out] = Some(out_buf);
        Ok(())
    }
}

impl Pass {
    fn enqueue(
        &self,
        queue: &CommandQueue,
        slots: &[Option<Arc<DeviceBuffer>>],
        out: &DeviceBuffer,
        scratch: &[DeviceBuffer],
        flag: Option<&DeviceBuffer>,
    ) -> Result<(), String> {
        // Held from the first `set_arg` to the enqueue: the kernel object's
        // arguments are one set, and another queue may share this object.
        let _launch = lock(&self.kernel.launch);
        let mut exec = ExecuteKernel::new(&self.kernel.kernel);
        for a in &self.args {
            // SAFETY: `set_arg` reads `size_of` the value it is given. Each
            // value has the type the kernel parameter has: a `cl_mem` for a
            // buffer, and for a scalar the bytes of one `long`, `int` or
            // element the parameter declares. Generated kernels have this by
            // construction (codegen writes the parameters and `KernelArg`s
            // from one table).
            let buf: &DeviceBuffer = match a {
                Arg::Scalar(bytes) => {
                    unsafe { set_scalar(&mut exec, bytes)? };
                    continue;
                }
                Arg::Slot(s) => slots[*s]
                    .as_deref()
                    .ok_or_else(|| "an input buffer the program reads was not given".to_string())?,
                Arg::Out => out,
                Arg::Scratch(n) => scratch
                    .get(*n)
                    .ok_or_else(|| format!("scratch buffer {} was not planned", n))?,
                Arg::Table(t) => t,
                Arg::ErrorFlag => flag.ok_or("the run has no error flag")?,
            };
            unsafe { exec.set_arg(&buf.buffer.get()) };
        }
        exec.set_global_work_sizes(&self.global);
        if !self.local.is_empty() {
            exec.set_local_work_sizes(&self.local);
        }
        // SAFETY: every argument was set above, and each buffer is alive (the
        // slots, scratch and flag outlive this call, and OpenCL holds a buffer
        // until the command that uses it ends). The event is dropped: `finish`
        // or a read of an output waits for the command.
        unsafe {
            exec.enqueue_nd_range(queue)
                .map_err(|e| cl_error("Failed to enqueue kernel", e))?;
        }
        Ok(())
    }
}

fn liveness(n_external: usize, steps: &[Step], outputs: &[usize]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let total = n_external + steps.len();
    let mut last_read: Vec<Option<usize>> = vec![None; total];
    for (i, step) in steps.iter().enumerate() {
        for s in step.reads() {
            last_read[s] = Some(i);
        }
    }
    let is_output = |s: usize| outputs.contains(&s);

    let mut free_after = vec![Vec::new(); steps.len()];
    let mut free_first = Vec::new();
    for s in 0..total {
        if is_output(s) {
            continue;
        }
        match (last_read[s], s >= n_external) {
            (Some(i), _) => free_after[i].push(s),
            (None, true) => free_after[s - n_external].push(s),
            (None, false) => free_first.push(s),
        }
    }
    (free_after, free_first)
}

/// `bytes` as an array of `N` bytes.
fn array<const N: usize>(bytes: &[u8]) -> Result<[u8; N], String> {
    bytes
        .try_into()
        .map_err(|_| format!("scalar of {} bytes is not {} bytes", bytes.len(), N))
}

/// Set a scalar argument from the bytes of one element.
///
/// # Safety
/// The next argument of the kernel must be a scalar parameter of
/// `bytes.len()` bytes, the size `set_arg` reads from the value it is given.
unsafe fn set_scalar(exec: &mut ExecuteKernel, bytes: &[u8]) -> Result<(), String> {
    match bytes.len() {
        1 => exec.set_arg(&bytes[0]),
        2 => exec.set_arg(&u16::from_ne_bytes(array(bytes)?)),
        4 => exec.set_arg(&u32::from_ne_bytes(array(bytes)?)),
        8 => exec.set_arg(&u64::from_ne_bytes(array(bytes)?)),
        16 => exec.set_arg(&u128::from_ne_bytes(array(bytes)?)),
        n => return Err(format!("scalar of {} bytes is not supported", n)),
    };
    Ok(())
}

/// An instruction after its operands and attrs are decoded.
struct Decoded {
    op: String,
    operands: Vec<usize>,
    out_dtype: DType,
    out_shape: Vec<usize>,
    attrs: Vec<Attr>,
    /// The slot the instruction defines.
    out: usize,
}

fn decode_step(
    ctx: &DeviceCtx,
    layout: &mut Layout,
    index: usize,
    instr: Term,
) -> Result<Step, String> {
    let (op, operands, out_type, out_shape, attrs): (Term, Vec<Term>, Term, Term, Vec<Term>) =
        instr.decode().map_err(|_| {
            "instruction must be {op, operands, out_type, out_shape, attrs}".to_string()
        })?;
    let op = op
        .atom_to_string()
        .map_err(|_| "op must be an atom".to_string())?;
    let operands = operands
        .into_iter()
        .map(|t| layout.slot(t, index))
        .collect::<Result<Vec<_>, _>>()?;
    let attrs = attrs
        .into_iter()
        .map(decode_attr)
        .collect::<Result<Vec<_>, _>>()?;
    let out_dtype = decode_type(out_type)?;
    let out_shape = decode_shape(out_shape)?;
    let out = layout.n_external + index;
    // Every instruction defines exactly one slot.
    layout
        .infos
        .push(SlotInfo::buffer(out_dtype, out_shape.clone()));
    let d = Decoded {
        op,
        operands,
        out_dtype,
        out_shape,
        attrs,
        out,
    };
    route(ctx, layout, d)
}

/// Picks the decoder for the op: a codegen family or an alias.
fn route(ctx: &DeviceCtx, layout: &Layout, d: Decoded) -> Result<Step, String> {
    let out_bytes = byte_size(d.out_dtype, &d.out_shape)?;
    let expect = |n: usize| -> Result<(), String> {
        if d.operands.len() == n {
            Ok(())
        } else {
            Err(format!(
                "{} takes {} operands, got {}",
                d.op,
                n,
                d.operands.len()
            ))
        }
    };
    let alias_of = |src: usize| -> Result<Step, String> {
        let info = &layout.infos[src];
        let in_bytes = byte_size(info.dtype()?, &info.shape)?;
        if in_bytes != out_bytes {
            return Err(format!(
                "{} changes the byte size from {} to {}",
                d.op, in_bytes, out_bytes
            ));
        }
        Ok(Step::Alias { src, out: d.out })
    };

    match d.op.as_str() {
        name if codegen::is_movement(name)
            || codegen::is_reduction(name)
            || codegen::is_scan(name)
            || codegen::is_window(name)
            || codegen::is_sort(name)
            || codegen::is_indexing(name)
            || codegen::is_linalg(name)
            || codegen::is_fft(name)
            || codegen::is_gemm(name) =>
        {
            launch_generated(ctx, layout, &d, out_bytes)
        }
        name if codegen::is_elementwise(name) => {
            // `as_type` to the same type moves no data.
            if name == "as_type" && expect(1).is_ok() {
                let info = &layout.infos[d.operands[0]];
                if info.dtype == Some(d.out_dtype) && info.shape == d.out_shape {
                    return alias_of(d.operands[0]);
                }
            }
            launch_generated(ctx, layout, &d, out_bytes)
        }
        "bitcast" | "reshape" | "squeeze" => {
            expect(1)?;
            alias_of(d.operands[0])
        }
        other => Err(format!("unknown op {}", other)),
    }
}

fn launch_generated(
    ctx: &DeviceCtx,
    layout: &Layout,
    d: &Decoded,
    out_bytes: usize,
) -> Result<Step, String> {
    let mut ops = Vec::with_capacity(d.operands.len());
    for &o in &d.operands {
        let info = &layout.infos[o];
        ops.push(Operand {
            dtype: info.dtype()?,
            shape: info.shape.clone(),
            constant: info.constant.clone(),
        });
    }
    let instr = Instr {
        op: d.op.clone(),
        operands: ops,
        out: d.out_dtype,
        out_shape: d.out_shape.clone(),
        attrs: d.attrs.clone(),
    };
    let plan = codegen::generate_plan(&instr, &ctx.caps, &ctx.limits)?;
    plan_step(ctx, &d.operands, plan, d.out, out_bytes)
}

/// Build the kernels of a plan and the launch step that runs them.
fn plan_step(
    ctx: &DeviceCtx,
    operands: &[usize],
    plan: codegen::Plan,
    out: usize,
    out_bytes: usize,
) -> Result<Step, String> {
    let mut passes = Vec::with_capacity(plan.passes.len());
    // A table that several passes share (one `Arc`) is uploaded once.
    let mut tables: Vec<(Arc<[u8]>, Arc<DeviceBuffer>)> = Vec::new();
    for spec in plan.passes {
        let kernel = kernel::cached(ctx, &spec.source, &spec.entry, &spec.build_options)?;
        let mut args = Vec::with_capacity(spec.args.len());
        for a in spec.args {
            args.push(match a {
                KernelArg::Operand(k) => Arg::Slot(*operands.get(k).ok_or_else(|| {
                    format!("the kernel reads operand {} of {}", k, operands.len())
                })?),
                KernelArg::Scalar(bytes) => Arg::Scalar(bytes),
                KernelArg::Output => Arg::Out,
                KernelArg::Scratch(n) => {
                    if n >= plan.scratch.len() {
                        return Err(format!(
                            "the kernel reads scratch buffer {} of {}",
                            n,
                            plan.scratch.len()
                        ));
                    }
                    Arg::Scratch(n)
                }
                KernelArg::ErrorFlag => Arg::ErrorFlag,
                KernelArg::Table(bytes) => {
                    let buf = match tables.iter().find(|(b, _)| Arc::ptr_eq(b, &bytes)) {
                        Some((_, buf)) => buf.clone(),
                        None => {
                            let buf = Arc::new(DeviceBuffer::create_with_data(ctx, &bytes)?);
                            tables.push((bytes, buf.clone()));
                            buf
                        }
                    };
                    Arg::Table(buf)
                }
            });
        }
        kernel.expect_args(args.len())?;
        passes.push(Pass {
            kernel,
            args,
            global: spec.global,
            local: spec.local,
        });
    }
    Ok(Step::Launch(Launch {
        passes,
        scratch: plan.scratch,
        out,
        out_bytes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::test_support::{device, ints};
    use crate::codegen::types::Kind;
    use std::sync::Weak;

    #[test]
    fn byte_sizes_that_overflow_name_the_buffer() {
        let f32 = DType::new(Kind::F, 32);
        assert_eq!(byte_size(f32, &[3, 4]).unwrap(), 48);
        assert_eq!(byte_size(f32, &[0, 1 << 40]).unwrap(), 0);
        let err = byte_size(f32, &[1 << 40, 1 << 40]).unwrap_err();
        assert!(err.contains("too many elements"), "{err}");
        // The element count fits in a long, the byte count does not.
        let err = byte_size(DType::new(Kind::C, 128), &[1usize << 62]).unwrap_err();
        assert!(err.contains("c128") && err.contains("too large"), "{err}");
    }

    #[test]
    fn scalar_bytes_of_the_wrong_width_are_errors() {
        assert_eq!(array::<4>(&[1, 2, 3, 4]).unwrap(), [1, 2, 3, 4]);
        assert!(array::<8>(&[1, 2, 3, 4]).unwrap_err().contains("4 bytes"));
    }

    #[test]
    fn a_complex_part_is_a_real_number() {
        assert_eq!(part_value(ConstVal::Int(3)).unwrap(), 3.0);
        assert_eq!(part_value(ConstVal::Float(1.5)).unwrap(), 1.5);
        assert!(part_value(ConstVal::Complex(1.0, 2.0)).is_err());
    }

    // Leak checks. Each test runs a program on a device of its own and counts the
    // `Arc` handles of the buffers it passed in and got back. A buffer that
    // `eval` keeps alive after it returns shows as a count above what the test
    // holds, or as a `Weak` that still upgrades after the test drops every handle.
    // The checks see buffers that cross the `eval` boundary only: scratch
    // buffers and intermediates die inside `eval`.

    const F32: DType = DType::new(Kind::F, 32);

    /// An instruction by operand slots: op, operands, out type, out shape, attrs.
    type Op<'a> = (&'a str, Vec<usize>, DType, Vec<usize>, Vec<Attr>);

    /// A program built the way `decode` builds one, without a wire term: each
    /// instruction goes through `route`, so the alias or launch choice and the
    /// kernels are the ones a decoded program has. Inputs come first, then
    /// scalar constants, then one slot per instruction.
    fn program(
        ctx: &DeviceCtx,
        inputs: &[Vec<usize>],
        consts: Vec<(DType, ConstVal)>,
        ops: Vec<Op>,
        outputs: Vec<usize>,
    ) -> Program {
        let typed: Vec<_> = inputs.iter().map(|shape| (F32, shape.clone())).collect();
        program_typed(ctx, &typed, consts, ops, outputs)
    }

    /// `program` with a type for each input.
    fn program_typed(
        ctx: &DeviceCtx,
        inputs: &[(DType, Vec<usize>)],
        consts: Vec<(DType, ConstVal)>,
        ops: Vec<Op>,
        outputs: Vec<usize>,
    ) -> Program {
        let mut infos: Vec<SlotInfo> = inputs
            .iter()
            .map(|(dtype, shape)| SlotInfo::buffer(*dtype, shape.clone()))
            .collect();
        let n_consts = consts.len();
        for (dtype, value) in consts {
            infos.push(SlotInfo {
                dtype: Some(dtype),
                shape: Vec::new(),
                constant: Some(encode_const(dtype, value).unwrap()),
            });
        }
        let n_external = infos.len();
        let mut layout = Layout {
            n_inputs: inputs.len(),
            n_captures: 0,
            n_consts,
            n_external,
            infos,
        };
        let mut steps = Vec::new();
        for (i, (op, operands, out_dtype, out_shape, attrs)) in ops.into_iter().enumerate() {
            layout
                .infos
                .push(SlotInfo::buffer(out_dtype, out_shape.clone()));
            let d = Decoded {
                op: op.to_string(),
                operands,
                out_dtype,
                out_shape,
                attrs,
                out: n_external + i,
            };
            steps.push(route(ctx, &layout, d).unwrap());
        }
        let (free_after, free_first) = liveness(n_external, &steps, &outputs);
        let const_buffers = upload_constants(ctx, &layout, &steps, &outputs).unwrap();
        let uses_flag = steps.iter().any(Step::uses_flag);
        Program {
            n_external,
            steps,
            outputs,
            free_after,
            free_first,
            const_buffers,
            uses_flag,
        }
    }

    fn upload(ctx: &DeviceCtx, values: &[f32]) -> Arc<DeviceBuffer> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        Arc::new(DeviceBuffer::create_with_data(ctx, &bytes).unwrap())
    }

    fn download(ctx: &DeviceCtx, buf: &DeviceBuffer) -> Vec<f32> {
        let bytes = buf.read(ctx, buf.size).unwrap();
        let (chunks, rest) = bytes.as_chunks::<4>();
        assert!(rest.is_empty());
        chunks.iter().map(|c| f32::from_ne_bytes(*c)).collect()
    }

    fn gone<T>(weak: &Weak<T>) -> bool {
        weak.upgrade().is_none()
    }

    fn is_launch(step: &Step) -> bool {
        matches!(step, Step::Launch(_))
    }

    fn is_alias(step: &Step) -> bool {
        matches!(step, Step::Alias { .. })
    }

    /// Runs `p` `runs` times on fresh inputs holding `values`, and checks after
    /// each run that `eval` kept no handle: every input and the single output
    /// have a count of one, and every buffer is gone once the test drops it.
    /// Returns the output values of the last run.
    fn run_and_count(ctx: &DeviceCtx, p: &Program, values: &[Vec<f32>], runs: usize) -> Vec<f32> {
        let mut weaks = Vec::new();
        let mut last = Vec::new();
        for _ in 0..runs {
            let inputs: Vec<_> = values.iter().map(|v| upload(ctx, v)).collect();
            weaks.extend(inputs.iter().map(Arc::downgrade));
            let externals = inputs.iter().map(|b| Some(b.clone())).collect();
            let mut outs = p.eval(ctx, &ctx.queue, externals).unwrap();
            for b in &inputs {
                assert_eq!(Arc::strong_count(b), 1, "an input kept a handle");
            }
            assert_eq!(outs.len(), 1);
            let out = outs.pop().unwrap();
            assert_eq!(Arc::strong_count(&out), 1, "the output has a second handle");
            let out_weak = Arc::downgrade(&out);
            // The read waits for the queue, so no command still holds the output.
            last = download(ctx, &out);
            lock(&ctx.queue).finish().unwrap();
            // Seen on Apple only: a driver may hold a reference while the buffer
            // is bound as a kernel argument, so this count can read 2 elsewhere.
            assert_eq!(out.buffer.reference_count().unwrap(), 1);
            drop(out);
            assert!(gone(&out_weak), "the output outlived its last handle");
            weaks.push(out_weak);
            drop(inputs);
            assert!(weaks.iter().all(gone), "a buffer outlived its last handle");
        }
        last
    }

    #[test]
    fn a_launch_and_an_alias_return_buffers_they_release() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        // add launches a kernel; reshape shares its output buffer. The checks
        // cover the inputs and the output that cross `eval`, not the buffers
        // inside it.
        let ops: Vec<Op> = vec![
            ("add", vec![0, 1], F32, vec![4], vec![]),
            ("reshape", vec![2], F32, vec![2, 2], vec![]),
        ];
        let p = program(&ctx, &[vec![4], vec![4]], vec![], ops, vec![3]);
        assert!(is_launch(&p.steps[0]) && is_alias(&p.steps[1]));
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![10.0, 20.0, 30.0, 40.0];
        let out = run_and_count(&ctx, &p, &[a, b], 100);
        assert_eq!(out, [11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn a_multi_pass_program_returns_buffers_it_releases() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        // The plan assertions show the sum uses scratch buffers over several
        // passes. The checks cover the input and the output that cross `eval`;
        // the scratch buffers die inside it and no check sees them.
        let ops: Vec<Op> = vec![("sum", vec![0], F32, vec![2], ints(&[1]))];
        let p = program(&ctx, &[vec![2, 100_000]], vec![], ops, vec![1]);
        match &p.steps[0] {
            Step::Launch(l) => {
                assert!(!l.scratch.is_empty(), "the sum has no scratch buffer");
                assert!(l.passes.len() > 1, "the sum has one pass");
            }
            Step::Alias { .. } => panic!("the sum is an alias"),
        }
        let out = run_and_count(&ctx, &p, &[vec![1.0; 200_000]], 20);
        assert_eq!(out, [100_000.0, 100_000.0]);
    }

    #[test]
    fn outputs_that_share_a_buffer_count_each_handle() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        let ops: Vec<Op> = vec![
            ("add", vec![0, 1], F32, vec![4], vec![]),
            ("reshape", vec![2], F32, vec![2, 2], vec![]),
        ];
        // Both the launch output and its alias leave the program.
        let p = program(&ctx, &[vec![4], vec![4]], vec![], ops, vec![2, 3]);
        assert!(is_launch(&p.steps[0]) && is_alias(&p.steps[1]));
        let a = upload(&ctx, &[1.0; 4]);
        let b = upload(&ctx, &[2.0; 4]);
        let outs = p
            .eval(&ctx, &ctx.queue, vec![Some(a.clone()), Some(b.clone())])
            .unwrap();
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(Arc::strong_count(&b), 1);
        let [first, second]: [Arc<DeviceBuffer>; 2] = outs.try_into().ok().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(Arc::strong_count(&first), 2);
        let weak = Arc::downgrade(&first);
        drop(first);
        assert!(!gone(&weak), "one handle is left");
        assert_eq!(Arc::strong_count(&second), 1);
        drop(second);
        assert!(gone(&weak), "the buffer outlived both outputs");
    }

    #[test]
    fn an_input_returned_as_output_keeps_one_extra_handle() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        let p = program(&ctx, &[vec![4]], vec![], vec![], vec![0]);
        let a = upload(&ctx, &[1.0; 4]);
        let weak = Arc::downgrade(&a);
        let mut outs = p.eval(&ctx, &ctx.queue, vec![Some(a.clone())]).unwrap();
        let out = outs.pop().unwrap();
        assert!(Arc::ptr_eq(&a, &out));
        assert_eq!(Arc::strong_count(&a), 2);
        drop(out);
        assert_eq!(Arc::strong_count(&a), 1);
        drop(a);
        assert!(gone(&weak));
    }

    #[test]
    fn a_constant_buffer_belongs_to_the_program() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        // An alias reads the constant as a buffer; elementwise and movement
        // kernels take a constant by value and would leave `const_buffers` empty.
        let consts = vec![(F32, ConstVal::Float(2.0))];
        let ops: Vec<Op> = vec![("reshape", vec![0], F32, vec![1], vec![])];
        let p = program(&ctx, &[], consts, ops, vec![1]);
        assert!(is_alias(&p.steps[0]));
        assert!(!p.const_buffers.is_empty());
        let (_, shared) = &p.const_buffers[0];
        let weak = Arc::downgrade(shared);
        assert_eq!(Arc::strong_count(shared), 1);
        for _ in 0..3 {
            let mut outs = p.eval(&ctx, &ctx.queue, vec![None]).unwrap();
            let out = outs.pop().unwrap();
            assert!(Arc::ptr_eq(&p.const_buffers[0].1, &out));
            assert_eq!(Arc::strong_count(&out), 2);
            assert_eq!(download(&ctx, &out), [2.0]);
            drop(out);
            assert_eq!(Arc::strong_count(&p.const_buffers[0].1), 1);
        }
        drop(p);
        assert!(gone(&weak), "the constant outlived the program");
    }

    #[test]
    fn a_failed_run_releases_the_inputs_it_got() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        // The sum reads a missing input, after `eval` made its output and scratch
        // buffers. The add never runs, but `x` is in the slots.
        let ops: Vec<Op> = vec![
            ("sum", vec![1], F32, vec![2], ints(&[1])),
            ("add", vec![0, 0], F32, vec![4], vec![]),
        ];
        let p = program(&ctx, &[vec![4], vec![2, 100_000]], vec![], ops, vec![3]);
        match &p.steps[0] {
            Step::Launch(l) => assert!(!l.scratch.is_empty() && l.passes.len() > 1),
            Step::Alias { .. } => panic!("the sum is an alias"),
        }
        assert!(is_launch(&p.steps[1]));
        let x = upload(&ctx, &[1.0; 4]);
        let weak = Arc::downgrade(&x);
        for _ in 0..20 {
            let err = match p.eval(&ctx, &ctx.queue, vec![Some(x.clone()), None]) {
                Ok(_) => panic!("a missing input did not fail the run"),
                Err(e) => e,
            };
            assert!(err.contains("was not given"), "{err}");
            assert_eq!(Arc::strong_count(&x), 1, "a failed run kept the input");
        }
        drop(x);
        assert!(gone(&weak));
    }

    // Kernel cache checks. Each test builds programs on a device of its own, so
    // the cache starts empty and the counts do not depend on test order. One
    // `Arc` in the cache means one build: `kernel::cached` is the only caller of
    // `CompiledKernel::compile`. The map size alone misses a lookup that is
    // skipped but still inserts, so each test also compares `Arc` identity.

    /// The kernel of a one-launch, one-pass program. It borrows, so it adds no
    /// handle to the counts the tests read.
    fn kernel_of(p: &Program) -> &Arc<CompiledKernel> {
        match &p.steps[0] {
            Step::Launch(l) => {
                assert_eq!(l.passes.len(), 1, "the program has more than one pass");
                &l.passes[0].kernel
            }
            Step::Alias { .. } => panic!("the first step is an alias"),
        }
    }

    /// The bytes of every scalar argument of the first pass.
    fn scalars(p: &Program) -> Vec<Vec<u8>> {
        match &p.steps[0] {
            Step::Launch(l) => l.passes[0]
                .args
                .iter()
                .filter_map(|a| match a {
                    Arg::Scalar(bytes) => Some(bytes.clone()),
                    _ => None,
                })
                .collect(),
            Step::Alias { .. } => panic!("the first step is an alias"),
        }
    }

    fn cache_len(ctx: &DeviceCtx) -> usize {
        lock(&ctx.kernels).len()
    }

    #[test]
    fn reduce_with_an_add_body_shares_the_kernel_of_sum() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        // A body of one op, `add(v0, v1)`, then the axes: the sum written out.
        let body = vec![
            Attr::Int(1),
            Attr::Atom("add".to_string()),
            Attr::Int(0),
            Attr::Int(1),
            Attr::Int(1),
        ];
        let sum: Vec<Op> = vec![("sum", vec![0], F32, vec![3], ints(&[1]))];
        let reduce: Vec<Op> = vec![("reduce", vec![0], F32, vec![3], body)];
        assert_eq!(cache_len(&ctx), 0);
        let a = program(&ctx, &[vec![3, 100]], vec![], sum, vec![1]);
        assert_eq!(cache_len(&ctx), 1);
        let b = program(&ctx, &[vec![3, 100]], vec![], reduce, vec![1]);
        assert_eq!(cache_len(&ctx), 1, "the reduce built a second kernel");
        assert!(Arc::ptr_eq(kernel_of(&a), kernel_of(&b)));
        // The map, the sum program and the reduce program.
        assert_eq!(Arc::strong_count(kernel_of(&a)), 3);
        // Row `r` holds `r + 1` a hundred times.
        let values: Vec<f32> = (0..300).map(|i| (i / 100 + 1) as f32).collect();
        let want = [100.0, 200.0, 300.0];
        assert_eq!(
            run_and_count(&ctx, &a, std::slice::from_ref(&values), 1),
            want
        );
        assert_eq!(
            run_and_count(&ctx, &b, std::slice::from_ref(&values), 1),
            want
        );
        drop(a);
        assert_eq!(Arc::strong_count(kernel_of(&b)), 2);
    }

    #[test]
    fn a_constant_value_does_not_change_the_kernel() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        let build = |v: f64| {
            let ops: Vec<Op> = vec![("multiply", vec![0, 1], F32, vec![4], vec![])];
            let consts = vec![(F32, ConstVal::Float(v))];
            program(&ctx, &[vec![4]], consts, ops, vec![2])
        };
        let a = build(1.0);
        let b = build(7.5);
        assert_eq!(cache_len(&ctx), 1, "a constant value built a second kernel");
        assert!(Arc::ptr_eq(kernel_of(&a), kernel_of(&b)));
        // The programs differ in the scalar they pass, not in the kernel.
        assert_ne!(scalars(&a), scalars(&b));
        // A shared kernel keeps each program's own constant. The constant is the
        // second external slot, and `eval` takes `None` for it.
        let run = |p: &Program| {
            let x = upload(&ctx, &[1.0, 2.0, 3.0, 4.0]);
            let mut outs = p.eval(&ctx, &ctx.queue, vec![Some(x), None]).unwrap();
            download(&ctx, &outs.pop().unwrap())
        };
        assert_eq!(run(&a), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(run(&b), [7.5, 15.0, 22.5, 30.0]);
    }

    #[test]
    fn a_different_source_builds_a_second_kernel() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        let build = |op: &str| {
            let ops: Vec<Op> = vec![(op, vec![0, 1], F32, vec![4], vec![])];
            program(&ctx, &[vec![4], vec![4]], vec![], ops, vec![2])
        };
        let add = build("add");
        assert_eq!(cache_len(&ctx), 1);
        let multiply = build("multiply");
        assert_eq!(cache_len(&ctx), 2);
        assert!(!Arc::ptr_eq(kernel_of(&add), kernel_of(&multiply)));
        // The first source is in the cache again: a hit, not a third build.
        let again = build("add");
        assert_eq!(cache_len(&ctx), 2);
        assert!(Arc::ptr_eq(kernel_of(&add), kernel_of(&again)));
    }

    #[test]
    fn different_build_options_build_a_second_kernel() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        // The source does not build without `VAL`, so each build option string
        // makes a different kernel, not a second copy of one.
        let source = "__kernel void k(__global int *o) { o[0] = VAL; }";
        let one = kernel::cached(&ctx, source, "k", "-DVAL=1").unwrap();
        assert_eq!(cache_len(&ctx), 1);
        let two = kernel::cached(&ctx, source, "k", "-DVAL=2").unwrap();
        assert_eq!(cache_len(&ctx), 2, "the options did not change the key");
        assert!(!Arc::ptr_eq(&one, &two));
        // The first options are in the cache again: a hit, not a third build.
        let again = kernel::cached(&ctx, source, "k", "-DVAL=1").unwrap();
        assert_eq!(cache_len(&ctx), 2);
        assert!(Arc::ptr_eq(&one, &again));
        // Each kernel returns the value its options set.
        let run = |k: &CompiledKernel| {
            let out = DeviceBuffer::create(&ctx, 4).unwrap();
            let _launch = lock(&k.launch);
            let mut exec = ExecuteKernel::new(&k.kernel);
            // SAFETY: the kernel declares one `__global int *` parameter, set
            // here to a live 4-byte buffer. The read below waits for the run.
            unsafe {
                exec.set_arg(&out.buffer.get())
                    .set_global_work_size(1)
                    .enqueue_nd_range(&lock(&ctx.queue))
                    .unwrap();
            }
            let bytes = out.read(&ctx, 4).unwrap();
            i32::from_ne_bytes(bytes.try_into().unwrap())
        };
        assert_eq!(run(&one), 1);
        assert_eq!(run(&two), 2);
    }

    #[test]
    fn a_cache_hit_returns_the_cached_kernel() {
        let Some(ctx) = device() else {
            eprintln!("no OpenCL device: skipped");
            return;
        };
        let ops: Vec<Op> = vec![("add", vec![0, 1], F32, vec![4], vec![])];
        let p = program(&ctx, &[vec![4], vec![4]], vec![], ops, vec![2]);
        // `cached` takes the lock, so the guard must end before the call.
        let key = lock(&ctx.kernels).keys().next().unwrap().clone();
        let before = Arc::strong_count(kernel_of(&p));
        // The map and the program.
        assert_eq!(before, 2);
        let k = kernel::cached(&ctx, &key.0, &key.1, &key.2).unwrap();
        assert!(Arc::ptr_eq(&k, kernel_of(&p)));
        assert_eq!(cache_len(&ctx), 1);
        assert_eq!(Arc::strong_count(&k), before + 1);
        // A source that does not build adds nothing to the cache.
        assert!(kernel::cached(&ctx, "garbage", "k", "").is_err());
        assert_eq!(cache_len(&ctx), 1);
    }

    // Result checks. Each test runs a decoded-style program on a device and
    // compares the output with a literal or with a host model written from the
    // op's definition. Inputs hold the cases a wrong formula gets wrong: NaN,
    // signed zero, ties, and shift counts at and past the width.
    mod results {
        use super::*;

        const BF16: DType = DType::new(Kind::Bf, 16);
        const S8: DType = DType::new(Kind::S, 8);
        const U8: DType = DType::new(Kind::U, 8);
        const S32: DType = DType::new(Kind::S, 32);
        const U32: DType = DType::new(Kind::U, 32);

        fn f32_bytes(v: &[f32]) -> Vec<u8> {
            v.iter().flat_map(|x| x.to_ne_bytes()).collect()
        }

        fn i32_bytes(v: &[i32]) -> Vec<u8> {
            v.iter().flat_map(|x| x.to_ne_bytes()).collect()
        }

        /// One run of `p` on inputs of these bytes: the bytes of its first output.
        /// The constants after the inputs take `None`, as `eval` wants.
        fn run_bytes(ctx: &DeviceCtx, p: &Program, inputs: &[Vec<u8>]) -> Vec<u8> {
            let mut bufs: Vec<_> = inputs
                .iter()
                .map(|b| Some(Arc::new(DeviceBuffer::create_with_data(ctx, b).unwrap())))
                .collect();
            bufs.resize(p.n_external, None);
            let outs = p.eval(ctx, &ctx.queue, bufs).unwrap();
            outs[0].read(ctx, outs[0].size).unwrap()
        }

        fn run_f32(ctx: &DeviceCtx, p: &Program, inputs: &[Vec<f32>]) -> Vec<f32> {
            let bytes: Vec<Vec<u8>> = inputs.iter().map(|v| f32_bytes(v)).collect();
            let out = run_bytes(ctx, p, &bytes);
            let (chunks, rest) = out.as_chunks::<4>();
            assert!(rest.is_empty());
            chunks.iter().map(|c| f32::from_ne_bytes(*c)).collect()
        }

        /// Equal bit for bit, except that any NaN equals any NaN. A failure names
        /// the first cell that differs.
        fn assert_same(got: &[f32], want: &[f32]) {
            assert_eq!(got.len(), want.len(), "the lengths differ");
            let differs =
                |(g, w): &(&f32, &f32)| !((g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits());
            if let Some((i, (g, w))) = got.iter().zip(want).enumerate().find(|(_, p)| differs(p)) {
                panic!(
                    "cell {i}: got {g:?} ({:#x}), want {w:?} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }

        /// Equal cell by cell. A failure names the first cell that differs and
        /// the inputs `case` shows for it.
        fn assert_cells<T: PartialEq + std::fmt::Debug>(
            got: &[T],
            want: &[T],
            case: impl Fn(usize) -> String,
        ) {
            assert_eq!(got.len(), want.len(), "the lengths differ");
            if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                panic!("{}: got {:?}, want {:?}", case(i), got[i], want[i]);
            }
        }

        #[test]
        fn clip_sends_nan_to_the_lower_bound() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let consts = vec![(F32, ConstVal::Float(-1.0)), (F32, ConstVal::Float(1.0))];
            let ops: Vec<Op> = vec![("clip", vec![0, 1, 2], F32, vec![6], vec![])];
            let p = program(&ctx, &[vec![6]], consts, ops, vec![3]);
            let x = vec![f32::NAN, 5.0, -5.0, 0.5, f32::INFINITY, f32::NEG_INFINITY];
            let got = run_f32(&ctx, &p, &[x]);
            assert_same(&got, &[-1.0, 1.0, -1.0, 0.5, 1.0, -1.0]);
        }

        #[test]
        fn max_and_min_return_nan_when_either_side_is_nan() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            for op in ["max", "min"] {
                let ops: Vec<Op> = vec![(op, vec![0, 1], F32, vec![2], vec![])];
                let p = program(&ctx, &[vec![2], vec![2]], vec![], ops, vec![2]);
                let got = run_f32(&ctx, &p, &[vec![f32::NAN, 1.0], vec![2.0, f32::NAN]]);
                assert!(got.iter().all(|v| v.is_nan()), "{op}: {got:?}");
            }
            // Without NaN the ops pick the larger and the smaller value.
            let ops: Vec<Op> = vec![
                ("max", vec![0, 1], F32, vec![3], vec![]),
                ("min", vec![0, 1], F32, vec![3], vec![]),
            ];
            let p = program(&ctx, &[vec![3], vec![3]], vec![], ops.clone(), vec![2]);
            let a = vec![1.0, -3.0, 4.0];
            let b = vec![2.0, -4.0, 4.0];
            assert_same(
                &run_f32(&ctx, &p, &[a.clone(), b.clone()]),
                &[2.0, -3.0, 4.0],
            );
            let p = program(&ctx, &[vec![3], vec![3]], vec![], ops, vec![3]);
            assert_same(&run_f32(&ctx, &p, &[a, b]), &[1.0, -4.0, 4.0]);
        }

        #[test]
        fn sign_keeps_nan_and_signed_zero() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let ops: Vec<Op> = vec![("sign", vec![0], F32, vec![6], vec![])];
            let p = program(&ctx, &[vec![6]], vec![], ops, vec![1]);
            let x = vec![-2.5, 0.0, -0.0, f32::NAN, 3.0, f32::INFINITY];
            let got = run_f32(&ctx, &p, &[x]);
            assert_same(&got, &[-1.0, 0.0, -0.0, f32::NAN, 1.0, 1.0]);
        }

        #[test]
        fn round_sends_ties_away_from_zero() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let ops: Vec<Op> = vec![("round", vec![0], F32, vec![8], vec![])];
            let p = program(&ctx, &[vec![8]], vec![], ops, vec![1]);
            let x = vec![0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49, -2.51];
            let got = run_f32(&ctx, &p, &[x]);
            assert_same(&got, &[1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 0.0, -3.0]);
        }

        /// The bf16 bits of a number that is not NaN, rounded to nearest, ties
        /// to even, from the f32 bits: keep the top 16 bits and look at the 16
        /// that go.
        fn bf16_model(f: f32) -> u16 {
            let bits = f.to_bits();
            let (keep, dropped) = ((bits >> 16) as u16, bits & 0xffff);
            if dropped > 0x8000 || (dropped == 0x8000 && keep & 1 == 1) {
                // A carry out of the mantissa moves into the exponent, which
                // is the right result: the next power of two, or infinity.
                keep + 1
            } else {
                keep
            }
        }

        #[test]
        fn f32_to_bf16_rounds_ties_to_even() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let ops: Vec<Op> = vec![("as_type", vec![0], BF16, vec![12], vec![])];
            let p = program(&ctx, &[vec![12]], vec![], ops, vec![1]);
            let bits = [
                0x3f80_8000, // tie, the kept half is even: rounds down
                0x3f81_8000, // tie, the kept half is odd: rounds up
                0x3f80_8001, // above a tie
                0x3f80_7fff, // below a tie
                0xbf81_8000, // a negative tie
                0x3f80_0000, // exact
                0x7f7f_ffff, // the largest f32 rounds up to infinity
                0x7f80_0000, // infinity
                0xff80_0000, // negative infinity
                0x8000_0000, // negative zero
                0x7fc0_0000, // quiet NaN
                0x7f80_0001, // NaN with the payload in the dropped bits
            ];
            let x: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
            let out = run_bytes(&ctx, &p, &[f32_bytes(&x)]);
            let got: Vec<u16> = out
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_ne_bytes(*c))
                .collect();
            assert_eq!(got.len(), x.len());
            for ((g, f), b) in got.iter().zip(&x).zip(bits) {
                if f.is_nan() {
                    // The mantissa of a NaN is free; the exponent and a set
                    // mantissa bit are not.
                    assert!(g & 0x7f80 == 0x7f80 && g & 0x7f != 0, "{b:#x}: {g:#x}");
                } else {
                    let want = bf16_model(*f);
                    assert_eq!(*g, want, "{b:#x}: got {g:#x}, want {want:#x}");
                }
            }
            // The ties and the exact value, as literals.
            assert_eq!(&got[..6], &[0x3f80, 0x3f82, 0x3f81, 0x3f80, 0xbf82, 0x3f80]);
            assert_eq!(&got[6..10], &[0x7f80, 0x7f80, 0xff80, 0x8000]);
        }

        #[test]
        fn window_sum_adds_the_cells_the_window_covers() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let (rows, cols) = (6usize, 8usize);
            // A 2x2 window with strides [2, 1], dilations [1, 2] and padding
            // (1, 0) on the rows and (0, 1) on the columns.
            let (dims, strides, dil) = ([2usize, 2], [2usize, 1], [1usize, 2]);
            let (low, high) = ([1usize, 0], [0usize, 1]);
            let out_len = |n: usize, d: usize| {
                (n + low[d] + high[d] - (dil[d] * (dims[d] - 1) + 1)) / strides[d] + 1
            };
            let (out_rows, out_cols) = (out_len(rows, 0), out_len(cols, 1));
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| ((i * 7) % 11) as f32 - 4.0)
                .collect();
            // A window cell outside the input adds zero.
            let at = |r: usize, c: usize| {
                let (r, c) = (r as i64 - low[0] as i64, c as i64 - low[1] as i64);
                if r < 0 || c < 0 || r >= rows as i64 || c >= cols as i64 {
                    0.0
                } else {
                    x[r as usize * cols + c as usize]
                }
            };
            let mut want = Vec::new();
            for i in 0..out_rows {
                for j in 0..out_cols {
                    let mut sum = 0.0;
                    for a in 0..dims[0] {
                        for b in 0..dims[1] {
                            sum += at(i * strides[0] + a * dil[0], j * strides[1] + b * dil[1]);
                        }
                    }
                    want.push(sum);
                }
            }
            let attrs = ints(&[2, 2, 2, 1, 1, 2, 1, 0, 0, 1]);
            let ops: Vec<Op> = vec![("window_sum", vec![0], F32, vec![out_rows, out_cols], attrs)];
            let p = program(&ctx, &[vec![rows, cols]], vec![], ops, vec![1]);
            assert_same(&run_f32(&ctx, &p, &[x]), &want);
        }

        #[test]
        fn cumulative_sum_carries_the_total_across_blocks() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let (lines, n) = (2usize, 600usize);
            // Both lines hold small integers of both signs, so every partial
            // sum is exact in f32.
            let x: Vec<f32> = (0..lines * n)
                .map(|i| match i / n {
                    0 => ((i % n) * 7 % 13) as f32,
                    _ => ((i % n) % 5) as f32 - 2.0,
                })
                .collect();
            for reverse in [0, 1] {
                let ops: Vec<Op> = vec![(
                    "cumulative_sum",
                    vec![0],
                    F32,
                    vec![lines, n],
                    ints(&[1, reverse]),
                )];
                let p = program(&ctx, &[vec![lines, n]], vec![], ops, vec![1]);
                match &p.steps[0] {
                    Step::Launch(l) => assert!(l.passes.len() > 1, "the scan has one block"),
                    Step::Alias { .. } => panic!("the scan is an alias"),
                }
                let mut want = vec![0.0f32; lines * n];
                for (src, dst) in x.chunks(n).zip(want.chunks_mut(n)) {
                    let mut running = 0.0;
                    let order: Vec<usize> = if reverse == 1 {
                        (0..n).rev().collect()
                    } else {
                        (0..n).collect()
                    };
                    for k in order {
                        running += src[k];
                        dst[k] = running;
                    }
                }
                assert_same(&run_f32(&ctx, &p, std::slice::from_ref(&x)), &want);
            }
        }

        /// Counts 0 to `max` against each of `values`: both operand lists.
        fn shift_cases<T: Copy>(values: &[T], max: u8) -> (Vec<T>, Vec<u8>) {
            let mut a = Vec::new();
            let mut c = Vec::new();
            for &v in values {
                for count in 0..=max {
                    a.push(v);
                    c.push(count);
                }
            }
            (a, c)
        }

        fn i32s(bytes: &[u8]) -> Vec<i32> {
            let (chunks, rest) = bytes.as_chunks::<4>();
            assert!(rest.is_empty());
            chunks.iter().map(|c| i32::from_ne_bytes(*c)).collect()
        }

        fn u32s(bytes: &[u8]) -> Vec<u32> {
            let (chunks, rest) = bytes.as_chunks::<4>();
            assert!(rest.is_empty());
            chunks.iter().map(|c| u32::from_ne_bytes(*c)).collect()
        }

        #[test]
        fn shifts_of_8_bit_integers_follow_the_width() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let signed = [-128i8, -100, -1, 0, 1, 100, 127];
            let (a, c) = shift_cases(&signed, 9);
            let n = a.len();
            let ops: Vec<Op> = vec![("right_shift", vec![0, 1], S8, vec![n], vec![])];
            let inputs = [(S8, vec![n]), (S8, vec![n])];
            let p = program_typed(&ctx, &inputs, vec![], ops, vec![2]);
            let bytes = |v: &[i8]| v.iter().map(|&x| x as u8).collect::<Vec<u8>>();
            let counts: Vec<i8> = c.iter().map(|&x| x as i8).collect();
            let got = run_bytes(&ctx, &p, &[bytes(&a), bytes(&counts)]);
            let got: Vec<i8> = got.iter().map(|&x| x as i8).collect();
            // An arithmetic shift by a count past the width keeps the sign.
            let want: Vec<i8> = a.iter().zip(&c).map(|(&v, &k)| v >> k.min(7)).collect();
            assert_cells(&got, &want, |i| format!("{} >> {}", a[i], c[i]));

            let unsigned = [0u8, 1, 3, 127, 128, 200, 255];
            let (a, c) = shift_cases(&unsigned, 9);
            let ops: Vec<Op> = vec![("left_shift", vec![0, 1], U8, vec![n], vec![])];
            let inputs = [(U8, vec![n]), (U8, vec![n])];
            let p = program_typed(&ctx, &inputs, vec![], ops, vec![2]);
            let got = run_bytes(&ctx, &p, &[a.clone(), c.clone()]);
            let want: Vec<u8> = a
                .iter()
                .zip(&c)
                .map(|(&v, &k)| v.checked_shl(k as u32).unwrap_or(0))
                .collect();
            assert_cells(&got, &want, |i| format!("{} << {}", a[i], c[i]));
        }

        #[test]
        fn shifts_of_32_bit_integers_follow_the_width() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let signed = [i32::MIN, -12345, -1, 0, 1, 12345, i32::MAX];
            let (a, c) = shift_cases(&signed, 40);
            let n = a.len();
            let counts: Vec<i32> = c.iter().map(|&x| x as i32).collect();
            let ops: Vec<Op> = vec![("right_shift", vec![0, 1], S32, vec![n], vec![])];
            let inputs = [(S32, vec![n]), (S32, vec![n])];
            let p = program_typed(&ctx, &inputs, vec![], ops, vec![2]);
            let got = i32s(&run_bytes(&ctx, &p, &[i32_bytes(&a), i32_bytes(&counts)]));
            let want: Vec<i32> = a.iter().zip(&c).map(|(&v, &k)| v >> k.min(31)).collect();
            assert_cells(&got, &want, |i| format!("{} >> {}", a[i], c[i]));

            let unsigned = [0u32, 1, 3, 0x8000_0000, 0xffff_ffff, 0x1234_5678];
            let (a, c) = shift_cases(&unsigned, 40);
            let n = a.len();
            let words = |v: &[u32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
            let counts: Vec<u32> = c.iter().map(|&x| x as u32).collect();
            let ops: Vec<Op> = vec![("left_shift", vec![0, 1], U32, vec![n], vec![])];
            let inputs = [(U32, vec![n]), (U32, vec![n])];
            let p = program_typed(&ctx, &inputs, vec![], ops, vec![2]);
            let got = u32s(&run_bytes(&ctx, &p, &[words(&a), words(&counts)]));
            let want: Vec<u32> = a
                .iter()
                .zip(&c)
                .map(|(&v, &k)| v.checked_shl(k as u32).unwrap_or(0))
                .collect();
            assert_cells(&got, &want, |i| format!("{:#x} << {}", a[i], c[i]));
        }

        #[test]
        fn quotient_truncates_and_wraps_the_smallest_value() {
            let Some(ctx) = device() else {
                eprintln!("no OpenCL device: skipped");
                return;
            };
            let a = [i32::MIN, i32::MIN, 7, -7, 7, -7, i32::MAX, 5, -5, 0];
            let b = [-1, 1, 2, 2, -2, -2, -1, -1, -1, 5];
            let n = a.len();
            let ops: Vec<Op> = vec![("quotient", vec![0, 1], S32, vec![n], vec![])];
            let inputs = [(S32, vec![n]), (S32, vec![n])];
            let p = program_typed(&ctx, &inputs, vec![], ops, vec![2]);
            let got = i32s(&run_bytes(&ctx, &p, &[i32_bytes(&a), i32_bytes(&b)]));
            let want: Vec<i32> = a.iter().zip(&b).map(|(&x, &y)| x.wrapping_div(y)).collect();
            assert_cells(&got, &want, |i| format!("{} / {}", a[i], b[i]));
        }
    }
}
