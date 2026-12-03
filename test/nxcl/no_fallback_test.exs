defmodule NxCL.NoFallbackTest.Control do
  @moduledoc false
  # `cond` and `while` need `defn`.
  import Nx.Defn

  defn branch(x) do
    if Nx.sum(x) > 4.0, do: x * 2.0, else: x + 1.0
  end

  defn loop(x) do
    {_i, x} =
      while {i = 0, x}, i < 3 do
        {i + 1, x * 2.0}
      end

    x
  end
end

defmodule NxCL.NoFallbackTest do
  @moduledoc """
  Ops run on the device, not the host CPU. On the compiler path a backend that raises
  on every compute callback is the default while a program runs. On the eager path
  `NxCL.Backend` is the default, so the test fails on any call into
  `Nx.BinaryBackend` instead (`NxCL.TestSupport.NoFallback`). Only a host call may
  compute on the host; `qr`, `eigh`, `svd` and `lu` run on the device.

  A case lists each op family. `NxCL.TestSupport.LoweredOps` reads the ops that
  `NxCL.Compiler.Lower` handles from the compiled module, and one test fails when
  no case reaches one of them.
  """
  use ExUnit.Case, async: false

  alias Nx.Defn.Composite
  alias NxCL.NoFallbackTest.Control
  alias NxCL.TestSupport.LoweredOps
  alias NxCL.TestSupport.NoFallback

  @moduletag :opencl

  # Ops by family, built at run time so each test owns its tensors. The list covers
  # every elementwise op, the reductions, scans, windows and sorts, the shape ops, the
  # indexing ops, `conv`, `fft`, the linear algebra ops, `cond`, `while` and the host
  # calls. The ops of a family that share a lowering (the comparison ops, say) are all
  # in it, and the integer and complex ops have lists of their own (`c_` marks a
  # complex input). The lowering test below names any op that no case reaches.
  @float_unary ~w(exp expm1 log log1p sqrt rsqrt cbrt sin cos tan asin acos atan sinh cosh tanh
                  asinh acosh atanh erf erfc erf_inv sigmoid negate abs sign floor ceil round
                  is_nan is_infinity logical_not)a
  @float_binary ~w(add subtract multiply divide pow atan2 max min remainder equal not_equal
                   greater less greater_equal less_equal logical_and logical_or logical_xor)a
  @int_unary ~w(bitwise_not population_count count_leading_zeros)a
  @int_binary ~w(quotient bitwise_and bitwise_or bitwise_xor left_shift right_shift)a
  @reduce ~w(sum product reduce_max reduce_min argmax argmin all any cumulative_sum
             cumulative_product cumulative_max cumulative_min sort argsort)a
  @window ~w(window_sum window_product window_max window_min)a
  @complex_unary ~w(c_real c_imag c_conjugate c_abs c_exp)a
  @named ~w(top_k transpose reshape squeeze broadcast reverse pad concatenate stack slice
            put_slice take take_along_axis gather indexed_add indexed_put select clip as_type
            dot conv iota eye tile new_axis fft ifft fft2 ifft2 rfft irfft cholesky
            triangular_solve determinant qr eigh svd lu solve window_scatter_max
            window_scatter_min phase bitcast reduce reduce_init reduce_fold window_reduce
            all_close stop_grad io_call runtime_call cond while)a

  @op_names @float_unary ++
              @float_binary ++
              @int_unary ++ @int_binary ++ @reduce ++ @window ++ @complex_unary ++ @named

  defp spd, do: Nx.tensor([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
  defp vec, do: Nx.tensor([1.0, 2.0, 3.0])
  defp ints, do: Nx.tensor([1, 2, 3], type: :s32)
  defp cplx, do: Nx.complex(vec(), Nx.tensor([0.5, -1.0, 2.0]))

  defp op(name) when name in @float_unary, do: {&apply(Nx, name, [&1]), [vec()]}
  defp op(name) when name in @float_binary, do: {&apply(Nx, name, [&1, &2]), [vec(), vec()]}
  defp op(name) when name in @int_unary, do: {&apply(Nx, name, [&1]), [ints()]}
  defp op(name) when name in @int_binary, do: {&apply(Nx, name, [&1, &2]), [ints(), ints()]}
  defp op(name) when name in @reduce, do: {&apply(Nx, name, [&1]), [spd()]}
  defp op(name) when name in @window, do: {&apply(Nx, name, [&1, {2}]), [vec()]}

  defp op(name) when name in @complex_unary do
    "c_" <> nx_name = Atom.to_string(name)
    {&apply(Nx, String.to_existing_atom(nx_name), [&1]), [cplx()]}
  end

  defp op(:top_k), do: {&Nx.top_k(&1, k: 2), [vec()]}
  defp op(:transpose), do: {&Nx.transpose/1, [spd()]}
  defp op(:reshape), do: {&Nx.reshape(&1, {1, 9}), [spd()]}
  defp op(:squeeze), do: {&Nx.squeeze(Nx.reshape(&1, {1, 3})), [vec()]}
  defp op(:broadcast), do: {&Nx.broadcast(&1, {2, 3}), [vec()]}
  defp op(:reverse), do: {&Nx.reverse/1, [spd()]}
  defp op(:pad), do: {&Nx.pad(&1, 0.0, [{1, 1, 0}]), [vec()]}
  defp op(:concatenate), do: {&Nx.concatenate([&1, &1]), [vec()]}
  defp op(:stack), do: {&Nx.stack([&1, &1]), [vec()]}
  defp op(:slice), do: {&Nx.slice(&1, [1], [2]), [vec()]}
  defp op(:put_slice), do: {&Nx.put_slice(&1, [1], Nx.tensor([9.0])), [vec()]}
  defp op(:take), do: {&Nx.take(&1, Nx.tensor([2, 0])), [vec()]}

  defp op(:take_along_axis),
    do: {&Nx.take_along_axis(&1, Nx.tensor([[0], [1], [2]]), axis: 1), [spd()]}

  defp op(:gather), do: {&Nx.gather(&1, Nx.tensor([[0, 1], [2, 2]])), [spd()]}

  defp op(:indexed_add),
    do: {&Nx.indexed_add(&1, Nx.tensor([[0], [2]]), Nx.tensor([1.0, 1.0])), [vec()]}

  defp op(:indexed_put),
    do: {&Nx.indexed_put(&1, Nx.tensor([[0], [2]]), Nx.tensor([1.0, 1.0])), [vec()]}

  defp op(:select), do: {&Nx.select(Nx.greater(&1, 1.5), &1, 0.0), [vec()]}
  defp op(:clip), do: {&Nx.clip(&1, 1.5, 2.5), [vec()]}
  defp op(:as_type), do: {&Nx.as_type(&1, :s32), [vec()]}
  defp op(:dot), do: {&Nx.dot/2, [spd(), spd()]}

  defp op(:conv),
    do:
      {&Nx.conv(&1, Nx.reshape(&2, {1, 1, 2}), padding: :same),
       [Nx.reshape(vec(), {1, 1, 3}), Nx.tensor([1.0, 2.0])]}

  defp op(:iota), do: {fn -> Nx.iota({3, 3}) end, []}
  defp op(:eye), do: {fn -> Nx.eye(3) end, []}
  defp op(:tile), do: {&Nx.tile(&1, [2]), [vec()]}
  defp op(:new_axis), do: {&Nx.new_axis(&1, 0), [vec()]}
  defp op(:fft), do: {&Nx.fft/1, [vec()]}
  defp op(:ifft), do: {&Nx.ifft/1, [vec()]}
  defp op(:fft2), do: {&Nx.fft2/1, [spd()]}
  defp op(:ifft2), do: {&Nx.ifft2/1, [spd()]}
  defp op(:rfft), do: {&Nx.rfft/1, [vec()]}
  defp op(:irfft), do: {&Nx.irfft/1, [vec()]}
  defp op(:cholesky), do: {&Nx.LinAlg.cholesky/1, [spd()]}
  defp op(:triangular_solve), do: {&Nx.LinAlg.triangular_solve/2, [spd(), vec()]}
  defp op(:determinant), do: {&Nx.LinAlg.determinant/1, [spd()]}
  defp op(:qr), do: {&Nx.LinAlg.qr/1, [spd()]}
  defp op(:eigh), do: {&Nx.LinAlg.eigh/1, [spd()]}
  defp op(:svd), do: {&Nx.LinAlg.svd/1, [spd()]}
  defp op(:lu), do: {&Nx.LinAlg.lu/1, [spd()]}
  defp op(:solve), do: {&Nx.LinAlg.solve/2, [spd(), vec()]}

  defp op(:window_scatter_max),
    do:
      {&Nx.window_scatter_max(&1, &2, 0.0, {2}, padding: :valid), [vec(), Nx.tensor([1.0, 2.0])]}

  defp op(:window_scatter_min),
    do:
      {&Nx.window_scatter_min(&1, &2, 0.0, {2}, padding: :valid), [vec(), Nx.tensor([1.0, 2.0])]}

  defp op(:phase), do: {&Nx.phase/1, [cplx()]}
  defp op(:bitcast), do: {&Nx.bitcast(&1, :s32), [vec()]}

  # The three `reduce` bodies take three paths: a monoid with its identity as the
  # start value, a monoid with another start value, and a body that is not a monoid.
  defp op(:reduce), do: {&Nx.reduce(&1, 0.0, fn a, b -> Nx.add(a, b) end), [spd()]}
  defp op(:reduce_init), do: {&Nx.reduce(&1, 1.0, fn a, b -> Nx.add(a, b) end), [spd()]}

  defp op(:reduce_fold),
    do: {&Nx.reduce(&1, 0.0, fn a, b -> Nx.subtract(a, b) end), [spd()]}

  defp op(:window_reduce),
    do: {&Nx.window_reduce(&1, 0.0, {2}, fn a, b -> Nx.add(a, b) end), [vec()]}

  defp op(:all_close), do: {&Nx.all_close(&1, &1), [vec()]}
  defp op(:stop_grad), do: {&Nx.Defn.Kernel.stop_grad/1, [vec()]}
  defp op(:io_call), do: {&Nx.io_call(&1, fn t -> t end), [vec()]}
  defp op(:runtime_call), do: {&Nx.runtime_call(&1, &1, fn t, _opts -> Nx.add(t, 1) end), [vec()]}
  defp op(:cond), do: {&Control.branch/1, [vec()]}
  defp op(:while), do: {&Control.loop/1, [vec()]}

  # An eager result stays on the device. A compiler result comes back on the default
  # backend, so only the eager path checks it.
  defp assert_on_device(result) do
    for leaf <- Composite.flatten_list([result]) do
      assert %Nx.Tensor{data: %NxCL.Backend{}} = leaf
    end
  end

  describe "the backend" do
    test "moves data and raises on compute" do
      t = Nx.tensor([1.0, 2.0], backend: NoFallback)

      assert Nx.to_flat_list(t) == [1.0, 2.0]
      assert Nx.to_flat_list(Nx.reshape(t, {2, 1})) == [1.0, 2.0]
      assert_raise NoFallback.Fallback, ~r/add\/3/, fn -> Nx.add(t, t) end
    end
  end

  describe "guard/2" do
    test "an intermediate built on the default backend raises" do
      assert_raise NoFallback.Fallback, ~r/iota/, fn ->
        NoFallback.guard(fn -> Nx.iota({3}) end)
      end
    end

    test "a call into Nx.BinaryBackend with no host call raises" do
      a = Nx.tensor([1.0, 2.0], backend: Nx.BinaryBackend)

      assert_raise NoFallback.Fallback, ~r/Nx.BinaryBackend computed outside a host call/, fn ->
        NoFallback.guard(fn -> Nx.add(a, a) end)
      end
    end

    test "with the device backend as default, a call into Nx.BinaryBackend raises" do
      a = Nx.tensor([1.0, 2.0], backend: Nx.BinaryBackend)

      assert_raise NoFallback.Fallback, ~r/Nx.BinaryBackend computed outside a host call/, fn ->
        NoFallback.guard(fn -> Nx.add(a, a) end, default: NxCL.Backend)
      end
    end

    test "the trace stops after a raise" do
      assert_raise NoFallback.Fallback, fn -> NoFallback.guard(fn -> Nx.iota({3}) end) end
      a = Nx.tensor([1.0], backend: Nx.BinaryBackend)
      assert {_, %{binary: [{:add, 3, _}]}} = NoFallback.trace(fn -> Nx.add(a, a) end)
    end

    test "trace leaves no trace on the process after a raise" do
      assert_raise RuntimeError, fn -> NoFallback.trace(fn -> raise "boom" end) end

      assert {:flags, []} = :erlang.trace_info(self(), :flags)
      assert {:tracer, []} = :erlang.trace_info(self(), :tracer)
    end
  end

  describe "the lowering" do
    # Nx builds these two ops as blocks, so no graph holds the op itself: the block
    # clause lowers them.
    @unreached %{
      logical_not: "Nx builds it as Nx.Block.LogicalNot",
      phase: "Nx builds it as Nx.Block.Phase"
    }

    test "the walker reads the ops the public lists name" do
      derived = LoweredOps.derived()

      listed =
        NxCL.Compiler.Ops.unary_ops() ++
          NxCL.Compiler.Ops.binary_ops() ++
          Enum.map(Map.keys(NxCL.Compiler.Lower.Shared.scan_blocks()), &{:block, &1})

      assert Enum.reject(listed, &MapSet.member?(derived, &1)) == []
    end

    test "a case reaches every op the lowering handles" do
      missing = MapSet.difference(LoweredOps.derived(), reached())
      missing = Enum.sort(MapSet.difference(missing, MapSet.new(Map.keys(@unreached))))

      assert missing == [], "no case reaches these ops: #{inspect(missing)}"
    end

    test "an op allowed as unreached is derived and unreached" do
      derived = LoweredOps.derived()
      reached = reached()

      stale =
        Enum.filter(Map.keys(@unreached), &(not MapSet.member?(derived, &1) or &1 in reached))

      assert stale == []
    end

    defp reached do
      Enum.reduce(@op_names, MapSet.new(), fn name, acc ->
        {fun, args} = op(name)
        MapSet.union(acc, LoweredOps.reached(Nx.Defn.debug_expr_apply(fun, args)))
      end)
    end
  end

  describe "the compiler" do
    for name <- @op_names do
      test "#{name} computes on the device" do
        {fun, args} = op(unquote(name))

        NoFallback.guard(fn -> apply(Nx.Defn.jit(fun, compiler: NxCL.Compiler), args) end)
      end
    end

    test "a runtime callback may compute on the host" do
      fun = fn x -> Nx.runtime_call(x, x, fn t, _opts -> Nx.add(t, 1) end) end

      result =
        NoFallback.guard(fn -> Nx.Defn.jit_apply(fun, [vec()], compiler: NxCL.Compiler) end)

      assert Nx.to_flat_list(result) == [2.0, 3.0, 4.0]
    end

    test "a host call does not hide a call into Nx.BinaryBackend made outside it" do
      fun = fn x -> Nx.runtime_call(x, x, fn t, _opts -> Nx.add(t, 1) end) end
      x = vec()
      b = Nx.tensor([1.0, 2.0], backend: Nx.BinaryBackend)

      assert_raise NoFallback.Fallback, ~r/computed outside a host call/, fn ->
        NoFallback.guard(fn ->
          Nx.Defn.jit_apply(fun, [x], compiler: NxCL.Compiler)
          Nx.add(b, b)
        end)
      end
    end
  end

  describe "the eager backend" do
    for name <- @op_names do
      test "#{name} computes on the device" do
        {fun, args} = op(unquote(name))

        result =
          NoFallback.guard(
            fn ->
              args = Enum.map(args, &Nx.backend_copy(&1, NxCL.Backend))
              apply(Nx.Defn.jit(fun, compiler: Nx.Defn.Evaluator), args)
            end,
            default: NxCL.Backend
          )

        assert_on_device(result)
      end
    end
  end
end
