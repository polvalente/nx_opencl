defmodule NxCL.BlockTest.Custom do
  @moduledoc false
  # A block struct outside `Nx.Block.*`: it has no table entry and lowers its default.
  defstruct []
end

defmodule NxCL.BlockTest do
  @moduledoc """
  The block hook: every `Nx.Block.*` struct has a decision, each decision shows in
  the lowered program, and no block lowers to a `:host_call`.
  """
  use ExUnit.Case, async: false

  import NxCL.TestSupport, only: [lower: 2, ops: 1]

  alias NxCL.Compiler.Lower.Block
  alias NxCL.TestSupport.Trace

  @moduletag :opencl

  defp block_structs do
    Application.spec(:nx, :modules)
    |> Enum.filter(&String.starts_with?(Atom.to_string(&1), "Elixir.Nx.Block."))
    |> Enum.filter(&(Code.ensure_loaded?(&1) and function_exported?(&1, :__struct__, 0)))
    |> Enum.sort()
  end

  defp spd(n),
    do: Nx.add(Nx.multiply(Nx.eye(n), n), Nx.iota({n, n}, type: :f32) |> Nx.divide(100))

  defp sym(n) do
    a = spd(n)
    Nx.divide(Nx.add(a, Nx.transpose(a)), 2)
  end

  defp cases do
    x = Nx.tensor([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]])
    z = Nx.complex(x, Nx.negate(x))
    idx = Nx.tensor([1, 0, 1])
    a4 = Nx.add(spd(4), Nx.iota({4, 4}, type: :f32))

    %{
      Nx.Block.LogicalNot => {&Nx.logical_not/1, [x]},
      Nx.Block.Phase => {&Nx.phase/1, [z]},
      Nx.Block.CumulativeSum => {&Nx.cumulative_sum/1, [x]},
      Nx.Block.CumulativeProduct => {&Nx.cumulative_product/1, [x]},
      Nx.Block.CumulativeMin => {&Nx.cumulative_min/1, [x]},
      Nx.Block.CumulativeMax => {&Nx.cumulative_max/1, [x]},
      Nx.Block.LinAlg.Cholesky => {&Nx.LinAlg.cholesky/1, [spd(3)]},
      Nx.Block.LinAlg.Solve => {&Nx.LinAlg.solve/2, [spd(3), Nx.iota({3})]},
      Nx.Block.LinAlg.Determinant => {&Nx.LinAlg.determinant/1, [a4]},
      Nx.Block.AllClose => {&Nx.all_close/2, [x, x]},
      Nx.Block.Take => {&Nx.take(&1, &2, axis: 1), [x, idx]},
      Nx.Block.TakeAlongAxis =>
        {&Nx.take_along_axis(&1, &2, axis: 1), [x, Nx.tensor([[0, 1, 2], [2, 1, 0]])]},
      Nx.Block.TopK => {&Nx.top_k(&1, k: 2), [x]},
      Nx.Block.FFT2 => {&Nx.fft2/1, [x]},
      Nx.Block.IFFT2 => {&Nx.ifft2/1, [z]},
      Nx.Block.RFFT => {&Nx.rfft/1, [x]},
      Nx.Block.IRFFT => {&Nx.irfft/1, [z]},
      Nx.Block.LinAlg.QR => {&Nx.LinAlg.qr/1, [spd(3)]},
      Nx.Block.LinAlg.Eigh => {&Nx.LinAlg.eigh/1, [sym(3)]},
      Nx.Block.LinAlg.SVD => {&Nx.LinAlg.svd/1, [spd(3)]},
      Nx.Block.LinAlg.LU => {&Nx.LinAlg.lu/1, [spd(3)]}
    }
  end

  test "every Nx.Block struct has a decision" do
    structs = block_structs()
    assert structs != []

    for mod <- structs do
      decision = Block.decision(struct(mod))

      assert decision in [:native, :default],
             "bad decision for #{inspect(mod)}: #{inspect(decision)}"
    end

    for mod <- [Nx.Block.LinAlg.QR, Nx.Block.LinAlg.Eigh, Nx.Block.LinAlg.SVD] do
      assert Block.decision(struct(mod)) == :default
    end

    assert Block.decision(struct(Nx.Block.LinAlg.LU)) == :native
  end

  test "the decision for lu follows the input type" do
    lu = %Nx.Block.LinAlg.LU{}

    for type <- [{:f, 32}, {:s, 8}, {:s, 32}, {:s, 64}, {:u, 8}, {:u, 32}, {:u, 64}] do
      assert Block.decision(lu, [Nx.iota({2, 2}, type: type)]) == :native, inspect(type)
    end

    for type <- [{:f, 64}, {:f, 16}, {:bf, 16}, {:c, 64}, {:c, 128}] do
      assert Block.decision(lu, [Nx.iota({2, 2}, type: type)]) == :default, inspect(type)
    end

    # Other structs ignore the arguments.
    assert Block.decision(%Nx.Block.LinAlg.Cholesky{}, [Nx.iota({2, 2}, type: :f64)]) == :native
    assert Block.decision(%Nx.Block.LinAlg.Eigh{}, [Nx.iota({2, 2})]) == :default
  end

  test "every struct has a case, and every case lowers" do
    assert Enum.sort(Map.keys(cases())) == block_structs()

    for {mod, {fun, args}} <- cases() do
      assert %NxCL.Compiler.Program{} = lower(fun, args), "#{inspect(mod)} did not lower"
    end
  end

  test "no block lowers to a host call" do
    for {mod, {fun, args}} <- cases() do
      program = lower(fun, args)
      refute :host_call in ops(program), "#{inspect(mod)} has a host call"
      assert program.host_calls == [], "#{inspect(mod)} has a host call entry"
    end
  end

  # The table below is the expected set. A struct that should be `:native` but has no
  # table entry decides `:default`, drops out of the decided set, and fails the equality.
  test "a native block lowers to its own instruction" do
    native = %{
      Nx.Block.LogicalNot => :logical_not,
      Nx.Block.Phase => :phase,
      Nx.Block.CumulativeSum => :cumulative_sum,
      Nx.Block.CumulativeProduct => :cumulative_product,
      Nx.Block.CumulativeMin => :cumulative_min,
      Nx.Block.CumulativeMax => :cumulative_max,
      Nx.Block.LinAlg.Cholesky => :cholesky,
      Nx.Block.LinAlg.LU => [:lu, :slice, :reshape, :slice, :reshape, :slice, :reshape]
    }

    assert Enum.sort(Map.keys(native)) ==
             Enum.sort(
               for mod <- block_structs(), Block.decision(struct(mod)) == :native, do: mod
             )

    for {mod, op} <- native do
      {fun, args} = Map.fetch!(cases(), mod)
      assert ops(lower(fun, args)) == List.wrap(op), inspect(mod)
    end
  end

  describe "lu" do
    defp lu_program(type, shape) do
      lower(&Nx.LinAlg.lu/1, [Nx.iota(shape, type: type)])
    end

    test "is one kernel, three slices and three reshapes, with the factors in the slices" do
      program = lu_program(:f32, {2, 5, 5})
      assert ops(program) == [:lu, :slice, :reshape, :slice, :reshape, :slice, :reshape]

      [lu | rest] = program.instructions
      assert {lu.out_type, lu.out_shape, lu.operands} == {{:f, 32}, {2, 3, 5, 5}, [{:input, 0}]}

      slices = Enum.filter(rest, &(&1.op == :slice))

      assert Enum.all?(
               slices,
               &(&1.out_shape == {2, 1, 5, 5} and &1.operands |> hd() == {:result, 0})
             )

      # The constant starts are 0 on every axis but the third from the end.
      starts =
        for s <- slices do
          for ref <- tl(s.operands), do: elem(Enum.at(program.constants, elem(ref, 1)), 0)
        end

      assert starts == [[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 0, 0]]

      reshapes = Enum.filter(rest, &(&1.op == :reshape))
      assert Enum.all?(reshapes, &(&1.out_shape == {2, 5, 5} and &1.out_type == {:f, 32}))
      assert program.outputs |> List.flatten() |> length() == 3
    end

    test "casts only p back for an integer input" do
      program = lu_program(:s32, {4, 4})

      assert ops(program) ==
               [:lu, :slice, :reshape, :slice, :reshape, :slice, :reshape, :as_type]

      assert %{op: :as_type, out_type: {:s, 32}, out_shape: {4, 4}} =
               List.last(program.instructions)

      # `l` and `u` come out as `f32` and stay so.
      types = for i <- program.instructions, i.op == :reshape, do: i.out_type
      assert types == [{:f, 32}, {:f, 32}, {:f, 32}]
    end

    test "has no loop for f32 and integer input, and keeps the default for the others" do
      for type <- [:f32, :s32, :u8] do
        refute :while in ops(lu_program(type, {3, 3})), inspect(type)
        assert :lu in ops(lu_program(type, {3, 3})), inspect(type)
      end

      for type <- [:f64, :c64, :bf16, :f16] do
        program = lu_program(type, {3, 3})
        assert :while in ops(program), inspect(type)
        refute :lu in ops(program), inspect(type)
      end
    end

    # The kernel takes one matrix; any other argument list keeps the default.
    test "with arguments other than one tensor lowers its default" do
      lu = %Nx.Block.LinAlg.LU{}
      a = Nx.iota({3, 3}, type: :f32)

      assert Block.decision(lu, []) == :default
      assert Block.decision(lu, [a, a]) == :default

      fun = fn x, y ->
        Nx.block(lu, [x, y], x, fn _struct, p, q -> Nx.add(p, q) end)
      end

      program = lower(fun, [a, a])
      assert ops(program) == [:add]
      assert program.host_calls == []
    end

    test "lowers each batch rank to one kernel" do
      for shape <- [{3, 3}, {2, 3, 3}, {2, 2, 4, 4}] do
        program = lu_program(:f32, shape)
        assert Enum.count(ops(program), &(&1 == :lu)) == 1, inspect(shape)
        [lu | _] = program.instructions
        rank = tuple_size(shape)
        assert lu.out_shape == Tuple.insert_at(shape, rank - 2, 3)
      end
    end
  end

  test "a block outside the table lowers its default" do
    fun = fn x ->
      Nx.block(%NxCL.BlockTest.Custom{}, [x], x, fn _struct, t -> Nx.multiply(Nx.add(t, 1), 2) end)
    end

    program = lower(fun, [Nx.tensor([1.0, 2.0])])
    assert ops(program) == [:add, :multiply]
    assert program.host_calls == []
    assert Block.decision(%NxCL.BlockTest.Custom{}) == :default
  end

  describe "linear algebra runs on the device" do
    defp run_counted(fun, args) do
      {result, counts} =
        Trace.run(fn -> apply(Nx.Defn.jit(fun, compiler: NxCL.Compiler), args) end)

      # Segments ran, so a host-call count of zero is a real zero.
      assert counts.segment_runs > 0
      {result, counts.host_calls}
    end

    test "cholesky, triangular_solve and fft run with no host call" do
      a = spd(5)
      l = Nx.LinAlg.cholesky(a)
      x = Nx.iota({2, 6}, type: :f32)

      for {fun, args, device_op} <- [
            {&Nx.LinAlg.cholesky/1, [a], :cholesky},
            {&Nx.LinAlg.triangular_solve(&1, &2), [l, Nx.iota({5, 2})], :triangular_solve},
            {&Nx.fft/1, [x], :fft},
            {&Nx.ifft/1, [x], :ifft},
            {&Nx.fft(&1, length: 5), [x], :fft}
          ] do
        assert device_op in ops(lower(fun, args))
        refute :host_call in ops(lower(fun, args))
        assert {_, 0} = run_counted(fun, args)
      end
    end

    test "solve runs on the device: two triangular_solve instructions, no host call" do
      args = [spd(4), Nx.iota({4, 2})]
      program = lower(&Nx.LinAlg.solve/2, args)
      assert Enum.count(ops(program), &(&1 == :triangular_solve)) == 2
      refute :host_call in ops(program)
      assert {_, 0} = run_counted(&Nx.LinAlg.solve/2, args)
    end

    test "qr, eigh, svd and lu run with no host call and satisfy their identities" do
      for {kind, fun, arg} <- [
            {:qr, &Nx.LinAlg.qr/1, spd(4)},
            {:eigh, &Nx.LinAlg.eigh/1, sym(4)},
            {:svd, &Nx.LinAlg.svd/1, spd(4)},
            {:lu, &Nx.LinAlg.lu/1, spd(4)}
          ] do
        refute :host_call in ops(lower(fun, [arg])), "#{kind}"
        assert {_, 0} = run_counted(fun, [arg])
        NxCL.TestSupport.Factors.assert_factors(kind, fun, arg)
      end
    end

    test "with this compiler as the default, qr still runs on the device" do
      Nx.Defn.default_options(compiler: NxCL.Compiler)

      try do
        {{q, r}, 0} = run_counted(&Nx.LinAlg.qr/1, [spd(3)])
        assert Nx.all_close(Nx.dot(q, r), spd(3), atol: 1.0e-5) |> Nx.to_number() == 1
      after
        Nx.Defn.default_options(compiler: Nx.Defn.Evaluator)
      end
    end
  end
end
