defmodule NxCL.Compiler.LowerTest do
  @moduledoc """
  The programs `NxCL.Compiler.Lower` builds for small functions.
  """

  use ExUnit.Case, async: true
  import Nx.Defn
  import NxCL.TestSupport, only: [lower: 2]

  alias NxCL.Compiler.Instruction
  alias NxCL.Compiler.Program

  @f32 {:f, 32}

  defn count_up(n) do
    while n, Nx.less(n, 10) do
      n + 1
    end
  end

  defn counter_last(x) do
    {acc, _k} =
      while {acc = x, k = 0}, k < 5 do
        {acc + 1, k + 1}
      end

    acc
  end

  defn counter_mid_step(x) do
    {acc, _k, _y} =
      while {acc = x, k = 0, y = x}, k < 10 do
        {acc + 1, k + 3, y}
      end

    acc
  end

  defn counter_down_mid(x) do
    {acc, _k, _y} =
      while {acc = x, k = 7, y = x}, k > 0 do
        {acc + 1, k + -2, y}
      end

    acc
  end

  defn counter_bound(x, n) do
    {acc, _k, _n} =
      while {acc = x, k = 0, n}, k < n do
        {acc + 1, k + 1, n}
      end

    acc
  end

  defn sum_not_counter(x) do
    {_i, acc} =
      while {i = 0, acc = x}, Nx.sum(acc) < 20 do
        {i + 1, acc + 1}
      end

    acc
  end

  defn other_counter(x, s) do
    {_i, _j, acc} =
      while {i = 0, j = s, acc = x}, j < 5 do
        {i + 1, j + 1, acc + 1}
      end

    acc
  end

  defn nested_counter_last(x) do
    {acc, _o} =
      while {acc = x, o = 0}, o < 3 do
        {acc, _k} =
          while {acc, k = 0}, k < 4 do
            {acc + 1, k + 1}
          end

        {acc, o + 1}
      end

    acc
  end

  defp while_attrs(program) do
    assert [%Instruction{op: :while, attrs: attrs}] = program.instructions
    attrs
  end

  test "dot + add + sigmoid lowers instruction by instruction" do
    program =
      lower(
        fn x, w, b -> x |> Nx.dot(w) |> Nx.add(b) |> Nx.sigmoid() end,
        [Nx.iota({1, 2}, type: :f32), Nx.iota({2, 3}, type: :f32), Nx.iota({1, 3}, type: :f32)]
      )

    assert %Program{
             inputs: [{@f32, {1, 2}}, {@f32, {2, 3}}, {@f32, {1, 3}}],
             captures: [],
             constants: [],
             outputs: [{:result, 5}],
             ref_counts: %{
               {:input, 0} => 1,
               {:input, 1} => 1,
               {:input, 2} => 1,
               {:result, 0} => 1,
               {:result, 1} => 1,
               {:result, 2} => 1,
               {:result, 3} => 1,
               {:result, 4} => 1,
               {:result, 5} => 1
             }
           } = program

    # The dot is two reshapes to [b, m, k] and [b, k, n], one batched_gemm, and a reshape back.
    assert [
             %Instruction{op: :reshape, operands: [{:input, 0}], out_shape: {1, 1, 2}},
             %Instruction{op: :reshape, operands: [{:input, 1}], out_shape: {1, 2, 3}},
             %Instruction{
               op: :batched_gemm,
               operands: [{:result, 0}, {:result, 1}],
               out_type: @f32,
               out_shape: {1, 1, 3},
               attrs: [1, 1, 3, 2]
             },
             %Instruction{op: :reshape, operands: [{:result, 2}], out_shape: {1, 3}},
             %Instruction{
               op: :add,
               operands: [{:result, 3}, {:input, 2}],
               out_type: @f32,
               out_shape: {1, 3},
               attrs: []
             },
             %Instruction{
               op: :sigmoid,
               operands: [{:result, 4}],
               out_type: @f32,
               out_shape: {1, 3},
               attrs: []
             }
           ] = program.instructions
  end

  test "an ignored first argument keeps the input positions" do
    program = lower(fn _a, b -> Nx.exp(b) end, [Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])])

    assert [nil, {@f32, {2}}] = program.inputs
    assert [%Instruction{op: :exp, operands: [{:input, 1}]}] = program.instructions
  end

  test "trailing unused arguments are kept" do
    program = lower(fn a, _b -> Nx.exp(a) end, [Nx.tensor([1.0]), Nx.tensor([2.0])])
    assert [{@f32, {1}}, nil] = program.inputs
  end

  test "a scalar constant goes in the constants table" do
    program = lower(fn x -> Nx.add(x, 2.0) end, [Nx.tensor(1.0)])

    assert [{2.0, @f32}] = program.constants
    assert [%Instruction{op: :add, operands: [{:const, 0}, {:input, 0}]}] = program.instructions
  end

  test "a literal tensor goes in the captures" do
    literal = Nx.tensor([1.0, 2.0])
    program = lower(fn x -> Nx.add(x, literal) end, [Nx.tensor([3.0, 4.0])])

    assert [^literal] = program.captures
    assert [%Instruction{op: :add, operands: [{:input, 0}, {:capture, 0}]}] = program.instructions
  end

  test "reshape and squeeze carry the alias attr" do
    program =
      lower(fn x -> x |> Nx.reshape({1, 3}) |> Nx.squeeze() end, [Nx.iota({3}, type: :f32)])

    assert [
             %Instruction{op: :reshape, attrs: [:alias], out_shape: {1, 3}},
             %Instruction{op: :squeeze, attrs: [:alias], out_shape: {3}}
           ] = program.instructions
  end

  test "a shared node is lowered once and counted twice" do
    program =
      lower(
        fn x ->
          y = Nx.negate(x)
          Nx.add(y, y)
        end,
        [Nx.tensor([1.0])]
      )

    assert [%Instruction{op: :negate}, %Instruction{op: :add}] = program.instructions
    assert program.ref_counts[{:result, 0}] == 2
  end

  describe "containers" do
    test "outputs are the flattened leaves and the template keeps the shape" do
      program =
        lower(fn x -> {Nx.exp(x), %{b: Nx.negate(x)}} end, [Nx.tensor([1.0, 2.0])])

      assert [{:result, 0}, {:result, 1}] = program.outputs
      assert {%Nx.Tensor{}, %{b: %Nx.Tensor{}}} = program.output_template
    end

    test "an output that is an input passes through as a ref" do
      program = lower(fn x -> {x, Nx.exp(x)} end, [Nx.tensor([1.0])])
      assert [{:input, 0}, {:result, 0}] = program.outputs
      assert program.ref_counts[{:input, 0}] == 2
    end

    test "container arguments are flattened in order" do
      program =
        lower(
          fn %{a: a, b: b} -> Nx.add(a, b) end,
          [%{a: Nx.tensor([1.0]), b: Nx.tensor([2.0])}]
        )

      assert [{@f32, {1}}, {@f32, {1}}] = program.inputs
    end
  end

  describe "unsupported input" do
    test "an op that is not lowered raises with the fixed prefix" do
      # Every Nx 1.0 op lowers, so the node carries an op Nx does not define.
      unknown = fn x ->
        %{x | data: %Nx.Defn.Expr{id: make_ref(), op: :not_an_nx_op, args: [x], context: nil}}
      end

      assert_raise ArgumentError, ~r/^does not lower op :not_an_nx_op/, fn ->
        lower(unknown, [Nx.tensor([1.0, 2.0])])
      end
    end

    test "a scalar constant mixed with a tensor lowers with no broadcast" do
      program = lower(fn x -> Nx.add(x, 1.0) end, [Nx.tensor([1.0, 2.0])])
      assert [%Instruction{op: :add, out_shape: {2}}] = program.instructions
    end

    test "a dot on another dtype and a vector dot lower to batched_gemm" do
      ints =
        lower(fn x, y -> Nx.dot(x, y) end, [
          Nx.iota({2, 2}, type: :s32),
          Nx.iota({2, 2}, type: :s32)
        ])

      assert %Instruction{op: :batched_gemm, out_type: {:s, 32}} = Enum.at(ints.instructions, 2)

      vec = lower(fn x, y -> Nx.dot(x, y) end, [Nx.tensor([1.0, 2.0]), Nx.tensor([1.0, 2.0])])

      assert %Instruction{op: :batched_gemm, out_shape: {1, 1, 1}, attrs: [1, 1, 1, 2]} =
               Enum.at(vec.instructions, 2)
    end

    test "a dot with batch and several contracted axes transposes one side" do
      program =
        lower(
          fn x, y -> Nx.dot(x, [2, 1], [0], y, [1, 2], [0]) end,
          [Nx.iota({2, 3, 4}), Nx.iota({2, 4, 3, 5})]
        )

      assert [:transpose, :reshape, :reshape, :batched_gemm, :reshape] ==
               Enum.map(program.instructions, & &1.op)

      assert %Instruction{attrs: [2, 1, 5, 12], out_shape: {2, 1, 5}} =
               Enum.at(program.instructions, 3)
    end

    test "a while loop lowers to one instruction with a cond and a body" do
      program = lower(&count_up/1, [Nx.tensor(0)])

      assert [%Instruction{op: :while, operands: [{:input, 0}], attrs: attrs}] =
               program.instructions

      assert program.outputs == [{:result, 0, 0}]

      assert {[%Instruction{op: :less, operands: [{:carry, 0}, {:const, _}]}], cond_outs} =
               attrs[:cond]

      assert cond_outs == [{:result, 0}]

      assert {[%Instruction{op: :add, operands: [{:const, _}, {:carry, 0}]}], _outs} =
               attrs[:body]
    end

    test "a counter in any leaf of the carry gives a static count" do
      x = Nx.tensor([1.0, 2.0])

      assert 5 == while_attrs(lower(&counter_last/1, [x]))[:static]
      assert 4 == while_attrs(lower(&counter_mid_step/1, [x]))[:static]
      assert 4 == while_attrs(lower(&counter_down_mid/1, [x]))[:static]
    end

    test "a counter against a tensor, or a predicate that reads another leaf, stays dynamic" do
      x = Nx.tensor([1.0, 2.0])
      n = Nx.tensor(3)

      refute Keyword.has_key?(while_attrs(lower(&counter_bound/2, [x, n])), :static)
      refute Keyword.has_key?(while_attrs(lower(&sum_not_counter/1, [x])), :static)
      refute Keyword.has_key?(while_attrs(lower(&other_counter/2, [x, n])), :static)
    end

    test "a static loop nested in a static loop keeps both counts" do
      attrs = while_attrs(lower(&nested_counter_last/1, [Nx.tensor([1.0, 2.0])]))
      assert 3 == attrs[:static]

      {instrs, _outs} = attrs[:body]
      assert [%Instruction{attrs: inner}] = Enum.filter(instrs, &(&1.op == :while))
      assert 4 == inner[:static]
    end
  end
end
