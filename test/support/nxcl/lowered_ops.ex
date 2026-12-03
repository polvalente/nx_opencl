defmodule NxCL.TestSupport.LoweredOps do
  @moduledoc """
  The ops `NxCL.Compiler.Lower` lowers, read from the compiled module, and the ops
  a graph reaches when it is lowered.

  `derived/0` reads the debug info of `NxCL.Compiler.Lower` and collects what each
  `expand/2` clause matches: the literal `op:` of its head, or the atoms its guard
  compares `op` with (`op in @unary_ops` is a chain of `=:=` in the stored code),
  and the `Nx.Block` structs it names. The last clause, which takes any other op,
  adds nothing. A key is an op atom, or `{:block, struct_module}`. Every struct module
  of `Nx.Block` is also a key, since a block with no clause lowers its default.

  `reached/1` walks a graph the way the lowering does: the operands of a node, every
  `cond` branch, the `while` condition and body, and the default of a block that
  lowers through it. It does not enter a native block's default or a `fun` body.
  """

  alias Nx.Defn.Composite
  alias Nx.Defn.Tree
  alias Nx.Tensor, as: T
  alias NxCL.Compiler.Lower.Block

  @doc "The keys of the ops the `expand/2` clauses of `NxCL.Compiler.Lower` match."
  @spec derived() :: MapSet.t()
  def derived do
    clauses = expand_clauses()
    check_catch_all!(List.last(clauses))

    clauses
    |> Enum.flat_map(&clause_keys/1)
    |> MapSet.new()
    |> MapSet.union(nx_blocks())
  end

  @doc "The keys of the ops the lowering reaches in `output`, an expression or container."
  @spec reached(Nx.Container.t()) :: MapSet.t()
  def reached(output) do
    {_ids, keys} = walk_all([output], {MapSet.new(), MapSet.new()})
    keys
  end

  defp expand_clauses do
    beam = :code.which(NxCL.Compiler.Lower)

    unless is_list(beam) do
      raise "the beam of NxCL.Compiler.Lower is not on disk (#{inspect(beam)}), " <>
              "so its debug info cannot be read"
    end

    {:ok, {_, [debug_info: {:debug_info_v1, backend, data}]}} =
      :beam_lib.chunks(beam, [:debug_info])

    {:ok, %{definitions: definitions}} =
      backend.debug_info(:elixir_v1, NxCL.Compiler.Lower, data, [])

    {{:expand, 2}, :defp, _meta, clauses} = List.keyfind(definitions, {:expand, 2}, 0)
    clauses
  end

  # The last clause takes any op that no clause above lowers. If it is not the one
  # that raises "does not lower", the reading of the clauses is wrong.
  defp check_catch_all!({_meta, [node, _state], guards, _body}) do
    case {expr_pairs(node)[:op], guards} do
      {{name, _, context}, []} when is_atom(name) and is_atom(context) -> :ok
      other -> raise "the last expand/2 clause is not a catch-all: #{inspect(other)}"
    end
  end

  defp clause_keys({_meta, [node, _state], guards, _body}) do
    pairs = expr_pairs(node)

    case pairs[:op] do
      :block -> block_keys(pairs[:args], guards)
      op when is_atom(op) -> [op]
      {name, _, context} when is_atom(name) and is_atom(context) -> compared_ops(guards, name)
    end
  end

  # The pairs of the `%Nx.Defn.Expr{}` pattern in a clause head.
  defp expr_pairs(node) do
    {_, pairs} =
      Macro.prewalk(node, nil, fn
        {:%, _, [Nx.Defn.Expr, {:%{}, _, pairs}]} = ast, _ -> {ast, pairs}
        ast, acc -> {ast, acc}
      end)

    pairs
  end

  # The atoms a guard compares the variable `name` with, as in `op in [:a, :b]`.
  defp compared_ops(guards, name) do
    {_, ops} =
      Macro.prewalk(guards, [], fn
        {{:., _, [:erlang, :"=:="]}, _, [{^name, _, context}, op]} = ast, acc
        when is_atom(context) and is_atom(op) ->
          {ast, [op | acc]}

        ast, acc ->
          {ast, acc}
      end)

    ops
  end

  # A block clause names its struct in the head (`%Nx.Block.Phase{}`) or tests it
  # in the guard (`is_map_key(mod, %{Nx.Block.CumulativeSum => :cumulative_sum})`).
  defp block_keys(args, guards) do
    {_, in_head} =
      Macro.prewalk(args, [], fn
        {:%, _, [module, _]} = ast, acc when is_atom(module) -> {ast, [module | acc]}
        ast, acc -> {ast, acc}
      end)

    {_, in_guard} =
      Macro.prewalk(guards, [], fn
        {:%{}, _, pairs} = ast, acc when is_list(pairs) ->
          {ast, Enum.map(pairs, fn {module, _} -> module end) ++ acc}

        ast, acc ->
          {ast, acc}
      end)

    Enum.map(in_head ++ in_guard, &{:block, &1})
  end

  defp nx_blocks do
    {:ok, modules} = :application.get_key(:nx, :modules)

    for module <- modules,
        String.starts_with?(Atom.to_string(module), "Elixir.Nx.Block."),
        Code.ensure_loaded?(module),
        function_exported?(module, :__struct__, 0),
        into: MapSet.new(),
        do: {:block, module}
  end

  defp walk_all(containers, acc) do
    containers
    |> Composite.flatten_list()
    |> Enum.reduce(acc, &walk/2)
  end

  defp walk(%T{data: %Nx.Defn.Expr{id: id}} = node, {ids, keys} = acc) do
    if MapSet.member?(ids, id), do: acc, else: visit(node, {MapSet.put(ids, id), keys})
  end

  # The reduce that owns a `fun` reads its steps; the lowering does not expand it.
  defp visit(%T{data: %Nx.Defn.Expr{op: :fun}}, {ids, keys}), do: {ids, MapSet.put(keys, :fun)}

  defp visit(
         %T{data: %Nx.Defn.Expr{op: :block, args: [struct, _operands, default, _fun]}} = node,
         {ids, keys}
       ) do
    acc = operands(node, {ids, MapSet.put(keys, {:block, struct.__struct__})})

    case Block.decision(struct) do
      :default -> walk_all([default], acc)
      :native -> acc
    end
  end

  defp visit(
         %T{data: %Nx.Defn.Expr{op: :while, args: [_initial, _arg, pred, body]}} = node,
         {ids, keys}
       ) do
    acc = operands(node, {ids, MapSet.put(keys, :while)})
    walk_all([pred, body], acc)
  end

  defp visit(%T{data: %Nx.Defn.Expr{op: op}} = node, {ids, keys}),
    do: operands(node, {ids, MapSet.put(keys, op)})

  # `:scope` skips the parts of a node that open a scope; the clauses above walk
  # the ones the lowering lowers.
  defp operands(node, acc) do
    {_args, acc} = Tree.apply_args(node, :scope, acc, fn dep, acc -> {dep, walk(dep, acc)} end)
    acc
  end
end
