defmodule NxCL.TestSupport.Trace do
  @moduledoc """
  Counts the executor's control steps with Erlang call tracing, so `lib/` has
  no counters. `run/1` runs a function in the calling process and returns
  `{result, counts}`:

    * `:predicate_reads` - calls of `NxCL.Compiler.Executor.truthy?/3`, each a
      scalar predicate read back (a `cond` clause or a dynamic `while` condition).
    * `:segment_runs` - calls of `NxCL.Compiler.Executor.eval!/3`, each a
      straight-line segment run natively.
    * `:scope_runs` - calls of `NxCL.Compiler.Executor.run_sub/3`: every `while`
      body run, predicate scope and `cond` branch. A dynamic loop's body runs are
      `scope_runs - predicate_reads`.
    * `:host_calls` - calls of `NxCL.Compiler.Executor.Host.run/3` that run a
      function (an `:io_call` with no function runs nothing).
    * `:callback_inputs`, `:callback_input_bytes` - the tensors a callback takes
      (one per leaf of `in_template`) and their bytes. Counted from the entry's
      templates, so an extra read cannot change them.
    * `:host_reads`, `:host_read_bytes` - the `NxCL.Native.buffer_read/2` calls that
      `NxCL.Compiler.Executor.Host` makes, and the bytes they ask for. Observed, so
      a read of another buffer, or of more bytes than a template holds, changes
      them. Other reads (the executor's own output and predicate reads) do not count.
    * `:callback_outputs` - the tensors a `:runtime_call` returns (one per leaf of
      its output template).

  A read only reaches the collector because `run/1` sets a global pattern on
  `buffer_read/2`. `NxCL.TestSupport.NoFallback` mutes the traced process from
  `Host.read/2` on, so the callback's `Nx.BinaryBackend` calls do not flood the
  trace, and that mute would hide the reads. The pattern on `buffer_read/2` lifts
  the mute for the call, and a pattern on `NxCL.Native.ok!/2` mutes again once the
  read returns. `run/1` sets both patterns on each call and clears them at the end,
  because tests that trace `buffer_read/2` themselves reset it.

  `run/1` raises if a trace pattern matches no function, so a renamed executor
  function fails the test and does not leave a count at zero. A test that expects
  zero should also assert a count that must be above zero (such as `scope_runs`).
  The executor must run in the caller, and the test must be `async: false`. Do not
  nest `run/1` or use it inside `NxCL.TestSupport.NoFallback.trace/1`.
  """

  alias NxCL.TestSupport.Collector

  @empty %{
    predicate_reads: 0,
    segment_runs: 0,
    scope_runs: 0,
    host_calls: 0,
    callback_inputs: 0,
    callback_input_bytes: 0,
    callback_outputs: 0,
    host_reads: 0,
    host_read_bytes: 0
  }

  @read {NxCL.Native, :buffer_read, 2}
  @read_done {NxCL.Native, :ok!, 2}

  @doc "Runs `fun` and returns `{result, counts}`."
  @spec run((-> result)) :: {result, %{atom() => non_neg_integer()}} when result: var
  def run(fun) do
    install_patterns()
    install_read_patterns()
    collector = Collector.start(@empty, &count(&2, &1))
    Collector.trace_self(collector)

    try do
      result = fun.()
      {result, Collector.stop(collector)}
    after
      Collector.discard(collector)
      clear_read_patterns()
    end
  end

  defp count(counts, {:trace, _pid, :call, {NxCL.Compiler.Executor, :truthy?, _args}, _caller}),
    do: bump(counts, :predicate_reads)

  defp count(counts, {:trace, _pid, :call, {NxCL.Compiler.Executor, :eval!, _args}, _caller}),
    do: bump(counts, :segment_runs)

  defp count(counts, {:trace, _pid, :call, {NxCL.Compiler.Executor, :run_sub, _args}, _caller}),
    do: bump(counts, :scope_runs)

  defp count(
         counts,
         {:trace, _pid, :call, {NxCL.Compiler.Executor.Host, :run, [entry | _]}, _caller}
       ),
       do: host_run(counts, entry)

  defp count(
         counts,
         {:trace, _pid, :call, {NxCL.Native, :buffer_read, [_buf, size]},
          {NxCL.Compiler.Executor.Host, _fun, _arity}}
       ),
       do: counts |> bump(:host_reads) |> bump(:host_read_bytes, size)

  defp count(counts, _other), do: counts

  defp host_run(counts, %{kind: :io_call, fun: nil}), do: counts

  defp host_run(counts, entry) do
    leaves = Nx.Defn.Composite.flatten_list([entry.in_template])
    uploads = if entry.kind == :runtime_call, do: leaf_count(entry.out_template), else: 0

    counts
    |> bump(:host_calls)
    |> bump(:callback_inputs, length(leaves))
    |> bump(:callback_input_bytes, leaves |> Enum.map(&Nx.byte_size/1) |> Enum.sum())
    |> bump(:callback_outputs, uploads)
  end

  defp leaf_count(template), do: length(Nx.Defn.Composite.flatten_list([template]))

  defp bump(counts, key, n \\ 1), do: Map.update!(counts, key, &(&1 + n))

  # Global patterns, so a call from any module reaches the collector. A read
  # lifts the mute `NxCL.TestSupport.NoFallback` sets in `Host.read/2`; the
  # `ok!/2` of a callback argument sets it again.
  defp install_read_patterns() do
    Code.ensure_loaded!(NxCL.Native)

    1 = :erlang.trace_pattern(@read, [{:_, [], [{:silent, false}, {:message, {:caller}}]}], [])

    1 =
      :erlang.trace_pattern(
        @read_done,
        [{[:_, "could not read a callback argument"], [], [{:silent, true}]}],
        []
      )
  end

  defp clear_read_patterns() do
    :erlang.trace_pattern(@read, false, [])
    :erlang.trace_pattern(@read_done, false, [])
  end

  # Set once per VM. The `Host.run/3` and `put_results/3` patterns match the ones
  # `NxCL.TestSupport.NoFallback` sets, because a pattern on a function replaces the
  # earlier one. Each pattern must match exactly one function.
  defp install_patterns() do
    if :persistent_term.get({__MODULE__, :installed}, false) == false do
      Code.ensure_loaded!(NxCL.Compiler.Executor)
      Code.ensure_loaded!(NxCL.Compiler.Executor.Host)
      spec = [{:_, [], [{:message, {:caller}}]}]

      for {mod, fun, arity} <- [
            {NxCL.Compiler.Executor, :truthy?, 3},
            {NxCL.Compiler.Executor, :eval!, 3},
            {NxCL.Compiler.Executor, :run_sub, 3},
            {NxCL.Compiler.Executor.Host, :run, 3}
          ] do
        case :erlang.trace_pattern({mod, fun, arity}, spec, [:local]) do
          1 -> :ok
          n -> raise "trace pattern #{inspect(mod)}.#{fun}/#{arity} matched #{n} functions, not 1"
        end
      end

      # The mute that `install_read_patterns/0` sets ends here, as in `NoFallback`.
      1 =
        :erlang.trace_pattern(
          {NxCL.Compiler.Executor, :put_results, 3},
          [{:_, [], [{:silent, false}]}],
          [:local]
        )

      :persistent_term.put({__MODULE__, :installed}, true)
    end
  end
end
