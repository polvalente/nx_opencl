defmodule NxCL.LinalgTest.Custom do
  @moduledoc false
  defstruct []
end

defmodule NxCL.LinalgTest do
  @moduledoc """
  Differential rows for `cholesky`, `triangular_solve`, `solve`, `determinant`,
  `qr`, `eigh`, `svd`, `lu`, `all_close`, `top_k` and a user block. `qr`, `eigh`,
  `svd` and `lu` have factors that may differ from the reference in sign and
  order, so they use the invariant checks of `NxCL.TestSupport.Factors`.

  Inputs are well conditioned: a Cholesky input is `L L^H` for a lower factor with a
  diagonal of about 2; a triangular solve gets a dense matrix with a diagonal of
  about 2, so a solver that read the wrong triangle shows. Integer types use fixed
  small matrices. Sizes are 1, 3, 64 and 257 for `f32`, `f64`, `c64` and `c128`.
  Half types and integers stop at 3: a `bf16` factorization rounds at every step,
  so the two sides drift apart at 64 by more than the tolerance, and 64 integer
  rows would overflow.

  `Nx.BinaryBackend` is wrong or raises in two cases, so those rows state the
  answer:

    * `cholesky` on `f64` and `c128`: the reference divides by `l_jj + 1.0e-10`,
      an error of 1e-10 against a tolerance of 1e-12. The answer is the factor the
      input was built from.
    * `solve` and `triangular_solve` on a singular matrix: the reference raises.
      The compiler returns infinities and NaN, as a device does.
  """
  use ExUnit.Case, async: false

  import NxCL.TestSupport.Compare
  import NxCL.TestSupport.Factors

  alias NxCL.TestSupport.Gen

  @moduletag :opencl
  @moduletag timeout: 1_800_000

  @types [
    {:u, 8},
    {:u, 16},
    {:u, 32},
    {:u, 64},
    {:s, 8},
    {:s, 16},
    {:s, 32},
    {:s, 64},
    {:f, 16},
    {:bf, 16},
    {:f, 32},
    {:f, 64},
    {:c, 64},
    {:c, 128}
  ]

  @needs %{{:f, 64} => :fp64, {:c, 128} => :fp64, {:f, 16} => :fp16}

  defp integer?({kind, _}), do: kind in [:s, :u]
  defp complex?({kind, _}), do: kind == :c
  defp wide?(type), do: type in [{:f, 32}, {:f, 64}, {:c, 64}, {:c, 128}]
  defp double?(type), do: type in [{:f, 64}, {:c, 128}]

  defp sizes(type), do: if(wide?(type), do: [1, 3, 64, 257], else: [1, 3])

  defp wide_type(type), do: if(complex?(type), do: {:c, 128}, else: {:f, 64})

  defp dense(n, type, seed) do
    wide = wide_type(type)
    r = Gen.random({n, n}, wide, seed: NxCL.TestSupport.Compare.seed() + seed)
    scaled = Nx.multiply(r, Nx.tensor(0.1 / :math.sqrt(n), type: {:f, 64}))
    Nx.add(scaled, Nx.multiply(Nx.eye(n), Nx.tensor(2.0, type: {:f, 64})))
  end

  defp factor(n, type, seed) do
    d = dense(n, type, seed)
    diag = Nx.real(Nx.take_diagonal(d))
    strict = Nx.tril(d, k: -1)
    Nx.add(strict, Nx.make_diagonal(diag))
  end

  defp gram(l) do
    lh = if Nx.Type.complex?(Nx.type(l)), do: Nx.conjugate(Nx.transpose(l)), else: Nx.transpose(l)
    Nx.dot(l, lh)
  end

  # The half types round at every operation, and the reference truncates where the
  # device rounds to nearest. A determinant is a sum of products that cancel, so on
  # general values the two sides differ by more than the tolerance. Whole numbers
  # keep every product and sum exact, so those rows test the lowering, not rounding.
  defp whole(x, {kind, 16}) when kind in [:f, :bf], do: Nx.round(x)
  defp whole(x, _type), do: x

  defp triangular_from_4(x, n, {kind, 16}) when n > 3 and kind in [:f, :bf], do: Nx.triu(x)
  defp triangular_from_4(x, _n, _type), do: x

  # The wide types get a diagonally dominant matrix: a random one can be nearly
  # singular, and then its determinant cancels to a value that the rounding of either
  # side decides. The other types get whole numbers (see `whole/2`). From 4 on,
  # `determinant` runs `lu`, which divides. On a half type the reference truncates and
  # the device rounds to nearest, so general values differ by more than the tolerance
  # (both are off from the exact value). An upper triangular matrix has no row swap and
  # no division, so those rows stay exact.
  defp det_matrix(n, type, seed) do
    if wide?(type) do
      dense(n, type, seed) |> Nx.as_type(type)
    else
      Gen.random({n, n}, type, seed: NxCL.TestSupport.Compare.seed() + seed)
      |> whole(type)
      |> triangular_from_4(n, type)
    end
  end

  defp stack_of(count, fun), do: Nx.stack(for i <- 1..count, do: fun.(i))

  defp stacked_or_single(nil, fun), do: fun.(1)
  defp stacked_or_single(count, fun), do: stack_of(count, fun)

  defp int_matrix(1), do: Nx.tensor([[3]])
  defp int_matrix(3), do: Nx.tensor([[4, 1, 2], [1, 5, 1], [2, 1, 6]])

  defp small(type, n, batch \\ nil) do
    mat = fn i ->
      if integer?(type) do
        int_matrix(n) |> Nx.add(Nx.multiply(Nx.eye(n, type: :s32), i - 1)) |> Nx.as_type(type)
      else
        dense(n, type, 30 + i) |> Nx.as_type(type)
      end
    end

    if batch, do: stack_of(batch, mat), else: mat.(1)
  end

  defp batches(3), do: [nil, 2, 4]
  defp batches(_), do: [nil, 2]

  defp spd_ints(a) do
    # Symmetric and diagonally dominant: `a + a^T` plus `n` on the diagonal.
    n = elem(Nx.shape(a), tuple_size(Nx.shape(a)) - 1)
    sym = Nx.add(a, Nx.transpose(a, axes: transpose_axes(a)))
    Nx.add(sym, Nx.multiply(Nx.eye(n, type: Nx.type(a)), 3))
  end

  defp transpose_axes(a) do
    r = Nx.rank(a)
    Enum.to_list(0..(r - 3)//1) ++ [r - 1, r - 2]
  end

  defp small_or_dense(type, n, _batch) do
    if integer?(type), do: small(type, n), else: dense(n, type, 20) |> Nx.as_type(type)
  end

  defp batched(type, batch, n) do
    count = Enum.product(batch)

    stacked =
      stack_of(count, fn i ->
        small_or_dense(type, n, nil) |> Nx.add(Nx.multiply(Nx.eye(n, type: type), i - 1))
      end)

    Nx.reshape(stacked, List.to_tuple(batch ++ [n, n]))
  end

  defp rhs(type, n, left, m) do
    shape = if left, do: {n, m}, else: {m, n}
    Gen.random(shape, type, seed: NxCL.TestSupport.Compare.seed() + 4)
  end

  describe "cholesky" do
    for type <- @types do
      @tag requires: Map.get(@needs, type)
      test "on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))

        for n <- sizes(type), batch <- batches(n) do
          factors = fn i -> factor(n, type, 10 + i) end

          if integer?(type) do
            a = small(type, n, batch) |> spd_ints()
            assert_same(&Nx.LinAlg.cholesky/1, [a])
          else
            a = stacked_or_single(batch, &gram(factors.(&1))) |> Nx.as_type(type)

            if double?(type) do
              l = stacked_or_single(batch, factors) |> Nx.as_type(type)
              assert_expected(&Nx.LinAlg.cholesky/1, [a], l)
            else
              assert_same(&Nx.LinAlg.cholesky/1, [a])
            end
          end
        end
      end
    end

    for type <- [{:f, 32}, {:c, 64}] do
      test "a matrix that is not positive definite, or singular, matches on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))
        not_pd = Nx.tensor([[1.0, 2.0], [2.0, 1.0]]) |> Nx.as_type(type)
        singular = Nx.tensor([[1.0, 2.0], [2.0, 4.0]]) |> Nx.as_type(type)
        ill = Nx.tensor([[1.0, 1.0], [1.0, 1.0001]]) |> Nx.as_type(type)

        for a <- [not_pd, singular, ill] do
          assert_same(&Nx.LinAlg.cholesky/1, [a])
        end
      end
    end
  end

  @all_options for left <- [true, false],
                   lower <- [true, false],
                   t <- [:none, :transpose, :conjugate],
                   do: [left_side: left, lower: lower, transform_a: t]
  @some_options [
    [left_side: true, lower: true, transform_a: :none],
    [left_side: true, lower: false, transform_a: :transpose],
    [left_side: false, lower: true, transform_a: :none],
    [left_side: false, lower: false, transform_a: :conjugate]
  ]

  describe "triangular_solve" do
    for type <- @types do
      @tag requires: Map.get(@needs, type)
      test "on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))

        # The reference takes tens of seconds a row at 257. There one left-side and one
        # right-side option run, with no vector right-hand side, and one batched row.
        for n <- sizes(type) do
          options =
            cond do
              n <= 3 -> @all_options
              n >= 257 -> [Enum.at(@some_options, 0), Enum.at(@some_options, 2)]
              true -> @some_options
            end

          a = small_or_dense(type, n, nil)

          for opts <- options do
            b = rhs(type, n, opts[:left_side], 2)
            assert_same(&Nx.LinAlg.triangular_solve(&1, &2, opts), [a, b])
          end

          if n < 257 do
            for opts <- Enum.take(options, 4) do
              b = Gen.random({n}, type, seed: NxCL.TestSupport.Compare.seed() + 5)
              assert_same(&Nx.LinAlg.triangular_solve(&1, &2, opts), [a, b])
            end
          end
        end

        # Batched at every size: a leading batch of 3, then {2, 2}; one of 2 at 257, with
        # one option.
        for n <- sizes(type),
            batch <- if(n >= 257, do: [[2]], else: [[3], [2, 2]]),
            opts <- if(n >= 257, do: Enum.take(@some_options, 1), else: @some_options) do
          a = batched(type, batch, n)
          shape = List.to_tuple(batch ++ if(opts[:left_side], do: [n, 2], else: [2, n]))
          b = Gen.random(shape, type, seed: NxCL.TestSupport.Compare.seed() + 6)
          assert_same(&Nx.LinAlg.triangular_solve(&1, &2, opts), [a, b])

          vector =
            Gen.random(List.to_tuple(batch ++ [n]), type,
              seed: NxCL.TestSupport.Compare.seed() + 7
            )

          assert_same(&Nx.LinAlg.triangular_solve(&1, &2, opts), [a, vector])
        end
      end
    end

    test "operands of different types solve in the floating type that holds both" do
      a = dense(3, {:f, 32}, 20) |> Nx.as_type(:f32)
      ai = int_matrix(3) |> Nx.as_type(:s32)
      bf = Gen.random({3, 2}, {:f, 32})
      bi = Gen.random({3, 2}, {:s, 32})
      bc = Gen.random({3, 2}, {:c, 64})

      for {x, y} <- [{a, bi}, {ai, bf}, {a, bc}, {ai, bc}] do
        assert_same(&Nx.LinAlg.triangular_solve/2, [x, y])
      end
    end

    test "a zero on the diagonal gives infinities and NaN where the reference raises" do
      a = Nx.tensor([[1.0, 0.0], [1.0, 0.0]])
      b = Nx.tensor([1.0, 2.0])

      assert_raise ArgumentError, ~r/singular/, fn ->
        Nx.Defn.jit(&Nx.LinAlg.triangular_solve/2, compiler: Nx.Defn.Evaluator).(a, b)
      end

      result = Nx.Defn.jit(&Nx.LinAlg.triangular_solve/2, compiler: NxCL.Compiler).(a, b)
      assert Nx.to_flat_list(result) == [1.0, :infinity]
    end
  end

  describe "solve" do
    for type <- @types do
      @tag requires: Map.get(@needs, type)
      test "on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))

        for n <- sizes(type) do
          # The eager run at 257 replays the same default expression op by op for about
          # 20 s a row and covers no op the smaller rows miss, so it runs below 257 only.
          eager = [backend: n < 257]
          a = small_or_dense(type, n, nil)
          vector = Gen.random({n}, type, seed: NxCL.TestSupport.Compare.seed() + 8)
          matrix = Gen.random({n, 2}, type, seed: NxCL.TestSupport.Compare.seed() + 9)

          # The reference takes tens of seconds a row at 257: there the vector and the
          # batched matrix right-hand sides are left out.
          if n < 257, do: assert_same(&Nx.LinAlg.solve/2, [a, vector], eager)
          assert_same(&Nx.LinAlg.solve/2, [a, matrix], eager)

          count = if n >= 257, do: 2, else: 3
          a = small(type, n, count)
          b = Gen.random({count, n}, type, seed: NxCL.TestSupport.Compare.seed() + 10)
          assert_same(&Nx.LinAlg.solve/2, [a, b], eager)

          if n < 257 do
            b = Gen.random({count, n, 2}, type, seed: NxCL.TestSupport.Compare.seed() + 11)
            assert_same(&Nx.LinAlg.solve/2, [a, b], eager)
          end
        end
      end
    end

    # The condition number is about 4e4, so a solve loses about 4 digits: in `f32` the two
    # sides can differ by `4e4 * 6e-8 = 2.4e-3` of the answer (entries near 1e4), and the
    # tolerance of 1e-2 leaves 4 times that. In `f64` the error is about 4e-12 at most,
    # and 1e-9 leaves 250 times that.
    test "an ill-conditioned matrix matches in f32" do
      a = Nx.tensor([[1.0, 1.0], [1.0, 1.0001]])

      assert_same(&Nx.LinAlg.solve/2, [a, Nx.tensor([1.0, 2.0])], rtol: 1.0e-2, atol: 1.0e-2)
    end

    @tag requires: :fp64
    test "an ill-conditioned matrix matches in f64" do
      a = Nx.tensor([[1.0, 1.0], [1.0, 1.0001]], type: :f64)

      assert_same(&Nx.LinAlg.solve/2, [a, Nx.tensor([1.0, 2.0], type: :f64)],
        rtol: 1.0e-9,
        atol: 1.0e-9
      )
    end

    test "a singular matrix gives NaN where the reference raises" do
      a = Nx.tensor([[1.0, 2.0], [2.0, 4.0]])
      b = Nx.tensor([1.0, 2.0])

      assert_raise ArgumentError, ~r/singular/, fn ->
        Nx.Defn.jit(&Nx.LinAlg.solve/2, compiler: Nx.Defn.Evaluator).(a, b)
      end

      result = Nx.Defn.jit(&Nx.LinAlg.solve/2, compiler: NxCL.Compiler).(a, b)
      assert Enum.all?(Nx.to_flat_list(result), &(&1 == :nan))
    end
  end

  describe "qr, eigh, svd, lu, determinant" do
    for type <- @types do
      @tag requires: Map.get(@needs, type)
      test "on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))

        for shape <- [{3, 3}, {4, 3}, {3, 5}, {2, 4, 4}] do
          x = Gen.random(shape, type, seed: NxCL.TestSupport.Compare.seed() + 40)
          assert_factors(:qr, &Nx.LinAlg.qr/1, x)
          assert_factors(:qr, &Nx.LinAlg.qr(&1, mode: :complete), x)
          # SVD is not defined on complex input; Nx raises.
          unless complex?(type), do: assert_factors(:svd, &Nx.LinAlg.svd/1, x)
        end

        for shape <- [{3, 3}, {2, 4, 4}] do
          x = Gen.random(shape, type, seed: NxCL.TestSupport.Compare.seed() + 41)
          assert_factors(:lu, &Nx.LinAlg.lu/1, x)

          # Make it Hermitian here: on the device the sum would round to nearest, in the
          # reference it truncates, and the two inputs to `eigh` would differ.
          xt = Nx.transpose(x, axes: transpose_axes(x))
          sym = Nx.add(x, if(complex?(type), do: Nx.conjugate(xt), else: xt))
          assert_factors(:eigh, &Nx.LinAlg.eigh/1, sym)
        end

        for n <- [2, 3, 4, 5] do
          assert_same(&Nx.LinAlg.determinant/1, [det_matrix(n, type, 42)])
        end

        batch =
          if wide?(type),
            do: Nx.stack([det_matrix(3, type, 43), det_matrix(3, type, 44)]),
            else:
              Gen.random({2, 3, 3}, type, seed: NxCL.TestSupport.Compare.seed() + 43)
              |> whole(type)

        assert_same(&Nx.LinAlg.determinant/1, [batch])
      end
    end

    # Larger inputs: the defaults loop with `while`, so size shows in the time, not in
    # the lowering. A 64 x 64 `svd` takes about 2 s on the device.
    for type <- [{:f, 32}, {:c, 64}] do
      test "qr, eigh, svd and lu at 32 x 32, batched by 2, on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))
        x = Gen.random({2, 32, 32}, type, seed: NxCL.TestSupport.Compare.seed() + 44)
        xt = Nx.transpose(x, axes: [0, 2, 1])

        assert_factors(:qr, &Nx.LinAlg.qr/1, x)
        assert_factors(:lu, &Nx.LinAlg.lu/1, x)

        assert_factors(
          :eigh,
          &Nx.LinAlg.eigh/1,
          Nx.add(x, if(complex?(type), do: Nx.conjugate(xt), else: xt))
        )

        unless complex?(type), do: assert_factors(:svd, &Nx.LinAlg.svd/1, x)
      end
    end

    test "lu of a singular matrix matches" do
      a = Nx.tensor([[1.0, 2.0], [2.0, 4.0]])
      assert_factors(:lu, &Nx.LinAlg.lu/1, a)
    end
  end

  # `lu` on `f32` and integers is one device kernel. Where the BinaryBackend is too
  # slow, the default expression (`Nx.LinAlg.LU.lu/1`, a loop of small kernels), run on
  # the device, is the oracle. The kernel turns off multiply-add fusion, so `w -= l * u`
  # rounds twice, as in the default. Division in the kernel is not correctly rounded, so a
  # near-tie in the pivot column can still pick another row on some input. The rows that
  # compare P exactly use fixed seeds: a failure repeats, and a pivot tie stays a tie.
  describe "lu" do
    defp lu_input(shape, seed) do
      Gen.random(shape, {:f, 32}, seed: seed)
    end

    # The largest error of each identity of a factorization, computed on the device.
    defp lu_errors(a, p, l, u) do
      fun = fn a, p, l, u ->
        rank = Nx.rank(a)
        batch = Enum.to_list(0..(rank - 3)//1)
        mm = fn x, y -> Nx.dot(x, [rank - 1], batch, y, [rank - 2], batch) end
        axes = batch ++ [rank - 1, rank - 2]
        r = Nx.iota(Nx.shape(a), axis: rank - 2)
        c = Nx.iota(Nx.shape(a), axis: rank - 1)
        eye = r |> Nx.equal(c) |> Nx.as_type(:f32)
        biggest = fn t -> t |> Nx.abs() |> Nx.reduce_max() end

        %{
          residual: biggest.(Nx.subtract(mm.(mm.(p, l), u), a)),
          p_binary: biggest.(Nx.multiply(p, Nx.subtract(p, 1))),
          p_orthogonal: biggest.(Nx.subtract(mm.(Nx.transpose(p, axes: axes), p), eye)),
          l_shape: biggest.(Nx.subtract(Nx.multiply(l, Nx.less_equal(r, c)), eye)),
          u_shape: biggest.(Nx.multiply(u, Nx.greater(r, c)))
        }
      end

      Nx.Defn.jit(fun, compiler: NxCL.Compiler).(a, p, l, u)
      |> Map.new(fn {key, t} -> {key, Nx.to_number(t)} end)
    end

    defp max_diff(x, y), do: x |> Nx.subtract(y) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

    defp assert_lu_matches_default(shape, seed) do
      a = lu_input(shape, seed) |> Nx.backend_copy(NxCL.Backend)
      {p, l, u} = native = Nx.Defn.jit(&Nx.LinAlg.lu/1, compiler: NxCL.Compiler).(a)
      {op, ol, ou} = Nx.Defn.jit(&Nx.LinAlg.LU.lu/1, compiler: NxCL.Compiler).(a)

      assert {p.type, l.type, u.type} == {{:f, 32}, {:f, 32}, {:f, 32}}
      assert {p.shape, l.shape, u.shape} == {shape, shape, shape}

      # The backend path runs the same kernel.
      {ep, el, eu} =
        Nx.with_default_backend(NxCL.Backend, fn ->
          Nx.Defn.jit(&Nx.LinAlg.lu/1, compiler: Nx.Defn.Evaluator).(a)
        end)

      assert max_diff(ep, p) == 0.0
      assert max_diff(el, l) == 0.0
      assert max_diff(eu, u) == 0.0

      max_a = max(1.0, a |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())
      tol = 1.0e-5 * max_a
      ours = lu_errors(a, p, l, u)
      theirs = lu_errors(a, op, ol, ou)

      for {key, err} <- ours do
        assert err <= tol + Map.fetch!(theirs, key),
               "lu #{inspect(shape)}: #{key}: error #{err}, default #{Map.fetch!(theirs, key)}, tolerance #{tol}"
      end

      assert max_diff(p, op) == 0.0, "lu #{inspect(shape)}: P differs from the default's"

      # Division in the kernel is not correctly rounded, so the factors can differ from
      # the default's in the last bits. On the checked inputs the differences in `l` and
      # `u` are 0. `u` grows with the input, to about 120 at 257 x 257, so its bound
      # scales with its largest entry. `l` stays within 1, and its error grows with n.
      n = shape |> Tuple.to_list() |> List.last()
      max_u = max(1.0, ou |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())

      for {name, x, y, bound} <- [
            {"L", l, ol, 1.2e-5 * max(1.0, n / 128)},
            {"U", u, ou, 1.0e-5 * max_u}
          ] do
        assert max_diff(x, y) <= bound,
               "lu #{inspect(shape)}: #{name} differs from the default's by more than #{bound}"
      end

      native
    end

    test "at 64 x 64 satisfies the factor checks" do
      assert_factors(:lu, &Nx.LinAlg.lu/1, lu_input({64, 64}, 2364))
    end

    test "at 128 x 128 matches the default on the device" do
      assert_lu_matches_default({128, 128}, 23128)
    end

    # The group is 256 wide, so the loops over rows and columns take a second pass.
    test "at 257 x 257 matches the default on the device" do
      assert_lu_matches_default({257, 257}, 23257)
    end

    test "batched matches the default on the device" do
      assert_lu_matches_default({3, 70, 70}, 23370)
      assert_lu_matches_default({2, 2, 33, 33}, 23233)
    end

    test "of a zero matrix and a 1 x 1 matrix matches" do
      assert_same(&Nx.LinAlg.lu/1, [Nx.broadcast(Nx.tensor(0.0), {4, 4})])
      assert_same(&Nx.LinAlg.lu/1, [Nx.tensor([[0.0, 1.0], [0.0, 2.0]])])
      assert_same(&Nx.LinAlg.lu/1, [Nx.tensor([[5.0]])])
    end

    # Nx rejects a batch of size 0 (`{0, 4, 4}` fails shape validation at the tensor
    # itself), so there is no empty batch to test.

    test "of a 1 x 1 matrix keeps the value and gives p = 1" do
      for v <- [5.0, -3.5, 0.0] do
        a = Nx.tensor([[v]])
        {p, l, u} = Nx.Defn.jit(&Nx.LinAlg.lu/1, compiler: NxCL.Compiler).(a)

        assert {p.shape, l.shape, u.shape} == {{1, 1}, {1, 1}, {1, 1}}
        assert Nx.to_flat_list(p) == [1.0]
        assert Nx.to_flat_list(l) == [1.0]
        assert Nx.to_flat_list(u) == [v]
        assert_same(&Nx.LinAlg.lu/1, [a])
      end

      assert_same(&Nx.LinAlg.lu/1, [Nx.tensor([[[2.0]], [[-4.0]]])])
    end

    # Whole numbers in a batch: `p` takes the input type, `l` and `u` are `f32`, and
    # `P L U` rebuilds the input.
    for type <- [{:s, 32}, {:u, 8}] do
      test "of a batch of #{Nx.Type.to_string(type)} matrices keeps the type and rebuilds the input" do
        type = unquote(Macro.escape(type))

        a =
          Gen.random({2, 5, 5}, {:f, 32}, seed: NxCL.TestSupport.Compare.seed() + 47)
          |> Nx.multiply(9)
          |> Nx.round()
          |> Nx.abs()
          |> Nx.as_type(type)
          |> Nx.backend_copy(NxCL.Backend)

        {p, l, u} = Nx.Defn.jit(&Nx.LinAlg.lu/1, compiler: NxCL.Compiler).(a)

        assert {p.type, l.type, u.type} == {type, {:f, 32}, {:f, 32}}
        assert {p.shape, l.shape, u.shape} == {{2, 5, 5}, {2, 5, 5}, {2, 5, 5}}

        a32 = Nx.as_type(a, :f32)
        tol = 1.0e-5 * max(1.0, a32 |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())

        for {key, err} <- lu_errors(a32, Nx.as_type(p, :f32), l, u) do
          assert err <= tol, "#{key}: error #{err}, tolerance #{tol}"
        end

        # Small integers tie often, and division in the kernel is not correctly rounded,
        # so a near-tie can pick another row than the reference does. This check does not
        # depend on the pivot.
        assert_factors(:lu, &Nx.LinAlg.lu/1, a)
      end
    end

    # The default takes a NaN as the largest value (the last one wins), so the pivots
    # match. Division in the kernel is not correctly rounded, so the values can differ
    # in the last bits.
    test "with NaN and infinity matches the default" do
      nan = :nan
      inf = :infinity
      all_nan = Nx.broadcast(Nx.tensor(nan), {3, 3})
      all_inf = Nx.broadcast(Nx.tensor(inf), {3, 3})

      for a <- [
            Nx.tensor([[nan, 1.0, 2.0], [nan, 3.0, 4.0], [nan, 5.0, 7.0]]),
            Nx.tensor([[1.0, 1.0, 2.0], [nan, 3.0, 4.0], [4.0, 5.0, 7.0]]),
            Nx.tensor([[1.0, 2.0, 2.0], [3.0, nan, 4.0], [4.0, 5.0, 7.0]]),
            Nx.tensor([[1.0, 1.0, 2.0], [inf, 3.0, 4.0], [4.0, 5.0, 7.0]]),
            Nx.tensor([[nan]]),
            all_nan,
            all_inf
          ] do
        assert_same(&Nx.LinAlg.lu/1, [a])
      end
    end

    test "with a NaN in a batch matches" do
      x = lu_input({2, 40, 40}, 2340) |> Nx.put_slice([0, 3, 3], Nx.tensor([[[:nan]]]))
      assert_same(&Nx.LinAlg.lu/1, [x])
    end
  end

  # Largest differences between the kernel and the default over 50 seeds (6 at 128 and
  # above), over the shapes and modes below and a few more (3 x 3, 4 x 3, 3 x 5, 2 x 4 x 4):
  # Q differs by at most 8.9e-6 (2 x 2 x 6 x 4, complete), R by at most 5.7e-6 times its
  # largest entry (9.1e-5 of 16, at 33 x 70). The bounds are about three times those.
  @qr_q_bound 3.0e-5
  @qr_r_bound 2.0e-5

  # `qr` on `f32` and integers is one device kernel. Where the BinaryBackend is too slow,
  # or its rounding differs, the default expression (`Nx.LinAlg.QR.qr/2`, a loop of small
  # kernels), run on the device, is the oracle. Both run Householder reflections with the
  # same formulas, so Q and R agree to rounding. The kernel differs from the default in
  # four ways: it zeroes column i of R exactly when it reflects it (the default leaves
  # rounding residue), it never reflects the last column of a wide matrix (the default
  # builds a reflector there from rounding noise, which sometimes flips the sign of the
  # last row of R and column of Q), it keeps a NaN out of the zeroed entries, and it
  # skips a column whose sum of squares below the diagonal is under `eps`, summed
  # directly (the default takes |x|^2 - x_i^2, which rounds, so the two can disagree
  # for a column whose tail is within rounding of `eps`).
  describe "qr" do
    defp qr_input(shape, seed), do: Gen.random(shape, {:f, 32}, seed: seed)

    defp qr_native(mode), do: Nx.Defn.jit(&Nx.LinAlg.qr(&1, mode: mode), compiler: NxCL.Compiler)

    defp qr_default(mode, eps \\ 1.0e-10),
      do: Nx.Defn.jit(&Nx.LinAlg.QR.qr(&1, mode: mode, eps: eps), compiler: NxCL.Compiler)

    # The largest error of each identity of a factorization, computed on the device.
    defp qr_errors(a, q, r) do
      fun = fn a, q, r ->
        rank = Nx.rank(a)
        batch = Enum.to_list(0..(rank - 3)//1)
        mm = fn x, y -> Nx.dot(x, [rank - 1], batch, y, [rank - 2], batch) end
        qt = Nx.transpose(q, axes: batch ++ [rank - 1, rank - 2])

        below =
          Nx.greater(Nx.iota(Nx.shape(r), axis: rank - 2), Nx.iota(Nx.shape(r), axis: rank - 1))

        %{
          residual: Nx.subtract(mm.(q, r), a) |> Nx.abs() |> Nx.reduce_max(),
          orthogonal:
            Nx.subtract(mm.(qt, q), Nx.eye(Nx.axis_size(q, -1))) |> Nx.abs() |> Nx.reduce_max(),
          lower: Nx.multiply(r, below) |> Nx.abs() |> Nx.reduce_max()
        }
      end

      Nx.Defn.jit(fun, compiler: NxCL.Compiler).(a, q, r)
      |> Map.new(fn {key, t} -> {key, Nx.to_number(t)} end)
    end

    # The diagonal of `r` as a tensor of signs; 0 where the default's entry is under 1.0e-6.
    defp diag_signs(r, reference) do
      Nx.multiply(
        Nx.sign(Nx.take_diagonal(r)),
        Nx.greater(Nx.abs(Nx.take_diagonal(reference)), 1.0e-6)
      )
    end

    # Flips the last column of `q` and the last row of `r` where the signs of the last
    # diagonal entries of `r` differ from the default's. For a wide matrix the default
    # builds a reflector there from rounding noise (see above), so only the sign is free.
    defp align_last(q, r, reference_r) do
      m = Nx.axis_size(q, -2)
      last = fn t -> t |> Nx.take_diagonal() |> Nx.slice_along_axis(m - 1, 1, axis: -1) end
      product = Nx.multiply(Nx.sign(last.(r)), Nx.sign(last.(reference_r)))
      # A zero sign (an entry that is exactly 0) must not zero the row and column.
      flip = Nx.select(Nx.equal(product, 0), 1.0, product)
      f = Nx.select(Nx.equal(Nx.iota({m}), m - 1), flip, 1.0)
      {Nx.multiply(q, Nx.new_axis(f, -2)), Nx.multiply(r, Nx.new_axis(f, -1))}
    end

    defp assert_qr_result(a, opts, {q, r}, {dq, dr}) do
      shape = Nx.shape(a)
      mode = Keyword.get(opts, :mode, :reduced)
      label = "qr #{inspect(shape)} #{inspect(opts)}"
      assert {q.type, r.type} == {{:f, 32}, {:f, 32}}
      assert {q.shape, r.shape} == {dq.shape, dr.shape}
      assert {q.shape, r.shape} == Nx.Shape.qr(shape, mode: mode)

      # The backend path runs the same kernel.
      {eq, er} =
        Nx.with_default_backend(NxCL.Backend, fn ->
          Nx.Defn.jit(&Nx.LinAlg.qr(&1, opts), compiler: Nx.Defn.Evaluator).(a)
        end)

      assert max_diff(eq, q) == 0.0
      assert max_diff(er, r) == 0.0

      max_a = max(1.0, a |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())
      tol = 1.0e-5 * max_a
      ours = qr_errors(a, q, r)
      theirs = qr_errors(a, dq, dr)

      for {key, err} <- ours do
        assert err <= tol + Map.fetch!(theirs, key),
               "#{label}: #{key}: error #{err}, default #{Map.fetch!(theirs, key)}, tolerance #{tol}"
      end

      {q, r} =
        if elem(shape, tuple_size(shape) - 2) < elem(shape, tuple_size(shape) - 1),
          do: align_last(q, r, dr),
          else: {q, r}

      assert max_diff(diag_signs(r, dr), diag_signs(dr, dr)) == 0.0,
             "#{label}: the signs of diag(R) differ from the default's"

      # The two sides round differently, so the factors differ in the last bits. Q
      # has entries within 1. R grows with the input, so its bound scales with its
      # largest entry.
      max_r = max(1.0, dr |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())

      for {name, x, y, bound} <- [{"Q", q, dq, @qr_q_bound}, {"R", r, dr, @qr_r_bound * max_r}] do
        assert max_diff(x, y) <= bound,
               "#{label}: #{name} differs from the default's by #{max_diff(x, y)}, more than #{bound}"
      end

      {q, r}
    end

    for shape <- [{1, 1}, {1, 5}, {5, 1}, {70, 33}, {2, 2, 6, 4}],
        mode <- [:reduced, :complete] do
      test "of a #{inspect(shape)} matrix in #{mode} mode satisfies the factor checks" do
        shape = unquote(Macro.escape(shape))
        mode = unquote(mode)
        assert_factors(:qr, &Nx.LinAlg.qr(&1, mode: mode), qr_input(shape, 2317))
      end
    end

    # The group is 256 wide for the last three sizes, so the loops over rows and
    # columns take a second pass at 257.
    for {shape, seed} <- [
          {{1, 1}, 23001},
          {{1, 5}, 23002},
          {{5, 1}, 23003},
          {{70, 33}, 23004},
          {{33, 70}, 23005},
          {{2, 2, 6, 4}, 23006},
          {{3, 40, 40}, 23007},
          {{128, 128}, 23128},
          {{200, 64}, 23200},
          {{64, 200}, 23064},
          {{257, 257}, 23257}
        ],
        mode <- [:reduced, :complete] do
      test "of a #{inspect(shape)} matrix in #{mode} mode matches the default on the device" do
        shape = unquote(Macro.escape(shape))
        mode = unquote(mode)
        a = qr_input(shape, unquote(seed)) |> Nx.backend_copy(NxCL.Backend)
        {q, r} = qr_native(mode).(a)
        assert_qr_result(a, [mode: mode], {q, r}, qr_default(mode).(a))

        # Full-rank input reflects every column, and each reflection zeroes its column.
        assert qr_errors(a, q, r).lower == 0.0
      end
    end

    test "of a skipped column leaves the column as the default does" do
      a = qr_input({6, 6}, 23100) |> Nx.backend_copy(NxCL.Backend)
      zero_column = Nx.put_slice(a, [0, 2], Nx.broadcast(0.0, {6, 1}))
      duplicate = Nx.put_slice(a, [0, 3], Nx.slice(a, [0, 0], [6, 1]))
      b = qr_input({6, 3}, 23101)
      c = qr_input({3, 6}, 23102)
      rank_three = Nx.dot(b, c) |> Nx.backend_copy(NxCL.Backend)

      for x <- [zero_column, duplicate, rank_three] do
        assert_qr_result(x, [], qr_native(:reduced).(x), qr_default(:reduced).(x))
      end
    end

    test "of a zero matrix is the identity and zeros" do
      a = Nx.broadcast(0.0, {4, 4}) |> Nx.backend_copy(NxCL.Backend)

      for run <- [qr_native(:reduced), qr_default(:reduced)] do
        {q, r} = run.(a)
        assert Nx.to_flat_list(q) == Nx.to_flat_list(Nx.eye(4))
        assert Enum.all?(Nx.to_flat_list(r), &(&1 == 0.0))
      end
    end

    # No entry under the diagonal, so no column is reflected: Q is the identity and R is the input.
    test "of an upper triangular matrix is the identity and the input" do
      a = qr_input({5, 5}, 23103) |> Nx.add(Nx.multiply(5.0, Nx.eye(5))) |> Nx.triu()
      a = Nx.backend_copy(a, NxCL.Backend)

      for run <- [qr_native(:reduced), qr_default(:reduced)] do
        {q, r} = run.(a)
        assert Nx.to_flat_list(q) == Nx.to_flat_list(Nx.eye(5))
        assert Nx.to_flat_list(r) == Nx.to_flat_list(a)
      end
    end

    # The zero threshold comes from the block. The entries under the diagonal are about 0.2,
    # so a column has a squared tail of 0.05 to 0.3: a threshold of 0.1 skips the last
    # column or two, and a threshold of 0.9 skips all of them (and zeroes every entry of
    # R and Q that is at most 0.9, which leaves the 1s of Q).
    test "takes eps from the block" do
      upper = qr_input({6, 6}, 23104) |> Nx.add(Nx.multiply(5.0, Nx.eye(6))) |> Nx.triu()
      noise = qr_input({6, 6}, 23105) |> Nx.multiply(1.0e-1) |> Nx.tril(k: -1)
      a = Nx.add(upper, noise) |> Nx.backend_copy(NxCL.Backend)

      for eps <- [1.0e-10, 1.0e-1, 0.9] do
        native = Nx.Defn.jit(&Nx.LinAlg.qr(&1, eps: eps), compiler: NxCL.Compiler).(a)
        assert_qr_result(a, [eps: eps], native, qr_default(:reduced, eps).(a))
      end

      {q, _r} = Nx.Defn.jit(&Nx.LinAlg.qr(&1, eps: 0.9), compiler: NxCL.Compiler).(a)
      assert Nx.to_flat_list(q) == Nx.to_flat_list(Nx.eye(6))
      {q, _r} = Nx.Defn.jit(&Nx.LinAlg.qr(&1, eps: 1.0e-10), compiler: NxCL.Compiler).(a)
      refute Nx.to_flat_list(q) == Nx.to_flat_list(Nx.eye(6))
    end

    # Nx rejects a batch of size 0 and a matrix with a zero side at the tensor itself, so
    # there is no empty input to test.

    # A NaN or infinity in the first column reaches every reflection, so Q is all NaN
    # and R is NaN on and above the diagonal, as in the default. Below the diagonal the
    # kernel writes the zeros it writes for any reflected column, where the default has NaN.
    test "with NaN or infinity in the first column puts NaN where the default does" do
      nan = :nan
      inf = :infinity

      for a <- [
            Nx.tensor([[nan, 1.0, 2.0], [nan, 3.0, 4.0], [nan, 5.0, 7.0]]),
            Nx.tensor([[1.0, 1.0, 2.0], [nan, 3.0, 4.0], [4.0, 5.0, 7.0]]),
            Nx.tensor([[1.0, 1.0, 2.0], [inf, 3.0, 4.0], [4.0, 5.0, 7.0]]),
            Nx.broadcast(Nx.tensor(nan), {3, 3}),
            Nx.broadcast(Nx.tensor(inf), {3, 3})
          ] do
        a = Nx.backend_copy(a, NxCL.Backend)
        {q, r} = qr_native(:reduced).(a)
        {dq, dr} = qr_default(:reduced).(a)

        assert Nx.to_flat_list(Nx.is_nan(q)) == Nx.to_flat_list(Nx.is_nan(dq))
        on_or_above = Nx.less_equal(Nx.iota({3, 3}, axis: 0), Nx.iota({3, 3}, axis: 1))
        masked = fn t -> Nx.select(on_or_above, Nx.is_nan(t), 0) end
        assert Nx.to_flat_list(masked.(r)) == Nx.to_flat_list(masked.(dr))
        assert Nx.to_flat_list(Nx.select(on_or_above, 0.0, r)) == List.duplicate(0.0, 9)
      end
    end

    # A NaN in a later column reaches only the reflections from that column on, so the kernel
    # keeps NaN out of the columns before it. Every NaN of the kernel is a NaN of the default.
    test "with NaN or infinity in a later column puts no NaN where the default has none" do
      nan = :nan
      inf = :infinity

      for a <- [
            Nx.tensor([[1.0, 2.0, 2.0], [3.0, nan, 4.0], [4.0, 5.0, 7.0]]),
            Nx.tensor([[1.0, 2.0, 2.0], [3.0, 1.0, 4.0], [4.0, 5.0, nan]]),
            Nx.tensor([[1.0, 2.0, 2.0], [3.0, inf, 4.0], [4.0, 5.0, 7.0]]),
            Nx.tensor([[1.0, 2.0], [3.0, nan], [5.0, 6.0], [7.0, 8.0]]),
            Nx.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, nan, 8.0]]),
            Nx.tensor([[nan]])
          ] do
        a = Nx.backend_copy(a, NxCL.Backend)
        {q, r} = qr_native(:reduced).(a)
        {dq, dr} = qr_default(:reduced).(a)

        for {x, y} <- [{q, dq}, {r, dr}] do
          extra = Nx.logical_and(Nx.is_nan(x), Nx.logical_not(Nx.is_nan(y)))
          assert Nx.to_number(Nx.any(extra)) == 0
        end

        # The first column holds no NaN, so its reflection is finite.
        assert Nx.to_number(Nx.is_nan(r[0][0])) == 0 or Nx.axis_size(r, 0) == 1
      end
    end

    # Whole numbers in a batch: Q and R are `f32` whatever the input type, and Q R rebuilds the input.
    for type <- [{:s, 32}, {:u, 8}] do
      test "of a batch of #{Nx.Type.to_string(type)} matrices has f32 factors that rebuild the input" do
        type = unquote(Macro.escape(type))

        a =
          Gen.random({2, 5, 4}, {:f, 32}, seed: 23106)
          |> Nx.multiply(9)
          |> Nx.round()
          |> Nx.abs()
          |> Nx.as_type(type)
          |> Nx.backend_copy(NxCL.Backend)

        {q, r} = Nx.Defn.jit(&Nx.LinAlg.qr/1, compiler: NxCL.Compiler).(a)
        assert {q.type, r.type} == {{:f, 32}, {:f, 32}}
        assert {q.shape, r.shape} == {{2, 5, 4}, {2, 4, 4}}

        a32 = Nx.as_type(a, :f32)
        tol = 1.0e-5 * max(1.0, a32 |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())

        for {key, err} <- qr_errors(a32, q, r) do
          assert err <= tol, "#{key}: error #{err}, tolerance #{tol}"
        end

        assert_factors(:qr, &Nx.LinAlg.qr/1, a)
      end
    end
  end

  describe "all_close" do
    for type <- @types do
      # `all_close` of two integer tensors widens to `f64` before `abs`, so it needs `fp64`.
      @tag requires: if(elem(type, 0) in [:s, :u], do: :fp64, else: Map.get(@needs, type))
      test "on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))
        x = Gen.random({4, 5}, type, seed: NxCL.TestSupport.Compare.seed() + 50)
        near = Nx.add(x, Nx.tensor(0, type: type))
        assert_same(&Nx.all_close/2, [x, near])
        assert_same(&Nx.all_close(&1, &2, atol: 1.0e-3), [x, Nx.negate(x)])
      end
    end
  end

  describe "top_k and a user block" do
    for type <- @types do
      @tag requires: Map.get(@needs, type)
      test "on #{Nx.Type.to_string(type)}" do
        type = unquote(Macro.escape(type))
        x = Gen.random({4, 5}, type, seed: NxCL.TestSupport.Compare.seed() + 50)

        # Nx rejects `top_k` on complex input.
        unless complex?(type) do
          assert_same(&Nx.top_k(&1, k: 3), [x])
          assert_same(&Nx.top_k(&1, k: 1), [Gen.random({7}, type)])
        end

        # One exact operation: the half types round differently on the two sides.
        custom = fn x ->
          Nx.block(%NxCL.LinalgTest.Custom{}, [x], x, fn _struct, t -> Nx.add(t, t) end)
        end

        assert_same(custom, [x])
      end
    end
  end
end
