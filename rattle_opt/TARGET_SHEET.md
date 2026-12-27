# Target Sheet: `colour-science/colour` (`table_interpolation_tetrahedral`)

## 1. Repository & Upstream Policy

- **Upstream repository:** `https://github.com/colour-science/colour`
- **Fork repository:** `https://github.com/offlineartisan/colour`
- **Root license:** `BSD-3-Clause` (`LICENSE`, `pyproject.toml`: `license = { text = "BSD-3-Clause" }`, `CONTRIBUTING.rst`)
- **Per-file license headers (verified):**
  - `colour/algebra/interpolation/__init__.py`: `__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"`
  - `colour/algebra/tests/test_interpolation.py`: `__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"`
  - `colour/utilities/array.py`: `__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"`
- **Copyleft boundary:** Strictly permissive (`BSD-3-Clause`) across repository root and every target file. No GPL/LGPL/AGPL/MPL code or optional copyleft dependencies are touched. Publishing the separate `rattle-opt` branch on our fork is permitted.
- **PR base branch:** `develop` (git-flow branching model per `https://www.colour-science.org/contributing/` and open upstream PRs).
- **CLA / DCO:** None required.
- **AI policy:** None stated in `CONTRIBUTING.rst`, `CODE_OF_CONDUCT.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `README.rst`, or `https://www.colour-science.org/contributing/`. Standard AI disclosure will be included in the PR body.
- **Quality gates & formatters (`.pre-commit-config.yaml`, `pyproject.toml`, `.github/workflows/`):**
  - Python `>=3.13,<3.16`, NumPy `>=2.2,<3`
  - `pytest` (`uv run python -W ignore -m pytest --doctest-modules --ignore=colour/examples colour`)
  - `pyright --threads --skipunannotated`
  - `ruff` (`target-version = "py313"`, `line-length = 88`, `numpy` docstring convention) & `ruff-format`
  - `isort` (`line_length = 88`, `multi_line_output = 3`)
  - Optimised import check: `python -OO -c "import colour"`
  - Array API backend CI matrix: `numpy`, `jax`, `torch` (CPU, CUDA, MPS) + `float32` session zero-float64-intermediate tests (`float64_bindings`).
- **Coding conventions (from `colour/algebra/interpolation/__init__.py` & `colour/utilities/array.py`):**
  - `from __future__ import annotations`, NumPy-style docstrings, type annotations from `colour.hints`.
  - Array API backend rules (`colour/utilities/array.py`):
    - Use `array_namespace`, `xp_as_float_array`, `xp_as_int_array`, `xp_astype`, `xp_reshape`, `xp.take(..., axis=0)`, `xp.where`, `xp.logical_*`, `is_numpy_namespace`.
    - Keep scalar coefficients as Python `int`/`float` (never NumPy typed scalars) so `float32` sessions stay `float32`.
    - Never mutate JAX arrays in place; restrict in-place `np.multiply(..., out=...)` / `+=` strictly to `is_numpy_namespace(xp)` if used, or keep pure functional Array API ops.
- **Work in flight (checked via `gh pr list --repo colour-science/colour --state open`):**
  - #1440 (CMCCAT97), #1438 (Iridas Cube 1D LUT), #1437 (Hunter Lab), #1436 (PyTorch CUDA Graph capture — touches `colour/algebra/interpolation/backends/torch.py`, NOT `colour/algebra/interpolation/__init__.py`), #1435 (CIE94/CIEDE2000/CMC), #1434, #1433, #1401, #1322, #1321, #1320, #1274, #1219, #1080, #793, #768, #625.
  - **Overlap:** None touch `table_interpolation_tetrahedral` or `colour/algebra/interpolation/__init__.py`. Avoiding data-dependent boolean indexing also keeps `table_interpolation_tetrahedral` fully compatible with PR #1436's PyTorch CUDA Graph capture / `torch.compile` and JAX `jit`.

## 2. Intended Execution Environments & Build Matrix

| Target / Backend | Hot-Path Execution | Runtime / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Default NumPy (`numpy >= 2.2`) | Pure Python + NumPy C ufuncs & `np.take` | Python 3.13/3.14, x86-64 Linux (AMD Ryzen 9 7900X3D) | IEEE-754 unfused mul/add in NumPy ufuncs | Heap-allocated NumPy arrays | Native `pytest` + pinned CPU-0 interleaved benchmark + Rattle `ctypes` FFI |
| Array API: JAX (`jax.numpy`) | Pure Array API (`xp.where`, `xp.take`) | CPU / GPU (x64 & float32 sessions) | XLA fusion when JIT-compiled | Immutable arrays | Native `pytest` (if JAX installed) / Array API compliance audit |
| Array API: PyTorch (`torch`) | Pure Array API (`array_api_compat.torch.take` -> `torch.index_select`) | CPU / CUDA / MPS | Backend-dependent | Autograd & CUDA Graph safe (no data-dependent shapes) | Native `pytest` (if PyTorch installed) / Array API compliance audit |
| Rattle proof & FFI ceiling (`rattle_opt/`) | Proved x86-64 Linux scalar `base` & AVX2 `f64x4` `opt` (`libcolour_rattle.so`) | x86-64 Linux (AVX2) | Unfused IEEE-754 binary64 (`mul64`/`add64`/`sub64`) | Audited via `objdump -d` (`0` `ud2`) | Native Bazel proof + `ctypes` FFI parity & benchmark |

## 3. Configuration Options

| Option | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests |
|---|---|---|---|---|
| `DTYPE_FLOAT_DEFAULT` (`set_default_float_dtype`) | `np.float64` | Selects `float64` vs `float32` precision | 2× lower memory traffic in `float32` | `float32` / `float64_bindings` fixtures |
| `DTYPE_INT_DEFAULT` (`set_default_int_dtype`) | `np.int64` | Index array integer width | Minimal | Default test suite |
| `array_api_enable` | `False` (`np` fast path) | Enables `array_api_compat` dispatch | Dispatches to `xp` backend | `xp` fixture in `colour/conftest.py` |
| LUT shape `(N0, N1, N2, 3)` | Cubic `(N, N, N, 3)` or non-cubic `(10, 15, 20, 3)` | Table resolution per axis | `17^3`, `33^3`, `65^3` fit in L2/L3 cache | `TestTableInterpolationTetrahedral`, `TestLUT3D` |

## 4. Shipped-Build Impact Truth Table

| Function / Caller | Reaches `table_interpolation_tetrahedral`? | Notes |
|---|---|---|
| `colour.algebra.table_interpolation_tetrahedral` | **Yes (direct)** | Public API |
| `colour.table_interpolation(..., method="Tetrahedral")` | **Yes (direct)** | Dispatches via `TABLE_INTERPOLATION_METHODS["Tetrahedral"]` |
| `colour.LUT3D.apply(..., interpolator=table_interpolation_tetrahedral)` | **Yes (direct)** | Standard 3D LUT application with tetrahedral interpolation |
| `colour.LUT3D.invert(..., interpolator=table_interpolation_tetrahedral)` | **Yes (direct)** | Calls `LUT.apply(..., interpolator=interpolator)` |
| `colour.algebra.table_interpolation_trilinear` | No | Separate function (unchanged) |

## 5. Numerical & Cross-Backend API Contract

- **Regime B (Bit-exact IEEE-754 binary64 / binary32 on all finite inputs):**
  - Upstream evaluates the 6-branch partition of the unit cube:
    - `c0`: `x > y > z` -> `(1 - x) V000 + (x - y) V100 + (y - z) V110 + z V111`
    - `c1`: `x > z >= y` -> `(1 - x) V000 + (x - z) V100 + (z - y) V101 + y V111`
    - `c2`: `z >= x > y` -> `(1 - z) V000 + (z - x) V001 + (x - y) V101 + y V111`
    - `c3`: `y >= x > z` -> `(1 - y) V000 + (y - x) V010 + (x - z) V110 + z V111`
    - `c4`: `y >= z >= x` -> `(1 - y) V000 + (y - z) V010 + (z - x) V011 + x V111`
    - `c5`: `z > y >= x` -> `(1 - z) V000 + (z - y) V001 + (y - x) V011 + x V111`
  - All 6 regions have the identical IEEE-754 left-to-right summation tree:
    `(((1 - t_max) * V000 + (t_max - t_mid) * Va) + (t_mid - t_min) * Vb) + t_min * V111`.
  - For every finite coordinate triple `(x, y, z)` (including all 7 equality tie planes `x=y=z`, `x=y>z`, `x=y<z`, `x>y=z`, `x<y=z`, `x=z>y`, `x=z<y`, negative zero `-0.0`, and out-of-range inputs clipped to `[0, 1]` including `±inf`), the branchless 4-corner flat-offset selector selects the exact same `(t_max, t_mid, t_min)` and exact same corner indices `(Va, Vb)` as upstream, yielding **0 ULP** (bit-for-bit identical) outputs on x86-64 Linux NumPy.
  - **NaN input note:** When `V_xyz` contains `NaN`, upstream's `xp_select(..., default=0)` produces `0.0` (because all 6 boolean conditions are `False`), whereas the unified barycentric formula propagates `NaN` (matching `table_interpolation_trilinear` and IEEE-754 semantics). Document explicitly and test both finite parity and `NaN` behavior!
- **Two references:**
  1. **Previous implementation (frozen oracle):** unmodified upstream `table_interpolation_tetrahedral` on `upstream/develop` (`fd4f08c`).
  2. **Independent reference (exact rational arithmetic):** Python `fractions.Fraction` exact tetrahedral barycentric evaluation on rational grid inputs (verifies partition of unity, constant reproduction, and linear identity reproduction to exact 0 error).

## 6. Stack Frame Budget

- Python native backport: pure Python/NumPy array operations (no C stack frames added).
- Rattle x86-64 `.so` (`rattle_opt/`): scalar and `f64x4` streaming loops with fixed register/stack footprint (`< 512 B` frame, verified via `objdump -d`, `0` `ud2` traps).

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle_opt/`):** Formally proved (`#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, 0 axioms, 0 `unsafe`) scalar 8-corner 6-branch `base` kernel and 4-corner flat-offset + AVX2 `f64x4` `opt` kernel, proving:
  1. 3D-to-1D row-major LUT index bounds and incremental flat-offset identities for arbitrary `(n0, n1, n2)` (reusing `@rattle_dsp_proofs//dsp_core` `GridIndex::idx2d_lt`).
  2. Exact 0-ULP IEEE-754 binary64 equivalence between the 6-branch 8-corner selector and the 4-corner branchless selector on all finite `(x, y, z)` triples (including all 7 equality tie cases).
  3. Exact 0-ULP IEEE-754 binary64 equivalence between the AVX2 `f64x4` batch kernel and the scalar `base` specification (reusing `dsp_core::SimdLanes64`, `dsp_core::Canon`, `dsp_core::{load_f64x4, store_f64x4}`).
  4. Exact rational (`ℚ`) partition of unity and constant/affine reproduction.
- **Upstream Python/Array-API backport:** Pure Python using `xp` Array API primitives with zero Rattle dependencies. Rattle proofs cover the separate x86-64 Linux kernels in `rattle_opt/` only, not the Python patch.
