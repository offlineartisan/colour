# Tetrahedral LUT interpolation

Base fd4f08c8e08baed1349a73abf05ec7eac24debd4 on develop. BSD-3-Clause throughout the target. No AI restriction or mandatory issue found in the linked contribution guide, template, or repository. No current overlapping PR found. The template requests unit tests, Pyright and hooks. See TARGET_SHEET.md for the configuration matrix.

On x86-64 Linux, the base, optimized and dsp_core tests passed with --nocache_test_results. The bridge and shared image built. A mutation from v0 to v1 in the first vector product failed the lane theorem, and restoring v0 passed. No shared declarations duplicated. The two ud2 instructions are in _overflow and _panic. The proof covers source kernels and finite fractions, excluding Python, backend dispatch, coordinate conversion and specialized code generation.

From rattle_opt, supply the overrides documented in MODULE.bazel and run
```
bazel test --jobs=2 --nocache_test_results //base:colour_base_test //opt:colour_opt_test @rattle_dsp_proofs//dsp_core:dsp_core_test
bazel build --jobs=2 //:colour_bridge //:libcolour_rattle.so
PYTHONPATH=.. python3 harness/parity.py
```
Both FFI variants matched the original function on all sampled RGB outputs, including ties and vector tails. The native NumPy 2.5.5 prototype matched shipped output bits across 3 shapes, random samples and boundary inputs. Maximum absolute discrepancy from independent long-double interpolation was 1.111e-16. Replacing the second selected corner with the first failed parity. Ryzen 9 7900X3D CPU 0, 20 interleaved thread-time medians after four warmups on 17-cube float64 RGB, shipped vs prototype in ns: 1 query 73202 / 44934, 1024 queries 539645.5 / 260963.5, 65536 queries 37688556 / 18771148.5.
