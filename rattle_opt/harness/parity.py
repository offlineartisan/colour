# SPDX-License-Identifier: BSD-3-Clause
import ctypes as ct
import itertools
from pathlib import Path

import numpy as np

from colour.algebra.interpolation import table_interpolation_tetrahedral

lib = ct.CDLL(str(Path(__file__).resolve().parents[1] / "bazel-bin/libcolour_rattle.so"))
rng = np.random.default_rng(353)
for dims in [(17, 17, 17), (1, 5, 12), (3, 2, 9)]:
    table = rng.random((*dims, 3))
    end = np.array(dims) - 1
    ties = np.array(list(itertools.product([0, 0.25, 0.5, 1], repeat=3)))
    for n in [0, 1, 2, 3, 4, 7, 8, 9, 65539]:
        points = np.vstack((ties, rng.random((n, 3))))[:n]
        expected = table_interpolation_tetrahedral(points, table)
        scaled = points * end
        low = scaled.astype(np.uintp)
        high = np.minimum(low + 1, end.astype(np.uintp))
        slices = [table]
        for array in [low, high, scaled - low]:
            slices.extend(row.copy() for row in array.T)
        for name in ["base", "opt"]:
            fn = getattr(lib, "colour_tetra_lut_batch_" + name)
            out = [np.full(n, np.nan) for _ in range(3)]
            args = [ct.c_size_t(d) for d in dims]
            for a in slices + out:
                args.extend([ct.c_void_p(a.ctypes.data), ct.c_size_t(a.size)])
            fn.restype = None
            fn(*args)
            np.testing.assert_array_equal(np.stack(out, axis=1).view("u8"), expected.view("u8"))
