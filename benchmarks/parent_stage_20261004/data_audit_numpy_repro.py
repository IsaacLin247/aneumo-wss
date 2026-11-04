"""Minimal observed mutation with local Python 3.14.7 / NumPy 2.2.6.

Large local arrays are unexpectedly inverted in place by unary ~ in this
environment; this is not observed under Python 3.11.13 / NumPy 1.24.4.
"""
import json
import platform
import numpy as np


def reproduce(size):
    array = np.ones(size, dtype=bool)
    before = int(array.sum())
    inverted_sum = int((~array).sum())
    after = int(array.sum())
    return {"size": size, "before": before, "inverted_sum": inverted_sum,
            "after": after, "input_changed": before != after}


if __name__ == "__main__":
    print(json.dumps({"python": platform.python_version(), "numpy": np.__version__,
                      "results": [reproduce(n) for n in (3, 296750, 300000)]}, indent=2))
