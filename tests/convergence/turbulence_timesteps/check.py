"""Linear response to the turbulence driving on a stretched mesh: the check of tests/convergence/turbulence.

The driving and the gas are those of that case, so its exact solution holds as it is; only the cells differ.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "turbulence"))
import check  # noqa: E402

if __name__ == "__main__":
    sys.exit(check.main())
