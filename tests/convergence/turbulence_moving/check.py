"""Linear response to the turbulence driving of gas in uniform motion: the check of tests/convergence/turbulence.

The driving and the gas are those of that case, with the uniform velocity BULK of case.sh; its exact solution holds
for gas in motion.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "turbulence"))
import check  # noqa: E402

BULK = (0.3, 0.2)  # must match --bulk_velocity in case.sh

if __name__ == "__main__":
    sys.exit(check.main(BULK))
