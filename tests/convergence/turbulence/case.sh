# Linear response to the turbulence driving: a uniform gas at rest, driven so weakly (Mach ~ 1e-7) that it stays
# linear, with both solenoidal and compressive modes.
#
# check.py integrates every mode exactly over the piecewise constant patterns: the part across k adds up, the part
# along k is a forced sound wave, which also gives the density. With 50 patterns by the end, this tests the kicks in
# time as well as the hydro response; a kick of the wrong pattern at a pattern change shows as first order.

CASE_DESC="linear response to the turbulence driving"
CASE_DIM=2
CASE_RESOLUTIONS="32 64 128"
CASE_TIME_END=1.0     # one turnover time T = 1 / (k_driv V), 50 patterns; c_s = 1, so one sound crossing
CASE_IC="ics/create_turbulence.py --dimension 2 --perturbation 0"
CASE_OPTIONS="turbulence"
CASE_PARAMETERS="[turbulence]
velocity = 0.5
alpha_corr = 1.0e-3
sol_weight = 0.5
random_seed = 42"
CASE_MIN_ORDER=1.8
