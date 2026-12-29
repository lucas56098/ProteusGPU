# Linear response to the turbulence driving of gas in uniform motion: as tests/convergence/turbulence, with the gas
# moving at u_0 = (0.3, 0.2) c_s through the field, which stays put in the box.
#
# The gas sees each mode at the frequency k . u_0, and the cells, which move with it, have to get the field where they
# are at each half of their steps: a kick at the wrong place or time shows as a lower order. The boost at the end of a
# top step keeps the bulk velocity of the start.

CASE_DESC="linear response to the turbulence driving, gas in uniform motion"
CASE_DIM=2
CASE_RESOLUTIONS="32 64 128"
CASE_TIME_END=1.0     # one turnover time T = 1 / (k_driv V), 50 patterns; the gas moves 0.36 of the box
CASE_IC="ics/create_turbulence.py --dimension 2 --perturbation 0 --bulk_velocity 0.3,0.2"
CASE_OPTIONS="turbulence"
CASE_PARAMETERS="[turbulence]
velocity = 0.5
alpha_corr = 1.0e-3
sol_weight = 0.5
random_seed = 42"
CASE_MIN_ORDER=1.8
