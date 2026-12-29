# 3D driven turbulence at Mach 1, past the start of the auto amplitude, with the thermal balance. T = 0.5 and the
# patterns start every T / 50 = 0.01, so the snapshot halfway, at t = 0.75, the one the restarts go on from, lies at
# the start of a pattern after the auto amplitude began.

CASE_DESC="3D driven turbulence"
CASE_DIM=3
CASE_N=16
CASE_TIME_END=1.5
CASE_IC="ics/create_turbulence.py --dimension 3"
CASE_OPTIONS="turbulence turbulence_thermal_balance turbulence_auto_amplitude"
CASE_PARAMETERS="[turbulence]
velocity = 1.0
alpha_corr = 2.5
sol_weight = 0.5
random_seed = 42"
