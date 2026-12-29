# Ballistic response to strong turbulence driving: cold gas (c_s = 0.003, Mach ~ 70 by the end) at rest, driven so hard
# that it moves by a few per cent of the box, compressing it by up to 1.5, in 1.5 driven patterns of T / 5 (the first,
# from the OU process at zero, has no field).
#
# Without pressure every element of the gas follows x'' = a(x, t) - <a>, the field where it is less its mass-weighted
# mean. check.py integrates these paths exactly, finds the one through each cell, and compares the velocity and the
# density (rho_0 over the Jacobian of the map). The steps are set by the forcing (CFL_frac sqrt(r / |a|)) early on and
# by the CFL condition later, so the time integration of a field that changes along the path is tested as much as the
# space. check.py holds the velocity at order 1.4 and the density at order 0.6, where they are (see there).

CASE_DESC="ballistic response to strong turbulence driving"
CASE_DIM=2
CASE_RESOLUTIONS="32 64 128"
CASE_TIME_END=0.25    # 2.5 patterns of T / 5 = 0.1
CASE_IC="ics/create_turbulence.py --dimension 2 --perturbation 0 --sound_speed 0.003"
CASE_OPTIONS="turbulence"
CASE_PARAMETERS="[turbulence]
velocity = 1.0
alpha_corr = 2.0
sol_weight = 0.5
random_seed = 42
steps_per_turnover = 5"
CASE_MIN_ORDER=0.6   # the lower of the two of check.py, for the log
