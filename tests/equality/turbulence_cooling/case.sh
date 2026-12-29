# 3D driven turbulence with radiative cooling and the thermal balance: the cooling box of Biba & Nelson (2026) at 16^3
# (1 kpc, 10^5.5 K, Mach 0.5, Schure et al. 2009 cooling down to 10^4 K), to 2.6 turnover times, past the forming of
# cold gas. T = 0.011423 and the patterns start every T / 50, so the snapshot halfway, at t = 0.015, the one the restarts
# go on from, lies within a pattern: the restarts have to go on with the rate of the other sources, the difference left
# and the thermal energy at the start of the top step that the thermal balance kept.

CASE_DESC="3D driven turbulence with cooling and the thermal balance"
CASE_DIM=3
CASE_N=16
CASE_TIME_END=0.03
CASE_IC="ics/create_turbulence.py --dimension 3 --units astro --density 1.8e4 --temperature 3.16e5"
CASE_OPTIONS="astro_physics cooling turbulence turbulence_thermal_balance"
CASE_PARAMETERS="[turbulence]
velocity = 43.77
alpha_corr = 3.2
sol_weight = 0.324
random_seed = 42

[astro]
UnitLength_in_cm = 3.0856775810e+21
UnitMass_in_g = 1.989e+33
UnitVelocity_in_cm_per_s = 1.0e+05
cooling_table = \"$ROOT/data/cooling_schure09.txt\"
T_floor = 1.0e4"
