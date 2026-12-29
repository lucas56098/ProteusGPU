# 2D driven turbulence of gas in uniform motion, with the band spectrum, past the start of the auto amplitude and with
# the thermal balance. T = 1 and the patterns start every T / 50 = 0.02, so the snapshot halfway, at t = 1.255, the one
# the restarts go on from, lies within a pattern, and the restarts have to go on with its amplitude, its mean and the
# bulk velocity of the start.

CASE_DESC="2D driven turbulence, band spectrum, gas in motion"
CASE_DIM=2
CASE_N=32
CASE_TIME_END=2.51
CASE_IC="ics/create_turbulence.py --dimension 2 --bulk_velocity 0.2,-0.1"
CASE_OPTIONS="turbulence turbulence_spectrum_band turbulence_thermal_balance turbulence_auto_amplitude"
CASE_PARAMETERS="[turbulence]
velocity = 0.5
alpha_corr = 4.0
sol_weight = 0.3
random_seed = 3"
