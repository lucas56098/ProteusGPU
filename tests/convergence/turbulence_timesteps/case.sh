# Linear response to the turbulence driving on a mesh whose cells range four times in width, so that they take
# individual timesteps on different levels: as tests/convergence/turbulence, the same driving and exact solution, on
# a cartesian grid stretched along each axis (ics/common.py, mesh_mode stretched).
#
# A cell gets the field over the source time of each half of its own steps, and every step of a cell lies in one
# pattern: a kick of the wrong length or of the wrong pattern on one level shows as a lower order.

CASE_DESC="linear response to the turbulence driving, individual timesteps on a stretched mesh"
CASE_DIM=2
CASE_RESOLUTIONS="32 64 128"
CASE_TIME_END=1.0     # one turnover time T = 1 / (k_driv V), 50 patterns; c_s = 1, so one sound crossing
CASE_IC="ics/create_turbulence.py --dimension 2 --mesh_mode stretched --perturbation 0.6"
CASE_OPTIONS="turbulence"
CASE_PARAMETERS="[turbulence]
velocity = 0.5
alpha_corr = 1.0e-3
sol_weight = 0.5
random_seed = 42"
CASE_MIN_ORDER=1.8
