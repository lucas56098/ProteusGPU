# 2D Rayleigh-Taylor in the static external field: the field's half kicks share the source clocks of the cells with
# individual timesteps, without astro_physics. A jittered mesh, so that the cells take different steps: the two fluids
# sit in two timestep bins. A large perturbation (--w0 0.2) mixes them early, so that cells move between timebins, 
# with ~140 steps to t = 0.5.

CASE_DESC="2D Rayleigh-Taylor with static gravity"
CASE_DIM=2
CASE_N=32
CASE_TIME_END=0.5
CASE_IC="ics/create_rayleigh_taylor.py --modes 1 --core 0.3 --perturbation 0.05 --w0 0.2 --gamma 1.6666666666666667"
CASE_OPTIONS="gravity_static gravity_static_axis"
CASE_PARAMETERS="[gravity_static]
acceleration = [0, -0.05]
core = 0.3"
