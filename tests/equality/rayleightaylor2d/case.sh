# 2D Rayleigh-Taylor in the static external field: the field's half kicks share the source clocks of the cells with
# individual timesteps, without ASTRO_PHYSICS. A jittered mesh, so that the cells take different steps. The default
# adiabatic index of the builds (a switch with "=" would end up in the build path).

CASE_DESC="2D Rayleigh-Taylor with static gravity"
CASE_DIM=2
CASE_N=32
CASE_TIME_END=2.0
CASE_IC="ics/create_rayleigh_taylor.py --modes 1 --core 0.3 --perturbation 0.05 --w0 0.01 --gamma 1.6666666666666667"
CASE_SWITCHES="GRAVITY_STATIC GRAVITY_STATIC_AXIS"
CASE_PARAMETERS="gravity_static_acceleration = 0 -0.05
gravity_static_core = 0.3"
