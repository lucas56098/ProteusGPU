// implements the static external acceleration (gravity_static.h)

#include "gravity_static/gravity_static.h"

#include "device/device.h"
#include "logging/logging.h"

#include <cmath>

// GRAVITY_STATIC_AXIS: velocities get accel over the time of the half step; thermal energy stays constant.
//
// The field along an axis is uniform, g, within a core |h| < core around the middle of the box, where h is the
// coordinate along its axis from the centre. A uniform field has no hydrostatic equilibrium in a periodic box, so
// between the core and the periodic edge we reverse it, in a buffer. With s = (|h| - core) / w, w = 1/2 - core, the
// reversal takes the inner share P of the buffer, u = s / P < 1, and the outer part is a plateau at (1 + E) g:
//     a(h) = g (1 + E smooth(u) - T bump(u)),  u = min(s / P, 1),
//     smooth(u) = u^3 (10 - 15 u + 6 u^2),  bump(u) = 15 u^2 (1 - u)^2,  both integrating to 1/2 over u,
//     T = (2 / P) (P (1 + E/2) + (1 - P) (1 + E) + core / w),
// which is smooth and has no net accel over each half of the box.
// A core value of 1/2 has no buffer and the field is uniform everywhere.

namespace gravity_static {

    void GravityStatic::set_up(const Parameters& parameters) {
        if constexpr (!config::gravity_static) return;
        if constexpr (config::gravity_static_axis) {
            for (int d = 0; d < config::dim; d++) {
                if (parameters.acceleration[d] != 0.0) {
                    of.axis = d;
                    of.g    = parameters.acceleration[d];
                }
            }
            of.core = parameters.core;
            logging::print("GRAVITY_STATIC: g=%g along axis %d, uniform for |h|<%g around the centre%s",
                           of.g,
                           of.axis,
                           of.core,
                           of.core < 0.5 ? ", balancing buffer beyond" : "");
        }
        of.halo_strength     = parameters.halo_strength;
        of.halo_scale_radius = parameters.halo_scale_radius;
        of.galaxy_gm         = parameters.galaxy_gm;
        of.galaxy_radius     = parameters.galaxy_radius;
        of.black_hole_gm     = parameters.black_hole_gm;
        of.softening_squared = parameters.softening_squared;
        if constexpr (config::gravity_static_nfw) {
            logging::print(
                "GRAVITY_STATIC: NFW halo, r_s=%g code, GM/m(c)=%g code", of.halo_scale_radius, of.halo_strength);
        }
        if constexpr (config::gravity_static_hernquist) {
            logging::print("GRAVITY_STATIC: Hernquist galaxy, a=%g code, GM=%g code", of.galaxy_radius, of.galaxy_gm);
        }
        if constexpr (config::gravity_static_smbh) {
            logging::print("GRAVITY_STATIC: black hole, softening=%g code, GM=%g code",
                           sqrt(of.softening_squared),
                           of.black_hole_gm);
        }
    }

    void GravityStatic::apply_half(const timesteps::SourceTimes& time,
                                   const mesh::CellList&         active,
                                   const Vec*                    position,
                                   const gas::PrimitivePointers& state) const {
        if constexpr (!config::gravity_static || config::astro_physics) return;
        const Field field = of;
        device::parallel_for(active.n, [=] HD(long i) {
            const int      cell = active[(int)i];
            gas::Primitive w    = gas::load(state, cell);
            kick(field, position[cell], time[cell], w.velocity);
            gas::store(state, cell, w);
        });
    }

} // namespace gravity_static
