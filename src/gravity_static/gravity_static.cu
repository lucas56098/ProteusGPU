//  Gravity static module: implementation of gravity_static.h

#include "gravity_static/gravity_static.h"

#include "device/device.h"
#include "logging/logging.h"

#include <cmath>

namespace gravity_static {

    /* ---- apply gravity ---- */

    // set field from parameters and log it
    void GravityStatic::set_up(const Parameters& parameters) {

        // nothing to do without GRAVITY_STATIC
        if constexpr (!config::gravity_static) return;

        // field along an axis (axis of the non-zero component)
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

        // radial fields
        of.halo_strength     = parameters.halo_strength;
        of.halo_scale_radius = parameters.halo_scale_radius;
        of.galaxy_gm         = parameters.galaxy_gm;
        of.galaxy_radius     = parameters.galaxy_radius;
        of.black_hole_gm     = parameters.black_hole_gm;
        of.softening_squared = parameters.softening_squared;

        // log radial fields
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

    // kick velocities of active cells for this half (only without ASTRO_PHYSICS, else astro does it)
    void GravityStatic::apply_half(const timesteps::SourceTimes& time,
                                   const mesh::CellList&         active,
                                   const Vec*                    position,
                                   const gas::PrimitivePointers& state) const {

        // nothing to do without GRAVITY_STATIC or with ASTRO_PHYSICS
        if constexpr (!config::gravity_static || config::astro_physics) return;

        // kick each active cell (pressure stays the same)
        const Field field = of;
        device::parallel_for(active.n, [=] HD(long i) {
            const int cell = active[(int)i];

            gas::Primitive w = gas::load(state, cell);
            kick(field, position[cell], time[cell], w.velocity);
            gas::store(state, cell, w);
        });
    }

} // namespace gravity_static
