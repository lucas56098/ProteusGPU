#pragma once

// Static external gravity, with the master switch GRAVITY_STATIC.
// At compile time, any of following fields can be switched on, and they are additive:
// 
//   GRAVITY_STATIC_AXIS       a field along one axis of the box (implemented below), needs no ASTRO_PHYSICS

//   GRAVITY_STATIC_NFW        an NFW halo,            M_NFW, c_NFW, H0          (needs ASTRO_PHYSICS)
//   GRAVITY_STATIC_HERNQUIST  a Hernquist galaxy,     M_BCG, R_BCG              (needs ASTRO_PHYSICS)
//   GRAVITY_STATIC_SMBH       a softened black hole,  M_BH, smbh_softening      (needs ASTRO_PHYSICS)

#include "gas/gas.h"
#include "timesteps/timesteps.h"

namespace gravity_static {

    // the constants of the fields switched on, in code units
    struct Parameters {
        Vec    acceleration{}; // gravity_static_acceleration: one component other than zero
        double core = 0.5; // gravity_static_core: half width of the uniform part, in (0, 1/2]

        double halo_strength     = 0.0; // G M / (ln(1 + c) - c / (1 + c))
        double halo_scale_radius = 1.0;
        double galaxy_gm         = 0.0;
        double galaxy_radius     = 0.0;
        double black_hole_gm     = 0.0;
        double softening_squared = 1.0;
    };

    // the field as kernels read it
    struct Field {
        int    axis = 0;
        double g    = 0.0; // the component along the axis, with its sign
        double core = 0.5;

        double halo_strength     = 0.0;
        double halo_scale_radius = 1.0;
        double galaxy_gm         = 0.0;
        double galaxy_radius     = 0.0;
        double black_hole_gm     = 0.0;
        double softening_squared = 1.0;
    };

    // how much stronger the field is at the periodic edge than in the core: E above
    constexpr double EXTRA_PULL_AT_THE_EDGE = 1.0;
    // the share of the buffer, next to the core, in which the field turns: P above
    constexpr double SHARE_OF_THE_TURN = 0.5;

    // acceleration along the axis at h, the coordinate along it from the middle of the box, in [-1/2, 1/2)
    HD inline double acceleration_along_axis(const Field& field, double h) {
        const double distance = fabs(h);
        if (distance < field.core || field.core >= 0.5) return field.g;
        constexpr double E     = EXTRA_PULL_AT_THE_EDGE;
        constexpr double P     = SHARE_OF_THE_TURN;
        const double     width = 0.5 - field.core;
        const double     s     = (distance - field.core) / width;
        if (s >= P) return field.g * (1.0 + E);
        const double u      = s / P;
        const double smooth = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
        const double bump   = 15.0 * u * u * (1.0 - u) * (1.0 - u);
        const double turn   = (2.0 / P) * (P * (1.0 + 0.5 * E) + (1.0 - P) * (1.0 + E) + field.core / width);
        return field.g * (1.0 + E * smooth - turn * bump);
    }

    // pull towards the middle of the box at distance r from it, of the radial fields switched on
    HD inline double radial_pull(const Field& field, double r) {
        double g = 0.0;
        if constexpr (config::gravity_static_nfw) {
            const double x = r / field.halo_scale_radius;
            g += field.halo_strength / (r * r) * (natural_log(1.0 + x) - x / (1.0 + x));
        }
        if constexpr (config::gravity_static_hernquist) {
            const double rr = r + field.galaxy_radius;
            g += field.galaxy_gm / (rr * rr);
        }
        if constexpr (config::gravity_static_smbh) {
            const double s = r * r + field.softening_squared;
            g += field.black_hole_gm * r / (s * sqrt(s));
        }
        return g;
    }

    // the velocity at a position in the box gets the acceleration of every field switched on over the time; no radial
    // pull right at the centre. The radial part in the same operations as astro's former pull, so that its results
    // stay the same bit for bit
    HD inline void kick(const Field& field, const Vec& position, double time, Vec& velocity) {
        if constexpr (config::gravity_static_axis)
            velocity[field.axis] += acceleration_along_axis(field, position[field.axis] - 0.5) * time;
        if constexpr (config::gravity_static_radial) {
            Vec to_centre = position;
            for (int d = 0; d < config::dim; d++)
                to_centre[d] -= 0.5;
            to_centre      = -1.0 * to_centre;
            const double r = sqrt(norm2(to_centre));
            if (r < 1e-9) return;
            velocity += (radial_pull(field, r) / r * time) * to_centre;
        }
    }

    class GravityStatic {
      public:
        // the field from the parameters; logs it
        void set_up(const Parameters& parameters);

        // without ASTRO_PHYSICS: the velocities of the active cells get the acceleration over their time of this half;
        // the thermal energy stays, so the pressure does too. With ASTRO_PHYSICS, astro applies the field in its own
        // kernels instead, the first half before its other sources and the second half after them
        void apply_half(const timesteps::SourceTimes& time,
                        const mesh::CellList&         active,
                        const Vec*                    position,
                        const gas::PrimitivePointers& state) const;

        Field field() const { return of; }

      private:
        Field of;
    };

} // namespace gravity_static
