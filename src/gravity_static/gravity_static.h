#pragma once

//  Gravity static module:
//      - static external gravity (switch GRAVITY_STATIC, all fields switched on add up)
//      - GRAVITY_STATIC_AXIS: field along one axis (uniform core, turned in a buffer so a periodic box can balance)
//      - GRAVITY_STATIC_NFW: NFW halo (M_NFW, c_NFW, H0; needs ASTRO_PHYSICS)
//      - GRAVITY_STATIC_HERNQUIST: Hernquist galaxy (M_BCG, R_BCG; needs ASTRO_PHYSICS)
//      - GRAVITY_STATIC_SMBH: softened black hole (M_BH, smbh_softening; needs ASTRO_PHYSICS)

#include "gas/gas.h"
#include "timesteps/timesteps.h"

namespace gravity_static {

    constexpr double EXTRA_PULL_AT_THE_EDGE = 1.0;   // field at the box edge is (1 + this) * g
    constexpr double SHARE_OF_THE_TURN      = 0.5;   // part of the buffer (next to the core) where the field turns

    /* ---- parameters and field ---- */

    // stores parameters of the fields (code units)
    struct Parameters {

        // field along an axis
        Vec    acceleration{}; // one component non-zero
        double core = 0.5;     // half width of the uniform core, in (0, 1/2]

        // radial fields
        double halo_strength     = 0.0; // G M / (ln(1 + c) - c / (1 + c))
        double halo_scale_radius = 1.0;
        double galaxy_gm         = 0.0;
        double galaxy_radius     = 0.0;
        double black_hole_gm     = 0.0;
        double softening_squared = 1.0;
    };

    // stores the field (for GPU kernels)
    struct Field {

        // field along an axis
        int    axis = 0;
        double g    = 0.0; // acceleration along the axis (with sign)
        double core = 0.5;

        // radial fields
        double halo_strength     = 0.0;
        double halo_scale_radius = 1.0;
        double galaxy_gm         = 0.0;
        double galaxy_radius     = 0.0;
        double black_hole_gm     = 0.0;
        double softening_squared = 1.0;
    };

    /* ---- field strength ---- */

    // calc acceleration along the axis at h (distance from middle of the box along the axis, in [-1/2, 1/2))
    HD inline double acceleration_along_axis(const Field& field, double h) {

        // core: uniform field (also everywhere if there is no buffer)
        const double distance = fabs(h);
        if (distance < field.core || field.core >= 0.5) return field.g;

        // position in the buffer (s = 0 at the core, 1 at the box edge)
        constexpr double E     = EXTRA_PULL_AT_THE_EDGE;
        constexpr double P     = SHARE_OF_THE_TURN;
        const double     width = 0.5 - field.core;
        const double     s     = (distance - field.core) / width;

        // outer buffer: plateau at (1 + E) g
        if (s >= P) return field.g * (1.0 + E);

        // inner buffer: field turns (smooth step up minus a bump, so no net acceleration over each half of the box)
        const double u      = s / P;
        const double smooth = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
        const double bump   = 15.0 * u * u * (1.0 - u) * (1.0 - u);
        const double turn   = (2.0 / P) * (P * (1.0 + 0.5 * E) + (1.0 - P) * (1.0 + E) + field.core / width);
        return field.g * (1.0 + E * smooth - turn * bump);
    }

    // calc pull towards the middle of the box at distance r (sum of all radial fields)
    HD inline double radial_pull(const Field& field, double r) {

        double g = 0.0;

        // NFW halo
        if constexpr (config::gravity_static_nfw) {
            const double x = r / field.halo_scale_radius;
            g += field.halo_strength / (r * r) * (natural_log(1.0 + x) - x / (1.0 + x));
        }

        // Hernquist galaxy
        if constexpr (config::gravity_static_hernquist) {
            const double rr = r + field.galaxy_radius;
            g += field.galaxy_gm / (rr * rr);
        }

        // softened black hole
        if constexpr (config::gravity_static_smbh) {
            const double s = r * r + field.softening_squared;
            g += field.black_hole_gm * r / (s * sqrt(s));
        }

        return g;
    }

    // add acceleration of all fields over time to velocity
    HD inline void kick(const Field& field, const Vec& position, double time, Vec& velocity) {

        // field along an axis
        if constexpr (config::gravity_static_axis)
            velocity[field.axis] += acceleration_along_axis(field, position[field.axis] - 0.5) * time;

        // radial fields (order of operations kept for bitwise equal results)
        if constexpr (config::gravity_static_radial) {
            Vec to_centre = position;
            for (int d = 0; d < config::dim; d++)
                to_centre[d] -= 0.5;
            to_centre      = -1.0 * to_centre;
            const double r = sqrt(norm2(to_centre));
            if (r < 1e-9) return; // no pull right at the centre
            velocity += (radial_pull(field, r) / r * time) * to_centre;
        }
    }

    /* ---- apply gravity ---- */

    // stores the field and applies it
    class GravityStatic {
      public:
        // set field from parameters and log it
        void set_up(const Parameters& parameters);

        // kick velocities of active cells for this half (only without ASTRO_PHYSICS, else astro does it)
        void apply_half(const timesteps::SourceTimes& time,
                        const mesh::CellList&         active,
                        const Vec*                    position,
                        const gas::PrimitivePointers& state) const;

        // get field
        Field field() const { return of; }

      private:
        Field of;
    };

} // namespace gravity_static
