#pragma once

//  Astro module: static potentials (fields are in gravity_static)
//      - converts parameters of NFW halo, Hernquist galaxy and black hole into code units
//      - kicks gas with the static gravity

#include "astro/gas_of_cell.h"
#include "astro/parameters.h"
#include "gravity_static/gravity_static.h"

#include <cmath>

namespace astro {

    // kick gas with static gravity over time (internal energy stays)
    HD inline void pull(const gravity_static::Field& field, const Vec& position, double time, CellGas& gas) {

        // kick velocity
        const double kinetic_before = 0.5 * gas.density * norm2(gas.velocity);
        gravity_static::kick(field, position, time, gas.velocity);

        // change total energy by change of kinetic energy
        gas.energy += 0.5 * gas.density * norm2(gas.velocity) - kinetic_before;
    }

    // convert parameters of the potentials turned on into code units
    inline void static_potentials_in_code_units(const Parameters&           parameters,
                                                const CodeUnits&            units,
                                                gravity_static::Parameters& gravity) { // out

        // NFW halo
        const double G = units.gravitational_constant;
        if constexpr (config::gravity_static_nfw) {
            const double M     = from_solar_masses(parameters.halo_mass_in_solar_masses, units);
            const double c     = parameters.halo_concentration;
            const double H0    = parameters.hubble_constant_in_km_per_s_mpc * KM_IN_CM / MPC_IN_CM * units.time_in_s;
            const double mc    = std::log(1.0 + c) - c / (1.0 + c);
            const double rho_s = 200.0 * c * c * c * H0 * H0 / (8.0 * M_PI * G * mc);
            gravity.halo_scale_radius = std::cbrt(M / (4.0 * M_PI * rho_s * mc));
            gravity.halo_strength     = G * M / mc;
        }

        // Hernquist galaxy
        if constexpr (config::gravity_static_hernquist) {
            gravity.galaxy_gm     = G * from_solar_masses(parameters.galaxy_mass_in_solar_masses, units);
            gravity.galaxy_radius = from_kpc(parameters.galaxy_radius_in_kpc, units);
        }

        // softened black hole
        if constexpr (config::gravity_static_smbh) {
            const double softening    = from_kpc(parameters.black_hole_softening_in_kpc, units);
            gravity.black_hole_gm     = G * from_solar_masses(parameters.black_hole_mass_in_solar_masses, units);
            gravity.softening_squared = softening * softening;
        }
    }

} // namespace astro
