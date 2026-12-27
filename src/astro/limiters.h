#pragma once

//  Astro module: limiters
//      - caps speed and temperature of the gas near the centre

#include "astro/gas_of_cell.h"
#include "astro/parameters.h"

#include <cmath>

namespace astro {

    // stores limiters (code units)
    struct Limiters {
        double radius_squared          = 0.0;
        double speed_cap_squared       = 0.0;
        double largest_specific_energy = 0.0; // internal energy per mass of the temperature cap
    };

    // convert limiter parameters into code units
    inline Limiters limiters_of(const Parameters& parameters, const CodeUnits& units) {

        Limiters     limiters;
        const double radius              = from_kpc(parameters.limited_radius_in_kpc, units);
        const double speed_cap           = parameters.speed_cap_in_speed_of_light * units.speed_of_light;
        limiters.radius_squared          = radius * radius;
        limiters.speed_cap_squared       = speed_cap * speed_cap;
        limiters.largest_specific_energy = parameters.temperature_cap_in_k / units.kelvin_per_specific_energy;
        return limiters;
    }

    // cap speed, then temperature, of gas inside the radius
    HD inline void limit(const Limiters& l, const Vec& position, CellGas& gas) {

        // return if outside radius
        if (norm2(from_centre(position)) >= l.radius_squared) return;

        // cap speed
        double v2 = norm2(gas.velocity);
        if (v2 > l.speed_cap_squared) {
            gas.velocity = sqrt(l.speed_cap_squared / v2) * gas.velocity;
            v2           = l.speed_cap_squared;
        }

        // cap energy (kinetic + internal energy of temperature cap)
        const double largest = 0.5 * gas.density * v2 + gas.density * l.largest_specific_energy;
        if (gas.energy > largest) gas.energy = largest;
    }

} // namespace astro
