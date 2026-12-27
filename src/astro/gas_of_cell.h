#pragma once

//  Astro module: gas of a cell as the sources change it

#include "gas/gas.h"

namespace astro {

    // stores gas of a cell (total energy instead of pressure)
    struct CellGas {
        double density;
        Vec    velocity;
        double energy; // total energy per volume
    };

    // convert primvars into cell gas
    HD inline CellGas to_cell_gas(const gas::Primitive& w) {
        return CellGas{w.density, w.velocity, gas::energy_density(w)};
    }

    // convert cell gas into primvars
    HD inline gas::Primitive to_primitive(const CellGas& g) {
        return gas::Primitive{g.density, g.velocity, gas::pressure_of(g.density, g.velocity, g.energy)};
    }

    // calc internal energy per volume
    HD inline double internal_energy(const CellGas& g) {
        return g.energy - 0.5 * g.density * norm2(g.velocity);
    }

    // add mass dm moving with the cell (energies per mass stay)
    HD inline void add_mass_at_rest_with_the_cell(double dm, CellGas& g) {
        g.energy *= (1.0 + dm / g.density);
        g.density += dm;
    }

    // get offset from middle of the box (centre of all profiles)
    HD inline Vec from_centre(const Vec& position) {
        Vec offset = position;
        for (int d = 0; d < config::dim; d++)
            offset[d] -= 0.5;
        return offset;
    }

} // namespace astro
