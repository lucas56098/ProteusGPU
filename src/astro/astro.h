#pragma once

//  Astro module:
//      - applies sources in two halves around the hydro: static gravity, cooling, stars, AGN, limiters
//      - fires the AGN when there is cold gas near the centre
//      - shortens CFL steps near the AGN
//      - converts the parameters of the [astro] section into code units

#include "astro/agn.h"
#include "astro/cooling.h"
#include "astro/limiters.h"
#include "astro/parameters.h"
#include "astro/potential.h"
#include "astro/stars.h"
#include "gas/gas.h"
#include "hydro/hydro.h"
#include "timesteps/timesteps.h"

namespace astro {

    /* ---- sources ---- */

    // stores sources in code units (for kernels)
    struct SourcePointers {
        gravity_static::Field gravity;
        Cooling               cooling;
        Stars                 stars;
        Agn                   agn;
        Limiters              limiters;
        double                accretion_rate; // of the black hole, while it fires
        double                power;          // of the AGN
    };

    // stores sources and state of the AGN
    class Sources {
      public:
        /* ---- set up ---- */

        // set static gravity (applied with the other sources)
        void set_gravity(const gravity_static::Field& field) { gravity = field; }

        // convert sources of the switches turned on into code units
        void set_up(const Parameters& parameters);

        /* ---- AGN ---- */

        // find cold gas near the centre, check if AGN fires or switched on (at START, before CFL steps)
        void prepare(const timesteps::Sync&        sync,
                     const Vec*                    position,
                     const gas::PrimitivePointers& state,
                     const mesh::MeshPointers&     mesh);

        // shorten CFL steps of the cells in heated sphere and jets (while AGN fires)
        void shorten_cfl_steps_near_the_agn(const mesh::CellList&         cells,
                                            const Vec*                    position,
                                            const gas::PrimitivePointers& state,
                                            const Vec*                    mesh_velocity,
                                            const mesh::MeshPointers&     mesh,
                                            double                        cfl_fraction,
                                            double*                       cfl_step) const; // in and out

        // check if AGN switched on at last START (inside a top step)
        bool agn_switched_on() const;

        /* ---- apply sources ---- */

        // apply 1st half before the hydro: static gravity, cooling, stars, AGN
        void apply_first_half(const timesteps::SourceTimes& time,
                              const mesh::CellList&         active,
                              const Vec*                    position,
                              const gas::PrimitivePointers& state) const;

        // apply 2nd half after the hydro: same in reverse order, then limiters
        void apply_second_half(const timesteps::SourceTimes& time,
                               const mesh::CellList&         active,
                               const Vec*                    position,
                               const gas::PrimitivePointers& state) const;

        /* ---- info ---- */

        // get lowest specific energy (temp floor with COOLING, else 0)
        double lowest_specific_energy() const;

        // get sources for kernels
        SourcePointers pointers() const;

      private:
        // sources
        CodeUnits             units;
        gravity_static::Field gravity;
        CoolingTable          cooling_table;
        Cooling               cooling;
        Stars                 stars;
        Agn                   agn;
        Limiters              limiters;

        // cold gas and state of the AGN
        device::Array<double> cold_mass{"astro: cold mass of every cell", 0};
        double                cold_mass_near_the_centre = 0.0;
        bool                  agn_fired                 = false;
        bool                  agn_switched              = false;
    };

} // namespace astro
