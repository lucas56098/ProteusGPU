#pragma once

//  Hydro module:
//      - chooses CFL timesteps
//      - calculates fluxes
//      - converts between primitive and conserved variables

#include "gradients/gradients.h"
#include "riemann/riemann.h"
#include "timesteps/timesteps.h"

namespace hydro {

    /* ---- CFL timesteps ---- */

    // calc CFL timestep for all cells in list
    void cfl_steps(const mesh::CellList&         cells,             // cells to compute
                   const mesh::MeshPointers&     mesh,              // mesh
                   const gas::PrimitivePointers& state,             // primvars
                   const Vec*                    mesh_velocity,
                   double                        cfl_fraction,
                   double*                       cfl_step);         // out: CFL time step of the cells

    // calc CFL time step of a single cell
    HD inline double cfl_step_of(const gas::Primitive& w,                   // primvars of cell
                                 double                volume,              // cell volume
                                 const Vec&            mesh_velocity,
                                 double                cfl_fraction,
                                 double                min_soundspeed,      // lower limits (only used by AGN)
                                 double                min_gasvel) {

        // get gas velocity relative to mesh
        double gas_vel = sqrt(norm2(config::moving_mesh ? w.velocity - mesh_velocity : w.velocity));

        // calc sound speed
        double soundspeed = (w.density > 0.0 && w.pressure > 0.0) ? gas::sound_speed(w) : 0.0;

        // apply limits
        if (min_soundspeed > soundspeed) soundspeed = min_soundspeed;
        if (min_gasvel > gas_vel) gas_vel = min_gasvel;

        // return CFL timestep
        return cfl_fraction * (radius_of_ball(volume) / (soundspeed + gas_vel));
    }

    /* ---- prep before fluxes ---- */

    // save start masses for flux limiter
    void masses_at_start_of_step(const mesh::CellList&         cells,
                                 const mesh::MeshPointers&     mesh,
                                 const gas::PrimitivePointers& state,
                                 double*                       step_mass);  // out: mass of each cell

    // convert primvars into conserved
    void conserved_from_primitive(const mesh::CellList&         cells,
                                  const mesh::MeshPointers&     mesh,
                                  const gas::PrimitivePointers& state,
                                  const gas::ConservedPointers& conserved); // out: conserved vars

    /* ---- fluxes and flux limiter ---- */

    // stores flux count and how many were limited
    struct FluxCount {
        long long faces   = 0;
        long long limited = 0; // fluxes reduced by the limiter
    };

    // backups conserved vars to later redo fluxes with limiter
    void save_conserved(const mesh::CellList& cells, const gas::ConservedPointers& conserved, gas::Conserved* backup);

    // restores conserved vars from backup
    void restore_conserved(const mesh::CellList&         cells,
                           const gas::Conserved*         backup,
                           const gas::ConservedPointers& conserved);

    // apply fluxes for all cells to their conserved vars
    FluxCount apply_fluxes(const mesh::CellList&              cells,
                           const mesh::MeshPointers&          mesh,
                           const gas::PrimitivePointers&      state,
                           const gradients::GradientPointers& gradients,
                           const Vec*                         mesh_velocity,
                           const timesteps::StepPointers&     steps,                    // timesteps of cells
                           timesteps::Half                    half,                     // 1st/2nd half of the step
                           double                             lowest_specific_energy,   // temp floor
                           const double*                      step_mass,     // mass at start of the step
                           const double*                      mass_loss,     // (limit cells losing > 90% mass)
                           double*                            mass_loss_out, // (out: for limiting in 2nd pass)
                           const gas::ConservedPointers&      conserved);    // out: updated conserved vars

    // number of cells that would lose too much mass, so that the limiter is needed
    long long count_too_much_mass_loss(const mesh::CellList& cells, const double* step_mass, const double* mass_loss);

    /* ---- after applying the fluxes ---- */

    // stores how many cells hit negative thermal energy
    struct ThermalFloorCount {
        long long cells  = 0;       // cells with neg thermal energy
        double    energy = 0.0;     // energy added to set it to zero
    };

    // convert conserved vars into primvars (negative thermal energy is set to zero (same as Arepo))
    ThermalFloorCount primitive_from_conserved(const mesh::CellList&         cells,
                                               const mesh::MeshPointers&     mesh,
                                               const gas::ConservedPointers& conserved,
                                               double                        lowest_specific_energy,
                                               const gas::PrimitivePointers& state); // out: primvars

    // stops run if cell has density <= 0, energy <= 0 or a NaN
    void stop_if_unphysical(const mesh::CellList&         cells,
                            const gas::PrimitivePointers& state,
                            const gas::ConservedPointers& conserved);

} // namespace hydro
