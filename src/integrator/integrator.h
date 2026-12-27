#pragma once

//  Integrator module:
//      - runs the loop over the syncs up to time_end
//      - START: begins steps of active cells (CFL steps, bins, 1st half of sources, gradients, fluxes)
//      - TIME: goes to the next sync and finds the cells whose step ends there
//      - MESH: moves seeds and builds the mesh (moving mesh)
//      - FINISH: ends steps (2nd half of fluxes, new primvars, 2nd half of sources)
//      - OUTPUT: writes a snapshot at the end of a top step if due

// simulation state (defined in simulation.h)
namespace simulation {
    struct Simulation;
} // namespace simulation

namespace integrator {

    // run simulation from the state setup::init left up to time_end
    void run(simulation::Simulation& sim);

} // namespace integrator
