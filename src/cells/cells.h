#pragma once

//  Cells module:
//      - stores all cell data of this rank (one array per variable)
//      - sorts cells, moves them to other ranks, copies them to ghost cells

#include "device/device.h"
#include "domain/domain.h"
#include "gas/gas.h"
#include "ghosts/ghosts.h"
#include "gradients/gradients.h"
#include "timesteps/timesteps.h"

namespace cells {

    // ghost cells store positions (moving mesh with individual timesteps)
    constexpr bool GHOST_CELLS_HOLD_POSITIONS = config::moving_mesh && config::individual_timesteps;

    /* ---- cell data ---- */

    // stores all cell data of this rank
    struct Cells {
        int n_cells = 0;

        // id (row in initial conditions) and seed position
        device::Array<long> id{"cells: ids", 0};
        device::Array<Vec>  position{"cells: seed positions", 0};

        // primvars
        device::Array<double> density{"cells: densities", 0};
        device::Array<Vec>    velocity{"cells: velocities", 0};
        device::Array<double> pressure{"cells: pressures", 0};

        // conserved vars
        device::Array<double> mass{"cells: masses", 0};
        device::Array<Vec>    momentum{"cells: momenta", 0};
        device::Array<double> energy{"cells: energies", 0};

        // gradients
        device::Array<Vec> density_gradient{"cells: density gradients", 0};
        device::Array<Vec> velocity_gradient[config::dim]; // [d]: gradient of velocity component d
        device::Array<Vec> pressure_gradient{"cells: pressure gradients", 0};
        device::Array<Vec> gradient_anchor{"cells: gradient anchors", 0};

        // flux limiter
        device::Array<double>         step_mass{"cells: masses at the start of their steps", 0};
        device::Array<double>         mass_loss{"cells: mass a cell would lose over its step", 0}; // incl. ghost cells
        device::Array<gas::Conserved> conserved_backup{"cells: conserved variables before the fluxes", 0};

        // mesh velocity and CFL timestep (from step start)
        device::Array<Vec>    mesh_velocity{"cells: mesh velocities", 0};
        device::Array<double> cfl_step{"cells: CFL steps", 0};

        // timesteps
        device::Array<double> source_clock{"cells: source clocks", 0}; // tick up to which sources ran
        timesteps::CellSteps  steps;

        // name the arrays of velocity_gradient
        Cells();
    };

    /* ---- pointers for GPU kernels ---- */

    // get pointers to primvars / conserved vars / gradients
    gas::PrimitivePointers primitive_of(Cells& cells);
    gas::ConservedPointers conserved_of(Cells& cells);
    gradients::GradientPointers gradients_of(Cells& cells);

    /* ---- field lists ---- */

    // call function on all fields, or on a group of fields
    template <typename Function> void for_each_field(Cells& cells, Function function);
    template <typename Function> void for_each_primitive_field(Cells& cells, Function function);
    template <typename Function> void for_each_gradient_field(Cells& cells, Function function);
    template <typename Function> void for_each_seed_field(Cells& cells, Function function);
    template <typename Function> void for_each_step_field(Cells& cells, Function function);

    /* ---- sort and move cells ---- */

    // make room for cells and ghost cells
    void make_room_for(Cells& cells, int n_cells, int n_ghost_cells);

    // sort cells along the Morton curve
    void sort_along_curve(Cells& cells);

    // move each cell to the rank that owns it
    void move_to_owners(Cells& cells, const domain::Domain& domain);

    // move seeds of ending cells to their next step (moving mesh)
    void move_seeds(Cells& cells, const mesh::CellList& ending, const timesteps::StepPointers& steps);

    // get seeds of cells and ghost cells at this sync
    void seeds_at_sync(Cells& cells, int n_ghost_cells, const timesteps::StepPointers& steps, Vec* seeds);

    /* ---- copy to ghost cells ---- */

    // copy primvars / gradients of active cells to their ghost cells
    void copy_primitive_variables_to_ghost_cells(Cells& cells, ghosts::Ghosts& ghosts, const mesh::CellList& active);
    void copy_gradients_to_ghost_cells(Cells& cells, ghosts::Ghosts& ghosts, const mesh::CellList& active);

    // copy all groups to all ghost cells
    void copy_everything_to_ghost_cells(Cells& cells, ghosts::Ghosts& ghosts);

    // copy all groups to the new ghost cells only
    void copy_everything_to_new_ghost_cells(Cells& cells, ghosts::Ghosts& ghosts);

    // copy mass loss to all ghost cells (for flux limiter)
    void copy_mass_loss_to_ghost_cells(Cells& cells, ghosts::Ghosts& ghosts);

} // namespace cells

// list of all fields
#include "fields.h"
