//  Hydro module: implementation of hydro.h

#include "hydro/hydro.h"

#include "logging/logging.h"

#include <cmath>

namespace hydro {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int    THREADS_PER_BLOCK             = 256;   // GPU launch settings (tuned for GH200)
        constexpr int    MIN_BLOCKS_PER_MULTIPROCESSOR = 2;
        constexpr double MAX_MASS_LOSS                 = 0.9;   // max mass loss per step (Arepo: per face, we: sum)
        constexpr double MAX_CENTROID_OFFSET           = 0.9;   // max face centroid offset (frac of seed distance)

        // stores how many cells are unphysical
        struct UnphysicalCells {
            long long density_not_positive;
            long long energy_not_positive;
            long long not_a_number;
        };

        // helpers for a single cell or face (defined at end of file)
        HD double cfl_step_of_cell(int                           cell,
                                   const mesh::MeshPointers&     mesh,
                                   const gas::PrimitivePointers& state,
                                   const Vec*                    mesh_velocity,
                                   double                        cfl_fraction);
        HD void apply_fluxes_of_cell(int                                cell,
                                     const mesh::MeshPointers&          mesh,
                                     const gas::PrimitivePointers&      state,
                                     const gradients::GradientPointers& gradients,
                                     const Vec*                         mesh_velocity,
                                     const timesteps::StepPointers&     steps,
                                     timesteps::Half                    half,
                                     double                             lowest_specific_energy,
                                     const double*                      step_mass,
                                     const double*                      mass_loss,
                                     double*                            mass_loss_out,
                                     const gas::ConservedPointers&      conserved,
                                     int*                               counts_out); // out: faces, limited fluxes
        HD gas::Flux flux_over_face(int                                cell,
                                    int                                face,
                                    const gas::Primitive&              w,          // primvars of cell
                                    const gradients::Gradient&         gradient,   // gradient of cell
                                    const timesteps::FaceTimes&        face_times, // flux dt, times since step starts
                                    const mesh::MeshPointers&          mesh,
                                    const gas::PrimitivePointers&      state,
                                    const gradients::GradientPointers& gradients,
                                    const Vec*                         mesh_velocity,
                                    double                             lowest_specific_energy);
        HD Vec velocity_of_face(int                       face,
                                const Vec&                mesh_velocity_of_cell,
                                const Vec&                mesh_velocity_of_neighbour,
                                const Vec&                to_neighbour, // seed to seed
                                const Frame&              frame,        // normal and tangents of face
                                const mesh::MeshPointers& mesh);
        HD UnphysicalCells unphysical_cells_of(const gas::Primitive& w, double energy);

    } // namespace

    /* ---- CFL timesteps ---- */

    // calc CFL timestep for all cells in list
    void cfl_steps(const mesh::CellList&         cells,
                   const mesh::MeshPointers&     mesh,
                   const gas::PrimitivePointers& state,
                   const Vec*                    mesh_velocity,
                   double                        cfl_fraction,
                   double*                       cfl_step) {

        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            cfl_step[cell] = cfl_step_of_cell(cell, mesh, state, mesh_velocity, cfl_fraction);
        });
    }

    /* ---- prep before fluxes ---- */

    // save start masses for flux limiter
    void masses_at_start_of_step(const mesh::CellList&         cells,
                                 const mesh::MeshPointers&     mesh,
                                 const gas::PrimitivePointers& state,
                                 double*                       step_mass) {

        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            step_mass[cell] = state.density[cell] * mesh.volume[cell];
        });
    }

    // convert primvars into conserved
    void conserved_from_primitive(const mesh::CellList&         cells,
                                  const mesh::MeshPointers&     mesh,
                                  const gas::PrimitivePointers& state,
                                  const gas::ConservedPointers& conserved) {

        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            gas::store(conserved, cell, gas::conserved_of(gas::load(state, cell), mesh.volume[cell]));
        });
    }

    /* ---- fluxes and flux limiter ---- */

    // backups conserved vars to later redo fluxes with limiter
    void save_conserved(const mesh::CellList& cells, const gas::ConservedPointers& conserved, gas::Conserved* backup) {
        device::parallel_for(cells.n, [=] HD(long i) { backup[i] = gas::load(conserved, cells[(int)i]); });
    }

    // restores conserved vars from backup
    void restore_conserved(const mesh::CellList&         cells,
                           const gas::Conserved*         backup,
                           const gas::ConservedPointers& conserved) {
        device::parallel_for(cells.n, [=] HD(long i) { gas::store(conserved, cells[(int)i], backup[i]); });
    }

    // apply fluxes for all cells to their conserved vars
    FluxCount apply_fluxes(const mesh::CellList&              cells,
                           const mesh::MeshPointers&          mesh,
                           const gas::PrimitivePointers&      state,
                           const gradients::GradientPointers& gradients,
                           const Vec*                         mesh_velocity,
                           const timesteps::StepPointers&     steps,
                           timesteps::Half                    half,
                           double                             lowest_specific_energy,
                           const double*                      step_mass,
                           const double*                      mass_loss,
                           double*                            mass_loss_out,
                           const gas::ConservedPointers&      conserved) {

        // return if no cells in list
        if (cells.n == 0) return FluxCount{};

        // temp memory for counters (2 per cell: faces, limited fluxes)
        const long bytes  = 2l * cells.n * (long)sizeof(int);
        int*       counts = static_cast<int*>(device::allocate_temporary(bytes));

        // apply fluxes of each cell (one thread per cell)
        device::parallel_for<THREADS_PER_BLOCK, MIN_BLOCKS_PER_MULTIPROCESSOR>(cells.n, [=] HD(long i) {
            apply_fluxes_of_cell(cells[(int)i],
                                 mesh,
                                 state,
                                 gradients,
                                 mesh_velocity,
                                 steps,
                                 half,
                                 lowest_specific_energy,
                                 step_mass,
                                 mass_loss,
                                 mass_loss_out,
                                 conserved,
                                 &counts[2 * i]);
        });

        // sum up counters of all cells
        FluxCount count;
        count.faces   = device::sum(cells.n, [=] HD(long i) { return (long long)counts[2 * i]; });
        count.limited = device::sum(cells.n, [=] HD(long i) { return (long long)counts[2 * i + 1]; });

        // free temp memory
        device::free_temporary(counts, bytes);

        // return counts
        return count;
    }

    // number of cells that would lose too much mass, so that the limiter is needed
    long long count_too_much_mass_loss(const mesh::CellList& cells, const double* step_mass, const double* mass_loss) {

        return device::sum(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            return (long long)(mass_loss[cell] > MAX_MASS_LOSS * step_mass[cell]); // 1 if cell loses > 90%
        });
    }

    /* ---- after applying the fluxes ---- */

    // convert conserved vars into primvars (negative thermal energy is set to zero (same as Arepo))
    ThermalFloorCount primitive_from_conserved(const mesh::CellList&         cells,
                                               const mesh::MeshPointers&     mesh,
                                               const gas::ConservedPointers& conserved,
                                               double                        lowest_specific_energy,
                                               const gas::PrimitivePointers& state) {

        // kinetic energy of cell
        const auto E_kinetic_of = [] HD(const gas::Conserved& u) { return 0.5 * norm2(u.momentum) / u.mass; };

        // count cells with neg thermal energy and energy needed to fix them
        ThermalFloorCount count;

        count.cells = device::sum(cells.n, [=] HD(long i) {
            const gas::Conserved u = gas::load(conserved, cells[(int)i]);
            return (long long)(u.energy < E_kinetic_of(u)); // has negative thermal energy?
        });

        count.energy = device::sum(cells.n, [=] HD(long i) {
            const gas::Conserved u = gas::load(conserved, cells[(int)i]);
            return (u.energy < E_kinetic_of(u)) ? E_kinetic_of(u) - u.energy : 0.0; // energy needed to fix that
        });

        // convert each cell
        device::parallel_for(cells.n, [=] HD(long i) {
            // load cell + conserved state
            const int      cell                    = cells[(int)i];
            gas::Conserved u                       = gas::load(conserved, cell);
            const bool     thermal_energy_negative = u.energy < E_kinetic_of(u);

            // set neg thermal energy to zero
            if (thermal_energy_negative) {
                u.energy               = E_kinetic_of(u);
                conserved.energy[cell] = u.energy;
            }

            // convert into primvars
            gas::Primitive w = gas::primitive_of(u, mesh.volume[cell]);
            if (thermal_energy_negative) w.pressure = 0.0;

            // apply temp floor
            if (lowest_specific_energy > 0.0)
                w = gas::with_temperature_floor(w, state.velocity[cell], lowest_specific_energy);

            // store primvars
            gas::store(state, cell, w);
        });

        return count;
    }

    // stops run if cell has density <= 0, energy <= 0 or a NaN
    void stop_if_unphysical(const mesh::CellList&         cells,
                            const gas::PrimitivePointers& state,
                            const gas::ConservedPointers& conserved) {

        // count unphysical cells on this rank
        const UnphysicalCells on_this_rank = device::reduce(
            cells.n,
            UnphysicalCells{0, 0, 0},
            // check a single cell
            [=] HD(long i) {
                const int cell = cells[(int)i];
                return unphysical_cells_of(gas::load(state, cell), conserved.energy[cell]);
            },
            // add up two counts
            [] HD(const UnphysicalCells& a, const UnphysicalCells& b) {
                return UnphysicalCells{a.density_not_positive + b.density_not_positive,
                                       a.energy_not_positive + b.energy_not_positive,
                                       a.not_a_number + b.not_a_number};
            });

        // return if all cells are physical
        if (on_this_rank.density_not_positive + on_this_rank.energy_not_positive + on_this_rank.not_a_number == 0)
            return;

        // else stop run and print counts
        logging::stop_run("HYDRO: unphysical cells on this rank: %lld with density <= 0, %lld with energy <= 0, "
                          "%lld with a NaN; the run stops",
                          on_this_rank.density_not_positive,
                          on_this_rank.energy_not_positive,
                          on_this_rank.not_a_number);
    }

    /* ---- helpers for a single cell or face ---- */

    namespace {

        // calc CFL timestep of a single cell
        HD double cfl_step_of_cell(int                           cell,
                                   const mesh::MeshPointers&     mesh,
                                   const gas::PrimitivePointers& state,
                                   const Vec*                    mesh_velocity,
                                   double                        cfl_fraction) {

            // mesh velocity of cell (zero for static mesh)
            const Vec velocity_of_mesh = config::moving_mesh ? mesh_velocity[cell] : Vec{};

            // return CFL timestep
            return cfl_step_of(gas::load(state, cell), mesh.volume[cell], velocity_of_mesh, cfl_fraction, 0.0, 0.0);
        }

        // apply fluxes of a single cell to its conserved vars
        HD void apply_fluxes_of_cell(int                                cell,
                                     const mesh::MeshPointers&          mesh,
                                     const gas::PrimitivePointers&      state,
                                     const gradients::GradientPointers& gradients,
                                     const Vec*                         mesh_velocity,
                                     const timesteps::StepPointers&     steps,
                                     timesteps::Half                    half,
                                     double                             lowest_specific_energy,
                                     const double*                      step_mass,
                                     const double*                      mass_loss,
                                     double*                            mass_loss_out,
                                     const gas::ConservedPointers&      conserved,
                                     int*                               counts_out) {

            // load primvars and gradient
            const gas::Primitive      w        = gas::load(state, cell);
            const gradients::Gradient gradient = gradients::load(gradients, cell);

            // sums over all faces
            gas::Conserved outflow{}; // outflow of conserved vars
            double         mass_out = 0.0; // mass outflow per time (without limiter)
            int            n_faces = 0, n_limited = 0; // faces with flux, limited fluxes

            // loop over faces of cell
            const int first_face = mesh.first_face[cell];
            for (int face = first_face; face < first_face + mesh.n_faces[cell]; face++) {

                // skip faces without flux at this sync
                const int                  neighbour  = mesh.neighbour[face];
                const timesteps::FaceTimes face_times = timesteps::face_times(steps, cell, neighbour, half);
                if (face_times.dt == 0.0) continue;
                n_faces++;

                // calc flux per area and time
                const gas::Flux flux = flux_over_face(
                    cell, face, w, gradient, face_times, mesh, state, gradients, mesh_velocity, lowest_specific_energy);

                // flux limiter (both cells of face use upwind cell, so they reduce flux by same factor)
                const int    upwind       = (flux.mass > 0.0) ? cell : neighbour; // cell the mass flows out of
                const double max_mass_out = MAX_MASS_LOSS * step_mass[upwind];
                const double limiter_factor =
                    (mass_loss && mass_loss[upwind] > max_mass_out) ? max_mass_out / mass_loss[upwind] : 1.0;
                if (limiter_factor < 1.0) n_limited++;

                // sum up mass outflow (without limiter) for mass loss
                if (flux.mass > 0.0) mass_out += flux.mass * mesh.area[face];

                // add flux of face to total outflow
                const double amount = limiter_factor * face_times.dt * mesh.area[face]; // flux -> conserved vars
                outflow.mass += amount * flux.mass;
                outflow.momentum += amount * flux.momentum;
                outflow.energy += amount * flux.energy;
            }

            // write counters
            counts_out[0] = n_faces;
            counts_out[1] = n_limited;

            // write mass loss (mass cell would lose in its full step)
            if (mass_loss_out) mass_loss_out[cell] = mass_out * timesteps::planned_length_of_step(steps, cell);

            // subtract outflow from conserved vars of cell
            gas::Conserved u = gas::load(conserved, cell);
            u.mass -= outflow.mass;
            u.momentum -= outflow.momentum;
            u.energy -= outflow.energy;
            gas::store(conserved, cell, u);
        }

        // calc HLLC flux per area and time over a single face (in box frame, normal is from cell to neighbour)
        HD gas::Flux flux_over_face(int                                cell,
                                    int                                face,
                                    const gas::Primitive&              w,
                                    const gradients::Gradient&         gradient,
                                    const timesteps::FaceTimes&        face_times,
                                    const mesh::MeshPointers&          mesh,
                                    const gas::PrimitivePointers&      state,
                                    const gradients::GradientPointers& gradients,
                                    const Vec*                         mesh_velocity,
                                    double                             lowest_specific_energy) {

            // geometry of face
            const int   neighbour    = mesh.neighbour[face];
            const Vec   to_neighbour = periodic_difference(mesh.seed[neighbour], mesh.seed[cell]); // seed to seed
            const Frame frame        = frame_around(to_neighbour); // normal and tangents
            const Vec   centroid     = mesh::face_centroid_from_seed(mesh, face, to_neighbour, frame);

            // load primvars and gradient of neighbour
            const gradients::Gradient gradient_of_neighbour = gradients::load(gradients, neighbour);
            const gas::Primitive      w_of_neighbour        = gas::load(state, neighbour);

            // face centroid relative to where each gradient was calculated (anchor)
            Vec from_anchor              = centroid - gradient.anchor;
            Vec from_anchor_of_neighbour = centroid - to_neighbour - gradient_of_neighbour.anchor;
            if constexpr (config::moving_mesh) {
                // add how far the seed moved relative to the gas since its step started
                from_anchor += face_times.since_start_of_cell * (mesh_velocity[cell] - w.velocity);
                from_anchor_of_neighbour +=
                    face_times.since_start_of_neighbour * (mesh_velocity[neighbour] - w_of_neighbour.velocity);
            }

            // extrapolate both sides to face centroid in space and time (left: cell, right: neighbour)
            gas::Primitive left  = gradients::predicted(w, gradient, from_anchor, face_times.since_start_of_cell);
            gas::Primitive right = gradients::predicted(
                w_of_neighbour, gradient_of_neighbour, from_anchor_of_neighbour, face_times.since_start_of_neighbour);

            // moving mesh: go into frame of moving face
            Vec face_velocity{};
            if constexpr (config::moving_mesh) {
                face_velocity =
                    velocity_of_face(face, mesh_velocity[cell], mesh_velocity[neighbour], to_neighbour, frame, mesh);
                left  = gas::in_moving_frame(left, face_velocity);
                right = gas::in_moving_frame(right, face_velocity);
            }

            // apply floors, rotate into face frame (normal, tangents) and solve Riemann problem
            const gas::Primitive left_in_frame  = gas::in_frame(gas::with_floors(left, lowest_specific_energy), frame);
            const gas::Primitive right_in_frame = gas::in_frame(gas::with_floors(right, lowest_specific_energy), frame);
            const gas::Flux      flux           = riemann::hllc(left_in_frame, right_in_frame);

            // return flux rotated back to box axes (and out of moving frame)
            if constexpr (config::moving_mesh) {
                return gas::out_of_moving_frame(gas::out_of_frame(flux, frame), face_velocity);
            } else {
                return gas::out_of_frame(flux, frame);
            }
        }

        // calc velocity of a face (mean velocity of both seeds + rotation if seeds move sideways)
        HD Vec velocity_of_face(int                       face,
                                const Vec&                mesh_velocity_of_cell,
                                const Vec&                mesh_velocity_of_neighbour,
                                const Vec&                to_neighbour,
                                const Frame&              frame,
                                const mesh::MeshPointers& mesh) {

            // face centroid relative to middle of the seeds
            Vec from_middle{};
            for (int t = 0; t < config::dim - 1; t++)
                from_middle += mesh.centroid_along_face[(config::dim - 1) * (long)face + t] * frame.tangent[t];

            // distances
            const double distance            = sqrt(norm2(to_neighbour)); // between the seeds
            const double centroid_off_middle = sqrt(norm2(from_middle)); // centroid from middle of the seeds
            const double max_offset          = MAX_CENTROID_OFFSET * distance;

            // normal speed of face centroid from rotation (limited for centroids far off the middle)
            double turn = dot(from_middle, mesh_velocity_of_cell - mesh_velocity_of_neighbour) / distance;
            if (centroid_off_middle > max_offset) turn *= max_offset / centroid_off_middle;

            // return mean seed velocity + rotation
            return 0.5 * (mesh_velocity_of_cell + mesh_velocity_of_neighbour) + turn * frame.normal;
        }

        // check a single cell for density <= 0, energy <= 0 and NaN
        HD UnphysicalCells unphysical_cells_of(const gas::Primitive& w, double energy) {

            // check for NaN (x != x is only true for NaN)
            bool not_a_number = (w.density != w.density) || (w.pressure != w.pressure) || (energy != energy);
            for (int d = 0; d < config::dim; d++)
                not_a_number = not_a_number || (w.velocity[d] != w.velocity[d]);

            // return 1 for each problem found
            return UnphysicalCells{w.density <= 0.0 ? 1 : 0, energy <= 0.0 ? 1 : 0, not_a_number ? 1 : 0};
        }

    } // namespace

} // namespace hydro
