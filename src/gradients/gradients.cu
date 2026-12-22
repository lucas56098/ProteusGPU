//  Gradients module: implementation of gradients.h

#include "gradients/gradients.h"

#include <cmath>

namespace gradients {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int    THREADS_PER_BLOCK             = 256;               // GPU launch settings (tuned for GH200)
        constexpr int    MIN_BLOCKS_PER_MULTIPROCESSOR = 2;
        constexpr int    N_VARIABLES                   = config::dim + 2;   // number of primvars
        constexpr double TOO_CLOSE                     = 1e-24;             // min squared distance to neighbour
        constexpr double SINGULAR                      = 1e-12;             // min det / diag product (else singular)

        // stores least squares system
        struct NormalEquations {
            double matrix[config::dim][config::dim] = {};
            Vec    right_side[N_VARIABLES]          = {};

            // add a neighbour to the system
            HD void add(double weight, const Vec& to_neighbour, const double* difference);
        };

        // stores min and max of each primvar over cell and its neighbours
        struct Range {
            double lowest[N_VARIABLES];
            double highest[N_VARIABLES];

            // start range at primvars of the cell
            HD void start_at(const double* value);

            // widen range to include primvars of a neighbour
            HD void include(const double* value);
        };

        // helpers for a single cell (defined at end of file)
        HD void compute_gradient_of_cell(int                            cell,
                                         const mesh::MeshPointers&      mesh,
                                         const gas::PrimitivePointers&  state,
                                         const Vec*                     mesh_velocity,
                                         const timesteps::StepPointers& steps,
                                         const GradientPointers&        gradients);
        HD gas::Primitive state_at_sync(int                            neighbour,
                                        const mesh::MeshPointers&      mesh,
                                        const gas::PrimitivePointers&  state,
                                        const Vec*                     mesh_velocity,
                                        const timesteps::StepPointers& steps,
                                        const GradientPointers&        gradients);
        HD void to_array(const gas::Primitive& w, double* array);
        HD void solve(const NormalEquations& equations, Vec* gradient);
        HD double limit_factor(double value, double lowest, double highest, double change);

    } // namespace

    /* ---- calc gradients ---- */

    // calc limited gradients for all cells in list
    void compute_gradients(const mesh::CellList&          cells,
                           const mesh::MeshPointers&      mesh,
                           const gas::PrimitivePointers&  state,
                           const Vec*                     mesh_velocity,
                           const timesteps::StepPointers& steps,
                           const GradientPointers&        gradients) {

        device::parallel_for<THREADS_PER_BLOCK, MIN_BLOCKS_PER_MULTIPROCESSOR>(cells.n, [=] HD(long i) {
            compute_gradient_of_cell(cells[(int)i], mesh, state, mesh_velocity, steps, gradients);
        });
    }

    /* ---- helpers for a single cell ---- */

    namespace {

        // calc limited gradients of a single cell (least squares fit over neighbours, then limiter)
        HD void compute_gradient_of_cell(int                            cell,
                                         const mesh::MeshPointers&      mesh,
                                         const gas::PrimitivePointers&  state,
                                         const Vec*                     mesh_velocity,
                                         const timesteps::StepPointers& steps,
                                         const GradientPointers&        gradients) {

            // load primvars of cell (gradients are calculated at its centroid)
            const Vec anchor = mesh.centroid_from_seed[cell];
            double    value[N_VARIABLES];
            to_array(gas::load(state, cell), value);

            // start system and range
            NormalEquations equations;
            Range           range;
            range.start_at(value);

            // add each neighbour to system and range
            const int    first_face      = mesh.first_face[cell];
            const int    end_face        = first_face + mesh.n_faces[cell];
            const double negligible_area = mesh::negligible_area_of(mesh, cell);
            for (int face = first_face; face < end_face; face++) {

                // skip tiny faces
                if (mesh.area[face] <= negligible_area) continue;

                // neighbour of this face
                const int neighbour = mesh.neighbour[face];

                // vector from centroid of cell to centroid of neighbour
                const Vec seed_to_seed = periodic_difference(mesh.seed[neighbour], mesh.seed[cell]);
                const Vec to_neighbour = seed_to_seed + mesh.centroid_from_seed[neighbour] - anchor;

                // skip neighbour if its centroid is too close
                const double squared_distance = norm2(to_neighbour);
                if (squared_distance < TOO_CLOSE) continue;

                // load primvars of neighbour (predicted to this sync)
                double neighbour_value[N_VARIABLES];
                to_array(state_at_sync(neighbour, mesh, state, mesh_velocity, steps, gradients), neighbour_value);

                // difference of primvars between neighbour and cell
                double difference[N_VARIABLES];
                for (int var = 0; var < N_VARIABLES; var++)
                    difference[var] = neighbour_value[var] - value[var];

                // add to system (weight: area / squared distance) and range
                equations.add(mesh.area[face] / squared_distance, to_neighbour, difference);
                range.include(neighbour_value);
            }

            // solve system for gradients
            Vec gradient[N_VARIABLES];
            solve(equations, gradient);

            // limiter: scale each gradient so that values at face centroids stay within range
            double limiter_factor[N_VARIABLES];
            for (int var = 0; var < N_VARIABLES; var++)
                limiter_factor[var] = 1.0;
            for (int face = first_face; face < end_face; face++) {
                if (mesh.area[face] <= negligible_area) continue;
                const Vec to_face = mesh::face_centroid_from_seed(mesh, cell, face) - anchor;
                for (int var = 0; var < N_VARIABLES; var++) {
                    const double change = dot(gradient[var], to_face); // change from cell centroid to face centroid
                    limiter_factor[var] = fmin(limiter_factor[var],
                                               limit_factor(value[var], range.lowest[var], range.highest[var], change));
                }
            }

            // store limited gradients
            Gradient limited;
            limited.density = limiter_factor[0] * gradient[0];
            for (int d = 0; d < config::dim; d++)
                limited.velocity[d] = limiter_factor[1 + d] * gradient[1 + d];
            limited.pressure = limiter_factor[config::dim + 1] * gradient[config::dim + 1];
            limited.anchor   = anchor;
            store(gradients, cell, limited);
        }

        // load primvars of a neighbour at this sync (predicted if it is in the middle of its step)
        HD gas::Primitive state_at_sync(int                            neighbour,
                                        const mesh::MeshPointers&      mesh,
                                        const gas::PrimitivePointers&  state,
                                        const Vec*                     mesh_velocity,
                                        const timesteps::StepPointers& steps,
                                        const GradientPointers&        gradients) {

            const gas::Primitive w = gas::load(state, neighbour);

            if constexpr (!config::individual_timesteps) { // global timestep: no prediction
                return w;
            } else { // individual timesteps: predict from start of its step to this sync
                const double since_start = timesteps::since_start(steps, neighbour);
                if (since_start == 0.0) return w;

                const Gradient gradient    = load(gradients, neighbour);
                Vec            from_anchor = mesh.centroid_from_seed[neighbour] - gradient.anchor;
                if constexpr (config::moving_mesh) from_anchor += since_start * (mesh_velocity[neighbour] - w.velocity);

                return predicted(w, gradient, from_anchor, since_start);
            }
        }

        // write primvars into an array (density, velocity components, pressure)
        HD void to_array(const gas::Primitive& w, double* array) {

            array[0] = w.density;
            for (int d = 0; d < config::dim; d++)
                array[1 + d] = w.velocity[d];
            array[config::dim + 1] = w.pressure;
        }

        // add a neighbour to the system (each product once, so the matrix stays exactly symmetric)
        HD void NormalEquations::add(double weight, const Vec& to_neighbour, const double* difference) {

            // matrix
            for (int a = 0; a < config::dim; a++) {
                for (int b = a; b < config::dim; b++) {
                    const double term = weight * to_neighbour[a] * to_neighbour[b];
                    matrix[a][b] += term;
                    if (b != a) matrix[b][a] += term;
                }
            }

            // right side
            for (int var = 0; var < N_VARIABLES; var++)
                right_side[var] += (weight * difference[var]) * to_neighbour;
        }

        // start range at primvars of the cell
        HD void Range::start_at(const double* value) {

            for (int var = 0; var < N_VARIABLES; var++) {
                lowest[var]  = value[var];
                highest[var] = value[var];
            }
        }

        // widen range to include primvars of a neighbour
        HD void Range::include(const double* value) {

            for (int var = 0; var < N_VARIABLES; var++) {
                lowest[var]  = fmin(lowest[var], value[var]);
                highest[var] = fmax(highest[var], value[var]);
            }
        }

        // solve system for gradients of all primvars (Cramer's rule)
        HD void solve(const NormalEquations& equations, Vec* gradient) {

            // inverse of matrix (times its determinant)
            const auto& m = equations.matrix;
            double      inverse[config::dim][config::dim];
            double      determinant, diagonal; // diagonal: product of diagonal entries
            if constexpr (config::dim == 2) {  // 2D
                determinant   = m[0][0] * m[1][1] - m[0][1] * m[1][0];
                diagonal      = m[0][0] * m[1][1];
                inverse[0][0] = m[1][1];
                inverse[0][1] = -m[0][1];
                inverse[1][0] = -m[1][0];
                inverse[1][1] = m[0][0];
            } else { // 3D
                inverse[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
                inverse[0][1] = m[0][2] * m[2][1] - m[0][1] * m[2][2];
                inverse[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
                inverse[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
                inverse[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
                inverse[1][2] = m[0][2] * m[1][0] - m[0][0] * m[1][2];
                inverse[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
                inverse[2][1] = m[0][1] * m[2][0] - m[0][0] * m[2][1];
                inverse[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
                determinant   = m[0][0] * inverse[0][0] + m[0][1] * inverse[1][0] + m[0][2] * inverse[2][0];
                diagonal      = m[0][0] * m[1][1] * m[2][2];
            }

            // return zero gradients if matrix is singular
            for (int var = 0; var < N_VARIABLES; var++)
                gradient[var] = Vec{};
            if (!(fabs(determinant) > SINGULAR * diagonal)) return;

            // gradient = inverse * right side / determinant
            for (int var = 0; var < N_VARIABLES; var++) {
                for (int a = 0; a < config::dim; a++) {
                    double sum = 0.0;
                    for (int b = 0; b < config::dim; b++)
                        sum += inverse[a][b] * equations.right_side[var][b];
                    gradient[var][a] = sum / determinant;
                }
            }
        }

        // calc factor that keeps value + change between lowest and highest
        HD double limit_factor(double value, double lowest, double highest, double change) {

            double factor = 1.0;
            if (change > 0.0 && value + change > highest) factor = (highest > value) ? (highest - value) / change : 0.0;
            if (change < 0.0 && value + change < lowest) factor = (lowest < value) ? (lowest - value) / change : 0.0;
            return fmin(fmax(factor, 0.0), 1.0);
        }

    } // namespace

} // namespace gradients
