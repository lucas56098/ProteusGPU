//  Mesh motion module: implementation of mesh_motion.h
//      - regularization by distance of seed from centroid (Springel 2010)
//      - regularization by face angle (Vogelsberger et al. 2012)
//      - regularization by volume (current/experimental substitute for a missing (de-)refinement scheme)

#include "mesh_motion/mesh_motion.h"

#include <cmath>

namespace mesh_motion {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr double MAX_SEED_OFFSET  = 0.2;    // max distance of seed from centroid (as fraction of cell radius)
        constexpr double MAX_FACE_ANGLE   = 2.25;   // max face angle
        constexpr double MAX_RADIUS_RATIO = 1.0;    // max ratio of reference radius to cell radius
        constexpr double RAMP_START       = 0.75;   // regularize starts at this frac of limit and grows linearly

        // helpers for a single cell (defined at end of file)
        HD Vec mesh_velocity_of(int                           cell,
                                const mesh::MeshPointers&     mesh,
                                const gas::PrimitivePointers& state,
                                const Vec*                    density_gradient);
        HD Vec offset_of_seed(const Vec&            centroid_from_seed,
                              const gas::Primitive& w,
                              const Vec&            gradient, // density gradient of cell
                              double                radius);  // cell radius
        HD Vec regularization_by_distance(const Vec& offset, double radius, const gas::Primitive& w);
        HD Vec regularization_by_face_angle(int cell, const mesh::MeshPointers& mesh, const gas::Primitive& w);
        HD Vec regularization_by_volume(int cell, const mesh::MeshPointers& mesh, const gas::Primitive& w);

    } // namespace

    /* ---- mesh velocities ---- */

    // calc mesh velocity for all cells in list
    void mesh_velocities(const mesh::CellList&         cells,
                         const mesh::MeshPointers&     mesh,
                         const gas::PrimitivePointers& state,
                         const Vec*                    density_gradient,
                         Vec*                          mesh_velocity) {

        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            mesh_velocity[cell] = mesh_velocity_of(cell, mesh, state, density_gradient);
        });
    }

    /* ---- helpers for a single cell ---- */

    namespace {

        // calc mesh velocity of a single cell (gas velocity + regularization)
        HD Vec mesh_velocity_of(int                           cell,
                                const mesh::MeshPointers&     mesh,
                                const gas::PrimitivePointers& state,
                                const Vec*                    density_gradient) {

            // load primvars
            const gas::Primitive w = gas::load(state, cell);
            Vec                  regularization{};

            // regularize by distance of seed from centroid
            if constexpr (config::regularization_speed_by_distance > 0.0) {
                const double radius = radius_of_ball(mesh.volume[cell]);
                const Vec    offset = offset_of_seed(mesh.centroid_from_seed[cell], w, density_gradient[cell], radius);
                regularization      = regularization_by_distance(offset, radius, w);
            }

            // regularize by face angle (keep the stronger of the two)
            if constexpr (config::regularization_speed_by_face_angle > 0.0) {
                const Vec by_face_angle = regularization_by_face_angle(cell, mesh, w);
                if (norm2(by_face_angle) > norm2(regularization)) regularization = by_face_angle;
            }

            // regularize by volume (added on top)
            if constexpr (config::regularization_speed_by_volume > 0.0) {
                regularization = regularization + regularization_by_volume(cell, mesh, w);
            }

            return w.velocity + regularization;
        }

        // calc offset from seed to target point (centroid, shifted up the density gradient)
        HD Vec offset_of_seed(const Vec&            centroid_from_seed,
                              const gas::Primitive& w,
                              const Vec&            gradient,
                              double                radius) {

            // no density gradient: target is centroid
            const double steepness = sqrt(norm2(gradient));
            if (!(steepness > 0.0 && radius > 0.0)) return centroid_from_seed;

            // step up the gradient: smaller root of 2 x^2 - (3 R + L) x + R^2 = 0 (R: radius, L: density / gradient)
            const double length             = w.density / steepness;
            const double linear_coefficient = 3.0 * radius + length;
            const double discriminant       = linear_coefficient * linear_coefficient - 8.0 * radius * radius;
            if (!(discriminant > 0.0)) return centroid_from_seed; // no root: target is centroid

            // return centroid shifted by step (max R / 4)
            const double step = fmin((linear_coefficient - sqrt(discriminant)) / 4.0, 0.25 * radius);
            return centroid_from_seed + (step * gradient) / steepness;
        }

        // calc regularization by distance of seed from target point (towards target)
        HD Vec regularization_by_distance(const Vec& offset, double radius, const gas::Primitive& w) {

            // return zero if seed is close enough or gas is unphysical
            const double distance = sqrt(norm2(offset));
            const double limit    = MAX_SEED_OFFSET * radius;
            if (!(radius > 0.0 && distance > RAMP_START * limit) || !(w.density > 0.0 && w.pressure > 0.0))
                return Vec{};

            // strength (ramp up to full strength at limit)
            const double max_strength = config::regularization_speed_by_distance;
            const double strength     = (distance > limit)
                                            ? max_strength
                                            : max_strength * (distance - RAMP_START * limit) / ((1.0 - RAMP_START) * limit);

            // return velocity towards target (strength * sound speed)
            return ((strength * gas::sound_speed(w)) * offset) / distance;
        }

        // calc regularization by largest face angle of cell (towards centroid)
        HD Vec regularization_by_face_angle(int cell, const mesh::MeshPointers& mesh, const gas::Primitive& w) {

            // find largest face angle
            double max_angle = 0.0;
            for (int face = mesh.first_face[cell]; face < mesh.first_face[cell] + mesh.n_faces[cell]; face++) {

                // half distance to neighbour
                const double half_distance =
                    0.5 * sqrt(norm2(periodic_difference(mesh.seed[mesh.neighbour[face]], mesh.seed[cell])));
                if (!(half_distance > 0.0)) continue;

                // face angle = face size / half distance (2D: half face length, 3D: radius of disc with face area)
                const double angle = (config::dim == 2) ? 0.5 * mesh.area[face] / half_distance
                                                        : sqrt(mesh.area[face] / M_PI) / half_distance;
                max_angle          = fmax(max_angle, angle);
            }

            // return zero if face angles are small enough or gas is unphysical
            const Vec    offset   = mesh.centroid_from_seed[cell];
            const double distance = sqrt(norm2(offset));
            if (!(max_angle > RAMP_START * MAX_FACE_ANGLE && distance > 0.0) || !(w.density > 0.0 && w.pressure > 0.0))
                return Vec{};

            // strength (ramp up to full strength at MAX_FACE_ANGLE)
            const double max_strength = config::regularization_speed_by_face_angle;
            const double strength =
                (max_angle > MAX_FACE_ANGLE)
                    ? max_strength
                    : max_strength * (max_angle - RAMP_START * MAX_FACE_ANGLE) / ((1.0 - RAMP_START) * MAX_FACE_ANGLE);

            // return velocity towards centroid (strength * sound speed)
            return ((strength * gas::sound_speed(w)) * offset) / distance;
        }

        // calc regularization by volume (small cells move towards larger neighbours)
        HD Vec regularization_by_volume(int cell, const mesh::MeshPointers& mesh, const gas::Primitive& w) {

            // return zero if cell is large enough or gas is unphysical
            const double radius = radius_of_ball(mesh.volume[cell]);
            if (!(radius > 0.0 && mesh.reference_radius > 0.0) || !(w.density > 0.0 && w.pressure > 0.0)) return Vec{};
            const double radius_ratio = mesh.reference_radius / radius;
            if (!(radius_ratio > MAX_RADIUS_RATIO)) return Vec{};

            // direction towards larger neighbours (weighted by face area and volume difference)
            Vec towards_larger{};
            for (int face = mesh.first_face[cell]; face < mesh.first_face[cell] + mesh.n_faces[cell]; face++) {
                const Vec    to_neighbour = periodic_difference(mesh.seed[mesh.neighbour[face]], mesh.seed[cell]);
                const double distance     = sqrt(norm2(to_neighbour));
                if (!(distance > 0.0)) continue;
                const double weight =
                    mesh.area[face] * (mesh.volume[mesh.neighbour[face]] - mesh.volume[cell]) / distance;
                towards_larger = towards_larger + weight * to_neighbour;
            }
            const double length = sqrt(norm2(towards_larger));
            if (!(length > 0.0)) return Vec{};

            // strength (full strength at twice MAX_RADIUS_RATIO)
            const double strength = config::regularization_speed_by_volume *
                                    fmin((radius_ratio - MAX_RADIUS_RATIO) / MAX_RADIUS_RATIO, 1.0);

            // return velocity towards larger neighbours (strength * faster of sound speed and gas speed)
            const double speed = fmax(gas::sound_speed(w), sqrt(norm2(w.velocity)));
            return ((strength * speed) * towards_larger) / length;
        }

    } // namespace

} // namespace mesh_motion
