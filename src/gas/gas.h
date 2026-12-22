#pragma once

//  Gas module:
//      - stores gas state of a cell (primvars, conserved vars, flux)
//      - converts between primvars and conserved vars (ideal gas)
//      - moves gas state into face frame and back
//      - applies density, pressure and temp floors

#include "math/math.h"

namespace gas {

    /* ---- gas state ---- */

    // primvars of a cell
    struct Primitive {
        double density;
        Vec    velocity;
        double pressure;
    };

    // conserved vars of a cell
    struct Conserved {
        double mass;
        Vec    momentum;
        double energy; // total energy (thermal + kinetic)
    };

    // flux through a face (per area and time)
    struct Flux {
        double mass;
        Vec    momentum;
        double energy;
    };

    // stores pointers to the primvar arrays of all cells (for GPU kernels)
    struct PrimitivePointers {
        double* density;
        Vec*    velocity;
        double* pressure;
    };

    // stores pointers to the conserved var arrays of all cells (for GPU kernels)
    struct ConservedPointers {
        double* mass;
        Vec*    momentum;
        double* energy;
    };

    /* ---- load and store ---- */

    // load primvars / conserved vars of a cell from the arrays
    HD inline Primitive load(const PrimitivePointers& w, int cell);
    HD inline Conserved load(const ConservedPointers& u, int cell);

    // store primvars / conserved vars of a cell into the arrays
    HD inline void store(const PrimitivePointers& w, int cell, const Primitive& value);
    HD inline void store(const ConservedPointers& u, int cell, const Conserved& value);

    /* ---- ideal gas ---- */

    // calc total energy per volume
    HD inline double energy_density(const Primitive& w);

    // calc sound speed
    HD inline double sound_speed(const Primitive& w);

    // calc pressure from total energy per volume
    HD inline double pressure_of(double density, const Vec& velocity, double energy_per_volume);

    /* ---- conversion between primvars and conserved vars ---- */

    // convert primvars into conserved
    HD inline Conserved conserved_of(const Primitive& w, double volume);

    // convert conserved vars into primvars
    HD inline Primitive primitive_of(const Conserved& u, double volume);

    /* ---- face frame ---- */

    // rotate velocity into face frame (x: normal, y/z: tangents)
    HD inline Primitive in_frame(const Primitive& w, const Frame& frame);

    // rotate flux back into box axes
    HD inline Flux out_of_frame(const Flux& f, const Frame& frame);

    // move gas state into frame that moves with frame_velocity
    HD inline Primitive in_moving_frame(const Primitive& w, const Vec& frame_velocity);

    // move flux back from moving frame into rest frame
    HD inline Flux out_of_moving_frame(const Flux& f, const Vec& frame_velocity);

    /* ---- floors ---- */

    // apply density and pressure floor (pressure floor from temp floor if set)
    HD inline Primitive with_floors(Primitive w, double lowest_specific_energy);

    // apply temp floor (nearly empty cells are reset)
    HD inline Primitive with_temperature_floor(Primitive  w,
                                               const Vec& velocity_before, // velocity before the step
                                               double     lowest_specific_energy);

} // namespace gas

// implementation
#include "state.h"
