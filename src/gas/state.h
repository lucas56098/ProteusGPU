#pragma once

//  Gas module: implementation of gas.h

#include <cmath>

namespace gas {

    /* ---- constants ---- */

    constexpr double DENSITY_FLOOR      = 1e-12;    // density floor (code units)
    constexpr double PRESSURE_FLOOR     = 1e-12;    // pressure floor (code units)
    constexpr double EMPTY_CELL_DENSITY = 1e-13;    // density of a nearly empty cell after reset

    /* ---- load and store ---- */

    // load primvars of a cell from the arrays
    HD inline Primitive load(const PrimitivePointers& w, int cell) {
        return Primitive{w.density[cell], w.velocity[cell], w.pressure[cell]};
    }

    // load conserved vars of a cell from the arrays
    HD inline Conserved load(const ConservedPointers& u, int cell) {
        return Conserved{u.mass[cell], u.momentum[cell], u.energy[cell]};
    }

    // store primvars of a cell into the arrays
    HD inline void store(const PrimitivePointers& w, int cell, const Primitive& value) {

        w.density[cell]  = value.density;
        w.velocity[cell] = value.velocity;
        w.pressure[cell] = value.pressure;
    }

    // store conserved vars of a cell into the arrays
    HD inline void store(const ConservedPointers& u, int cell, const Conserved& value) {

        u.mass[cell]     = value.mass;
        u.momentum[cell] = value.momentum;
        u.energy[cell]   = value.energy;
    }

    /* ---- ideal gas ---- */

    // calc total energy per volume
    HD inline double energy_density(const Primitive& w) {
        return w.pressure * config::gamma_minus_one_inv + 0.5 * w.density * norm2(w.velocity);
    }

    // calc sound speed
    HD inline double sound_speed(const Primitive& w) {
        return sqrt(config::adiabatic_index * w.pressure / w.density);
    }

    // calc pressure from total energy per volume
    HD inline double pressure_of(double density, const Vec& velocity, double energy_per_volume) {
        return (energy_per_volume - 0.5 * density * norm2(velocity)) / config::gamma_minus_one_inv;
    }

    /* ---- conversion between primvars and conserved vars ---- */

    // convert primvars into conserved
    HD inline Conserved conserved_of(const Primitive& w, double volume) {

        const double mass = w.density * volume;
        return Conserved{mass, mass * w.velocity, energy_density(w) * volume};
    }

    // convert conserved vars into primvars
    HD inline Primitive primitive_of(const Conserved& u, double volume) {

        const double density  = u.mass / volume;
        const Vec    velocity = u.momentum / u.mass;
        const double pressure = (u.energy / volume - 0.5 * density * norm2(velocity)) / config::gamma_minus_one_inv;
        return Primitive{density, velocity, pressure};
    }

    /* ---- face frame ---- */

    // rotate velocity into face frame (x: normal, y/z: tangents)
    HD inline Primitive in_frame(const Primitive& w, const Frame& frame) {

        Primitive result = w;

        // normal velocity
        result.velocity[0] = dot(w.velocity, frame.normal);

        // tangential velocities
        for (int t = 0; t < config::dim - 1; t++)
            result.velocity[t + 1] = dot(w.velocity, frame.tangent[t]);

        return result;
    }

    // rotate flux back into box axes
    HD inline Flux out_of_frame(const Flux& f, const Frame& frame) {

        Flux result = f;

        // normal momentum
        result.momentum = f.momentum[0] * frame.normal;

        // tangential momentum
        for (int t = 0; t < config::dim - 1; t++)
            result.momentum += f.momentum[t + 1] * frame.tangent[t];

        return result;
    }

    // move gas state into frame that moves with frame_velocity
    HD inline Primitive in_moving_frame(const Primitive& w, const Vec& frame_velocity) {

        Primitive result = w;
        result.velocity  = w.velocity - frame_velocity;
        return result;
    }

    // move flux back from moving frame into rest frame
    HD inline Flux out_of_moving_frame(const Flux& f, const Vec& frame_velocity) {

        Flux result = f;

        // momentum: add mass flux * frame velocity
        result.momentum = f.momentum + f.mass * frame_velocity;

        // energy: add momentum flux * frame velocity + kinetic energy of mass flux
        result.energy = f.energy + dot(f.momentum, frame_velocity) + 0.5 * f.mass * norm2(frame_velocity);

        return result;
    }

    /* ---- floors ---- */

    // apply density and pressure floor (pressure floor from temp floor if set)
    HD inline Primitive with_floors(Primitive w, double lowest_specific_energy) {

        // density floor
        if (w.density < DENSITY_FLOOR) w.density = DENSITY_FLOOR;

        // pressure floor (from temp floor if set, else fixed)
        const double lowest_pressure = (lowest_specific_energy > 0.0)
                                           ? (config::adiabatic_index - 1.0) * w.density * lowest_specific_energy
                                           : PRESSURE_FLOOR;
        if (w.pressure < lowest_pressure) w.pressure = lowest_pressure;

        return w;
    }

    // apply temp floor (nearly empty cells are reset)
    HD inline Primitive with_temperature_floor(Primitive w, const Vec& velocity_before, double lowest_specific_energy) {

        if (w.density < EMPTY_CELL_DENSITY) { // nearly empty cell: reset to min density, old velocity, temp floor
            return Primitive{EMPTY_CELL_DENSITY,
                             velocity_before,
                             (config::adiabatic_index - 1.0) * EMPTY_CELL_DENSITY * lowest_specific_energy};
        } else { // else: raise pressure to temp floor
            const double lowest_pressure = (config::adiabatic_index - 1.0) * w.density * lowest_specific_energy;
            if (w.pressure < lowest_pressure) w.pressure = lowest_pressure;
            return w;
        }
    }

} // namespace gas
