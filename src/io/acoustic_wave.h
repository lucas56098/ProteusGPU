#pragma once

//  IO module: acoustic wave of ACOUSTIC_TEST, made in the code
//      - makes the same cells as ics/create_acoustic_wave.py (its defaults, jitter 0.05)
//      - puts copies of the wave side by side

#include "config/config.h"
#include "math/math.h"

#include <cmath>
#include <cstdint>

namespace io {

    constexpr double   WAVE_DENSITY        = 1.0;         // mean density
    constexpr double   WAVE_PRESSURE       = 3.0 / 5.0;   // mean pressure (sound speed 1 at gamma 5/3)
    constexpr double   WAVE_AMPLITUDE      = 1.0e-6;      // density amplitude / mean density
    constexpr double   WAVE_JITTER         = 0.05;        // max shift of a grid point (as fraction of a cell)
    constexpr uint64_t WAVE_SEED           = 424242;      // seed of the jitter
    constexpr long     MOST_CELLS_PER_SIDE = 1L << 20;    // max cells per side (so all rows fit a long)

    // stores a cell as in a file of initial conditions
    struct CellOfFile {
        Vec    position;
        double density;
        Vec    velocity;
        double energy; // total energy per volume
    };

    // get random number in [0, 1) from cell and axis (as per_particle_uniform of ics/common.py)
    inline double uniform_of_cell(uint64_t cell, int axis) {

        uint64_t state = cell + WAVE_SEED * 0x9E3779B97F4A7C15ull + (uint64_t)axis * 0xC2B2AE3D27D4EB4Full;
        state ^= state >> 30;
        state *= 0xBF58476D1CE4E5B9ull;
        state ^= state >> 27;
        state *= 0x94D049BB133111EBull;
        state ^= state >> 31;
        return (double)(state >> 11) * (1.0 / (double)(1ull << 53));
    }

    // make cell of a row (copies of the wave side by side)
    inline CellOfFile acoustic_wave_cell(long row, long cells_per_wave, long waves_per_side) {

        // copy and cell in the copy
        const long n             = cells_per_wave;
        const long cells_of_wave = (config::dim == 2) ? n * n : n * n * n;
        const long copy          = row / cells_of_wave;
        const long cell          = row % cells_of_wave;

        // grid position (same order as create_acoustic_wave.py)
        long column[3] = {0, 0, 0};
        if (config::dim == 2) {
            column[0] = cell % n;
            column[1] = cell / n;
        } else {
            column[0] = (cell / n) % n;
            column[1] = cell / (n * n);
            column[2] = cell % n;
        }

        // jittered position
        const double dx = 1.0 / (double)n;
        Vec          x;
        for (int d = 0; d < config::dim; d++) {
            x[d] = ((double)column[d] + 0.5) * dx;
            x[d] = x[d] + (2.0 * uniform_of_cell((uint64_t)cell, d) - 1.0) * (WAVE_JITTER * dx);
        }

        // wave of unit length along x: density, pressure, velocity, total energy
        const double gamma = config::adiabatic_index;
        const double sound = std::sqrt(gamma * WAVE_PRESSURE / WAVE_DENSITY);
        const double wave  = std::sin((2.0 * PI / 1.0) * x[0]);
        const double rho   = WAVE_DENSITY + WAVE_AMPLITUDE * wave;
        const double p     = WAVE_PRESSURE + sound * sound * WAVE_AMPLITUDE * wave;
        Vec          v{};
        v[0]            = (WAVE_AMPLITUDE / WAVE_DENSITY) * sound * wave;
        double v_square = 0.0;
        for (int d = 0; d < config::dim; d++)
            v_square = v_square + v[d] * v[d];
        const double energy = p / (gamma - 1.0) + 0.5 * rho * v_square;

        // shift copy to its place and scale it down (so each copy steps like one wave)
        const double k    = (double)waves_per_side;
        long         rest = copy;
        CellOfFile   result;
        for (int d = 0; d < config::dim; d++) {
            result.position[d] = (x[d] + (double)(rest % waves_per_side)) / k;
            result.velocity[d] = v[d] / k;
            rest /= waves_per_side;
        }
        result.density = rho;
        result.energy  = energy / (double)(waves_per_side * waves_per_side);
        return result;
    }

} // namespace io
