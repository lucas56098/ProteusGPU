#pragma once

//  Astro module: radiative cooling
//      - reads the cooling table (rate per n_H^2, a power law between its rows)
//      - cools gas exactly over a step (Townsend 2009), down to a temperature floor

#include "astro/gas_of_cell.h"
#include "astro/parameters.h"
#include "device/device.h"

#include <cmath>
#include <string>

namespace astro {

    /* ---- table ---- */

    // stores cooling table (rows by rising temperature)
    struct CoolingTable {
        int                   n_rows = 0;
        device::Array<double> temperature{"astro: temperatures of the cooling table", 0};
        device::Array<double> rate{"astro: cooling rates of the table", 0};
        device::Array<double> slope{"astro: power law slopes between the rows", 0};
        device::Array<double> scaled_time{"astro: scaled cooling times of the rows", 0}; // Y: from hottest row
    };

    // stores cooling table and constants (for kernels)
    struct Cooling {
        int           n_rows = 0;
        const double* temperature;
        const double* rate;
        const double* slope;
        const double* scaled_time;
        double        hottest_temperature;
        double        hottest_rate;
        double        temperature_floor;
        double        kelvin_per_specific_energy;
        double        scaled_time_per_density_and_time; // change of Y per density and time
    };

    // read cooling table (rows of log10 T, log10 Lambda_N, log10 Lambda_hd per n_H^2, at least 2)
    void read_cooling_table(const std::string& path, CoolingTable& table);

    // make cooling for kernels from parameters and table
    inline Cooling cooling_of(const Parameters& parameters, const CodeUnits& units, const CoolingTable& table) {

        // table
        Cooling cooling;
        cooling.n_rows      = table.n_rows;
        cooling.temperature = table.temperature.data();
        cooling.rate        = table.rate.data();
        cooling.slope       = table.slope.data();
        cooling.scaled_time = table.scaled_time.data();

        // hottest row, floor and units
        cooling.hottest_temperature        = table.temperature[cooling.n_rows - 1];
        cooling.hottest_rate               = table.rate[cooling.n_rows - 1];
        cooling.temperature_floor          = parameters.temperature_floor_in_k;
        cooling.kelvin_per_specific_energy = units.kelvin_per_specific_energy;

        // change of Y per density and time (loss rate n_H^2 Lambda)
        cooling.scaled_time_per_density_and_time =
            (cooling.hottest_rate / cooling.hottest_temperature) * (config::adiabatic_index - 1.0) *
            MEAN_MOLECULAR_WEIGHT * HYDROGEN_MASS_FRACTION * HYDROGEN_MASS_FRACTION * units.density_in_g_per_cm3 *
            units.time_in_s / (BOLTZMANN_CONSTANT * PROTON_MASS);
        return cooling;
    }

    /* ---- scaled cooling time Y ---- */

    // find row below temperature (first or last interval if outside table)
    HD inline int row_below(double T, const Cooling& c) {

        for (int k = 0; k < c.n_rows - 1; k++) {
            if (T < c.temperature[k + 1]) return k;
        }
        return c.n_rows - 2;
    }

    // calc Y from row k up to temperature (integral of power law)
    HD inline double scaled_time_above_row(double T, int k, const Cooling& c) {

        const double a      = c.slope[k];
        const double ratio  = T / c.temperature[k];
        const double factor = (c.hottest_rate / c.hottest_temperature) * c.temperature[k] / c.rate[k];

        // integral (logarithm for slope 1)
        return (fabs(1.0 - a) > 1e-6) ? factor / (1.0 - a) * (power(ratio, 1.0 - a) - 1.0)
                                      : factor * natural_log(ratio);
    }

    // calc Y of temperature
    HD inline double scaled_time_of(double T, const Cooling& c) {

        const int k = row_below(T, c);
        return c.scaled_time[k] - scaled_time_above_row(T, k, c);
    }

    // calc temperature of Y (coolest row if beyond it)
    HD inline double temperature_of_scaled_time(double Y, const Cooling& c) {

        // beyond coolest row: its temperature
        if (Y >= c.scaled_time[0]) return c.temperature[0];

        // find row of Y
        int k = c.n_rows - 2;
        for (int j = 0; j < c.n_rows - 1; j++) {
            if (Y >= c.scaled_time[j + 1]) {
                k = j;
                break;
            }
        }

        // invert integral (exponential for slope 1)
        const double a = c.slope[k];
        const double x =
            (c.scaled_time[k] - Y) * (c.hottest_temperature * c.rate[k]) / (c.hottest_rate * c.temperature[k]);
        const double ratio = (fabs(1.0 - a) > 1e-6) ? power(1.0 + (1.0 - a) * x, 1.0 / (1.0 - a)) : exponential(x);
        return c.temperature[k] * ratio;
    }

    /* ---- cooling ---- */

    // cool gas over time (gas at or below temperature floor or coolest row stays)
    HD inline void cool(const Cooling& c, double time, CellGas& gas) {

        // return if no internal energy
        const double internal = internal_energy(gas);
        if (internal <= 0.0) return;

        // return if at or below temperature floor or coolest row (no cooling below the table)
        const double T = c.kelvin_per_specific_energy * (internal / gas.density);
        if (T <= c.temperature_floor || T <= c.temperature[0]) return;

        // step in Y over time, then back to temperature (at least floor)
        double T_new = temperature_of_scaled_time(
            scaled_time_of(T, c) + c.scaled_time_per_density_and_time * gas.density * time, c);
        if (T_new < c.temperature_floor) T_new = c.temperature_floor;

        // change energy by change of temperature
        gas.energy += gas.density * (T_new - T) / c.kelvin_per_specific_energy;
    }

} // namespace astro
