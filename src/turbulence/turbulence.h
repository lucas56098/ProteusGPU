#pragma once

// Driven turbulence, with the switch TURBULENCE: an acceleration of random Fourier modes in the periodic unit box,
// which an Ornstein-Uhlenbeck (OU) process moves in time, as in Biba & Nelson (2026), after Federrath et al. (2010).
//
// The modes are the wave vectors k = 2 pi n of whole numbers n with k_min <= |n| <= k_max, of spectral amplitude
//     A(n) = sqrt(max(0, 1 - 4 ((|n| - k_driv) / (k_max - k_min))^2)) (k_driv / |n|)^((dim - 1) / 2)   paraboloid,
//     A(n) = (k_min / |n|)^((dim - 1) / 2)                                    band (TURBULENCE_SPECTRUM_BAND),
// so the power of a shell, ~ |n|^(dim - 1) A^2, has the form of the spectrum. N is the number of wave vectors in the
// shell, as in Biba & Nelson (2026) and TurbGen, the same for both spectra; modes with A = 0 are left out of the sum.
// Each mode has a real and an imaginary part x of each component, and an OU step of length dt = T / steps_per_turnover
// takes
//     x <- f x + sigma sqrt(1 - f^2) P z,   f = exp(-dt / T),   P_ij = zeta delta_ij + (1 - 2 zeta) n_i n_j / |n|^2,
// with z a normal deviate per component and zeta the solenoidal weight (1 solenoidal, 0 compressive), from x = 0 at
// t = 0. The turnover time is T = 1 / (k_driv V) and sigma = sqrt((alpha_corr V)^3 / T) / N. The field is
//     a(x) = norm sum_m A_m (re_m cos(k_m . x) - im_m sin(k_m . x)) - <a>,
//     norm = 2 sqrt(3 / dim) sqrt(3) / sqrt(1 - 2 zeta + dim zeta^2),
// where <a> is the mass-weighted mean of the field over the gas at the start of the pattern: taking it off, the
// forcing gives the box no momentum but for the change of the density in the pattern. That rest is taken off at the
// end of every top step, every cell at the sync, as a boost to the bulk velocity the box had at the start.
// The pattern of time t is that of OU step s with s dt <= t < (s + 1) dt. The deviates are a hash of the seed, the
// step, the mode and the component, so every rank has the same pattern, and a restart replays the steps up to the
// pattern its snapshot kept. A snapshot at the start of a pattern keeps the one before, so the first steps after the
// restart take the new one as the run without the restart did.
//
// A top step ends at the start of each new pattern, and the pattern changes only at the start of a top step, so every
// step of a cell lies in one pattern and the kicks integrate the piecewise constant field in time exactly. Cells get
// a(x) over the source time of each half of their step; their thermal energy stays. Their steps are at most
// CFL_frac sqrt(r / |a|), r the radius of the cell.
//
// TURBULENCE_THERMAL_BALANCE holds the total thermal energy at its value at the start, with the same heating per
// mass in every cell (Biba & Nelson 2026). With global timesteps the difference is put in at the end of each step.
// With individual timesteps it is a heating rate over each top step: the rate per mass at which the other sources
// changed the thermal energy in the top step before, with the sign turned, plus the difference at its end per mass,
// divided by the length of the new top step. The difference goes in over the top step that follows, however long.
//
// The driving counts the energy it gives: the work, the kinetic energy the kicks add, and the heat of the thermal
// balance, in whole numbers of 2^-50 of M V^2 and of the thermal energy at the start, so that the counts do not depend
// on the order of the sums. With no other source, the total energy of the gas changes by exactly work + heat.
//
// TURBULENCE_AUTO_AMPLITUDE scales each component of the field towards the velocity dispersion V at every new
// pattern after T, once the OU process has ramped up from zero, as TurbGen's ampl_auto_adjust: g <- g e^(-dt / tau) +
// (1 - e^(-dt / tau)) g_new, with g_new = g (V / (v_turb sqrt(dim)))^1.5 and tau = sqrt(g_new / g) T, v_turb the
// dispersion of that component: its volume-weighted mean square about the bulk velocity of the box.

#include "device/device.h"
#include "gas/gas.h"
#include "timesteps/timesteps.h"

#include <cstdint>
#include <vector>

namespace turbulence {

    // [turbulence], in code units; wave numbers in units of 2 pi / L, L = 1
    struct Parameters {
        double velocity           = 0.0; // V: the velocity dispersion the driving aims at
        double alpha_corr         = 0.0; // the amplitude coefficient: energy input rate (alpha_corr V)^3 / L
        double sol_weight         = 0.5; // zeta in [0, 1]
        double k_min              = 1.0;
        double k_max              = 3.0;
        double k_driv             = 2.0; // sets T, and the peak of the paraboloid
        long   steps_per_turnover = 50; // OU steps per T
        long   random_seed        = 0;
    };

    // what a snapshot keeps for a restart
    struct State {
        long   pattern = 0; // the OU step of the pattern in use: at the start of a pattern still the one before
        Vec    amplitude{}; // the factor of each component: 1, or set by TURBULENCE_AUTO_AMPLITUDE
        Vec    mean{}; // the mass-weighted mean of the field, at its last new pattern
        Vec    bulk_velocity{}; // of the box at the start, which the boost at the end of a top step keeps
        double thermal_energy          = 0.0; // TURBULENCE_THERMAL_BALANCE: the total to hold
        double heating_rate            = 0.0; // per mass and time, over the top step (individual timesteps)
        double rate_of_others          = 0.0; // per mass and time, of the other sources in the last top step
        double leftover                = 0.0; // per mass, the difference at the end of the last top step
        double thermal_energy_at_start = 0.0; // the total at the start of the top step (individual timesteps)
        double work                    = 0.0; // the kinetic energy the field gave the gas since the start
        double heat                    = 0.0; // the thermal energy TURBULENCE_THERMAL_BALANCE gave it since the start
        int    work_exponent           = 0; // work and heat are counted in whole numbers of 2^exponent
        int    heat_exponent           = 0;
        // the parameters of the run, of which a restart has to keep all but alpha_corr: they give the OU process
        Parameters parameters{};
    };

    // one mode: the whole numbers n of k = 2 pi n, and the field along cos(k . x) and along sin(k . x)
    struct Mode {
        Vec n;
        Vec along_cos;
        Vec along_sin;
    };

    // the field as kernels read it
    struct Pattern {
        const Mode* modes   = nullptr;
        int         n_modes = 0;
        Vec         mean{};
    };

    // the sum over the modes at a position, without the mean taken off
    HD inline Vec field_of_modes(const Pattern& pattern, const Vec& position) {
        Vec a{};
        for (int m = 0; m < pattern.n_modes; m++) {
            const Mode& mode = pattern.modes[m];
            double      sine, cosine;
            sin_cos_of_turns(dot(mode.n, position), sine, cosine);
            a += cosine * mode.along_cos + sine * mode.along_sin;
        }
        return a;
    }

    HD inline Vec acceleration(const Pattern& pattern, const Vec& position) {
        return field_of_modes(pattern, position) - pattern.mean;
    }

    // a normal deviate of unit variance, a hash of its seed, OU step and index; the same on every rank and machine
    double normal_deviate(uint64_t seed, uint64_t step, uint64_t index);

    // the shortest top step, in OU steps, whose change by the other sources gives their rate: over a shorter one (e.g.
    // a sliver left before time_end) that change is rounding noise, which divided by the length gives a wrong rate
    constexpr double SHORTEST_TOP_STEP_FOR_RATE = 1e-3;

    // the rate per mass and time at which the other sources changed the thermal energy by by_others over a top step,
    // or rate_before when the top step is too short to give it
    inline double rate_of_others_over(double by_others,
                                      double mass,
                                      double top_step_length,
                                      double ou_step_length,
                                      double rate_before) {
        if (top_step_length < SHORTEST_TOP_STEP_FOR_RATE * ou_step_length) return rate_before;
        return by_others / (mass * top_step_length);
    }

    // the modes and their OU process, on the CPU of every rank
    class Driving {
      public:
        // the modes of the parameters, their OU process at step 0; stops the run if there is no mode
        void set_up(const Parameters& parameters);

        // the OU process at step, from the one it is at, or from step 0 if that is later
        void advance_to(long step);

        long step() const { return at_step; }
        // the OU step s whose pattern holds at time, time_of_step(s) <= time < time_of_step(s + 1), exactly
        long step_of(double time) const;
        double time_of_step(long step) const { return (double)step * step_length; }
        double turnover_time() const { return turnover; }
        double length_of_a_step() const { return step_length; }
        double sigma() const { return deviation; }
        double normalisation() const { return norm; }
        int n_modes() const { return (int)wave.size(); }
        int n_in_shell() const { return in_shell; } // N, with the modes of A = 0

        // the share of the power of the projection along k: (1 - zeta)^2 / (1 - 2 zeta + dim zeta^2)
        double compressive_share() const;

        // the modes with their field, each component times amplitude[d]
        std::vector<Mode> modes(const Vec& amplitude) const;

        // the OU process: real part of component d of mode m at 2 (dim m + d), the imaginary part after it
        const std::vector<double>& process() const { return ou; }
        const std::vector<Vec>& wave_numbers() const { return wave; }
        const std::vector<double>& spectral_amplitudes() const { return spectral; }

      private:
        Parameters          parameters;
        std::vector<Vec>    wave; // n of each mode
        std::vector<double> spectral; // A of each mode
        std::vector<double> ou;
        int                 in_shell    = 0;
        long                at_step     = 0;
        double              turnover    = 0.0;
        double              step_length = 0.0;
        double              deviation   = 0.0;
        double              norm        = 0.0;
    };

    class Turbulence {
      public:
        // the modes, and with from_snapshot the state and the pattern the snapshot kept, else the pattern of time and
        // the state of the start, from the cells: their total thermal energy for TURBULENCE_THERMAL_BALANCE; logs it;
        // collective
        void set_up(const Parameters&             parameters,
                    double                        time,
                    bool                          from_snapshot,
                    const State&                  kept,
                    const Vec*                    position,
                    const gas::PrimitivePointers& state,
                    const mesh::MeshPointers&     mesh);

        // the start of the next pattern after time, where a top step has to end; infinite without TURBULENCE
        double end_of_pattern(double time) const;

        // the pattern of time, at the start of the steps, before the CFL steps and the sources; a new one only where a
        // top step begins, every cell at the sync. On a new pattern, first the amplitude (TURBULENCE_AUTO_AMPLITUDE)
        // from the velocities, then the mean of the field from the masses of the cells; collective
        void update(double                        time,
                    const Vec*                    position,
                    const gas::PrimitivePointers& state,
                    const mesh::MeshPointers&     mesh);

        // at the start of a top step of this length, once its length is known: the heating rate over it
        // (TURBULENCE_THERMAL_BALANCE and individual timesteps)
        void begin_top_step(double top_step_length);

        // the CFL steps of the list at most CFL_frac sqrt(r / |a|)
        void shorten_cfl_steps(const mesh::CellList&     list,
                               const Vec*                position,
                               const mesh::MeshPointers& mesh,
                               double                    cfl_fraction,
                               double*                   cfl_step) const;

        // the velocities of the active cells get the field over their time of this half; with
        // TURBULENCE_THERMAL_BALANCE and individual timesteps they also get the heating, down to the lowest specific
        // energy. Counts the kinetic and thermal energy they got on this rank
        void apply_half(const timesteps::SourceTimes& time,
                        const mesh::CellList&         active,
                        const Vec*                    position,
                        const double*                 volume,
                        const gas::PrimitivePointers& state,
                        double                        lowest_specific_energy);

        // at the end of a top step, every cell at the sync: the boost by the bulk velocity, the thermal balance, the
        // energy given over all ranks into work and heat, and the log of the turbulence; collective
        void end_top_step(double                        top_step_length,
                          const gas::PrimitivePointers& state,
                          const mesh::MeshPointers&     mesh,
                          double                        lowest_specific_energy);

        State kept() const { return now; }
        Pattern pattern() const { return Pattern{modes.data(), (int)modes.size(), now.mean}; }

      private:
        Driving             driving;
        Parameters          parameters;
        device::Array<Mode> modes{"turbulence: modes", 0};
        State               now;

        // the energy given to each cell in a kernel, kinetic and thermal; and that given on this rank in this top
        // step, in whole numbers of 2^work_exponent and 2^heat_exponent
        device::Array<double> energy_given{"turbulence: energy given", 0};
        long long             work_here = 0;
        long long             heat_here = 0;

        void adjust_amplitude(double time, const gas::PrimitivePointers& state, const mesh::MeshPointers& mesh);
        void take_new_pattern(const Vec* position, const gas::PrimitivePointers& state, const mesh::MeshPointers& mesh);
    };

} // namespace turbulence
