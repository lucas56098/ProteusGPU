// implements the driven turbulence (turbulence.h)

#include "turbulence/turbulence.h"

#include "logging/logging.h"
#include "mpi/mpi.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace turbulence {

    namespace {

        // modes of a spectral amplitude below this share of the largest are left out, and |n| counts as in
        // [k_min, k_max] up to this
        constexpr double SMALLEST_AMPLITUDE = 1e-9;
        constexpr double WAVE_NUMBER_SLACK  = 1e-9;
        // the auto amplitude starts after this many turnover times: the OU process starts from zero, and an earlier
        // start sees the driving still ramping up, which winds the amplitude up to twice the velocity it aims at
        constexpr double AUTO_AMPLITUDE_START = 1.0;

        // the sums below resolve each value to this many bits below the largest one of its kind, as astro does, or
        // fewer where the number of cells needs them
        constexpr int BITS_BELOW_THE_LARGEST_VALUE = 34;

        // N sums of the cells, and their values as whole numbers of 2^exponent
        template <int N> struct Sums {
            double of[N];
        };
        template <int N> struct WholeSums {
            long long of[N];
        };
        template <int N> struct Exponents {
            int of[N];
        };
        template <int N> struct AddWholeSums {
            HD WholeSums<N> operator()(WholeSums<N> a, const WholeSums<N>& b) const {
                for (int k = 0; k < N; k++)
                    a.of[k] += b.of[k];
                return a;
            }
        };
        template <int N> struct LargerSums {
            HD Sums<N> operator()(Sums<N> a, const Sums<N>& b) const {
                for (int k = 0; k < N; k++)
                    a.of[k] = fmax(a.of[k], b.of[k]);
                return a;
            }
        };
        template <int N, typename ValueFunction> struct LargestOfCell {
            ValueFunction value_of_cell;
            HD            Sums<N> operator()(long i) const {
                Sums<N> values = value_of_cell(i);
                for (int k = 0; k < N; k++)
                    values.of[k] = fabs(values.of[k]);
                return values;
            }
        };
        template <int N, typename ValueFunction> struct WholeOfCell {
            ValueFunction value_of_cell;
            Exponents<N>  exponent;
            HD            WholeSums<N> operator()(long i) const {
                const Sums<N> values = value_of_cell(i);
                WholeSums<N>  whole;
                for (int k = 0; k < N; k++)
                    whole.of[k] = (long long)floor(ldexp(values.of[k], -exponent.of[k]) + 0.5);
                return whole;
            }
        };

        // N sums of the cells over all ranks. They are sums of whole numbers, which do not depend on their order, so
        // they are the same on any number of ranks and threads; collective
        template <int N, typename ValueFunction> Sums<N> sum_over_cells(int n_cells, ValueFunction value_of_cell) {
            Sums<N> largest =
                device::reduce(n_cells, Sums<N>{}, LargestOfCell<N, ValueFunction>{value_of_cell}, LargerSums<N>{});
            mpi::max_over_ranks(largest.of, N);
            // each value is below 2^(bits + 1), so the sum of every cell stays below 2^62
            const long long n_all = mpi::sum_over_ranks((long long)n_cells);
            const int bits = std::min(BITS_BELOW_THE_LARGEST_VALUE, 61 - std::ilogb((double)std::max(n_all, 1LL)) - 1);
            Exponents<N> exponent;
            for (int k = 0; k < N; k++)
                exponent.of[k] = (largest.of[k] > 0.0) ? std::ilogb(largest.of[k]) - bits : 0;
            WholeSums<N> whole = device::reduce(
                n_cells, WholeSums<N>{}, WholeOfCell<N, ValueFunction>{value_of_cell, exponent}, AddWholeSums<N>{});
            mpi::sum_over_ranks(whole.of, N);
            Sums<N> sums;
            for (int k = 0; k < N; k++)
                sums.of[k] = std::ldexp((double)whole.of[k], exponent.of[k]);
            return sums;
        }

        // splitmix64: a bijection of 64 bits with a good spread
        uint64_t mixed(uint64_t z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }

        // for the auto amplitude: volume, mass, momentum, and the volume-weighted velocity components and their
        // squares, relative to a velocity close to the bulk velocity, so that the squares keep their digits
        Sums<2 + 3 * config::dim> velocity_sums(const gas::PrimitivePointers& state,
                                                const mesh::MeshPointers&     mesh,
                                                const Vec&                    relative_to) {
            constexpr int D      = config::dim;
            const double* volume = mesh.volume;
            return sum_over_cells<2 + 3 * D>(mesh.n_cells, [=] HD(long i) {
                const gas::Primitive w = gas::load(state, (int)i);
                const double         V = volume[i];
                const double         m = w.density * V;
                Sums<2 + 3 * D>      s{};
                s.of[0] = V;
                s.of[1] = m;
                for (int d = 0; d < D; d++) {
                    const double v      = w.velocity[d] - relative_to[d];
                    s.of[2 + d]         = m * v;
                    s.of[2 + D + d]     = V * v;
                    s.of[2 + 2 * D + d] = V * v * v;
                }
                return s;
            });
        }

        // for the mean of a pattern: mass, and the mass-weighted |a|^2 and a of the field of its modes
        Sums<2 + config::dim> field_sums(const Pattern&                without_mean,
                                         const Vec*                    position,
                                         const gas::PrimitivePointers& state,
                                         const mesh::MeshPointers&     mesh) {
            constexpr int D      = config::dim;
            const double* volume = mesh.volume;
            return sum_over_cells<2 + D>(mesh.n_cells, [=] HD(long i) {
                const double m = state.density[i] * volume[i];
                const Vec    a = field_of_modes(without_mean, position[i]);
                Sums<2 + D>  s{};
                s.of[0] = m;
                s.of[1] = m * norm2(a);
                for (int d = 0; d < D; d++)
                    s.of[2 + d] = m * a[d];
                return s;
            });
        }

        HD inline double specific_energy_of(const gas::Primitive& w) {
            return w.pressure * config::gamma_minus_one_inv / w.density;
        }
        HD inline double pressure_of_specific_energy(double density, double specific_energy) {
            return density * specific_energy / config::gamma_minus_one_inv;
        }

        // the energy given by the driving is counted in whole numbers of 2^exponent, this many bits below its scale
        constexpr int BITS_BELOW_THE_ENERGY_SCALE = 50;

        int exponent_of_scale(double scale) {
            return (scale > 0.0) ? std::ilogb(scale) - BITS_BELOW_THE_ENERGY_SCALE : 0;
        }

        // the sum of values[2 i] and of values[2 i + 1] over i < n, in whole numbers of 2^exponent each, on this rank;
        // sums of whole numbers do not depend on their order
        WholeSums<2> whole_sums_of_pairs(long n, const double* values, int exponent_first, int exponent_second) {
            const auto pair = [=] HD(long i) { return Sums<2>{{values[2 * i], values[2 * i + 1]}}; };
            return device::reduce(n,
                                  WholeSums<2>{},
                                  WholeOfCell<2, decltype(pair)>{pair, Exponents<2>{{exponent_first, exponent_second}}},
                                  AddWholeSums<2>{});
        }

        const char* name_of_spectrum() {
            return config::turbulence_spectrum_band ? "band" : "paraboloid";
        }

    } // namespace

    // Box-Muller of two uniform deviates, the first in (0, 1] so that its logarithm is finite
    double normal_deviate(uint64_t seed, uint64_t step, uint64_t index) {
        const uint64_t   first   = mixed(mixed(mixed(seed) ^ step) ^ index);
        const uint64_t   second  = mixed(first);
        constexpr double TO_UNIT = 1.0 / 9007199254740992.0; // 2^-53
        const double     u1      = (double)((first >> 11) + 1) * TO_UNIT;
        const double     u2      = (double)(second >> 11) * TO_UNIT;
        double           sine, cosine;
        sin_cos_of_turns(u2, sine, cosine);
        return sqrt(-2.0 * natural_log(u1)) * cosine;
    }

    // ==========================================================
    // Driving: the modes and the OU process
    // ==========================================================

    void Driving::set_up(const Parameters& parameters) {
        this->parameters = parameters;
        wave.clear();
        spectral.clear();

        const Parameters& p        = parameters;
        const int         n_most   = (int)floor(p.k_max + WAVE_NUMBER_SLACK);
        const double      exponent = 0.5 * (config::dim - 1);
        int               n[3]     = {0, 0, 0};
        in_shell                   = 0;
        const int n_last_z         = (config::dim == 3) ? n_most : 0;
        for (n[0] = -n_most; n[0] <= n_most; n[0]++) {
            for (n[1] = -n_most; n[1] <= n_most; n[1]++) {
                for (n[2] = -n_last_z; n[2] <= n_last_z; n[2]++) {
                    Vec whole{};
                    for (int d = 0; d < config::dim; d++)
                        whole[d] = n[d];
                    const double length = sqrt(norm2(whole));
                    if (length == 0.0) continue; // the mean, which no field of this form has
                    if (length < p.k_min - WAVE_NUMBER_SLACK || length > p.k_max + WAVE_NUMBER_SLACK) continue;
                    in_shell++;
                    double amplitude;
                    if constexpr (config::turbulence_spectrum_band) {
                        amplitude = power(p.k_min / length, exponent);
                    } else {
                        const double from_peak = (length - p.k_driv) / (p.k_max - p.k_min);
                        amplitude =
                            sqrt(std::max(0.0, 1.0 - 4.0 * from_peak * from_peak)) * power(p.k_driv / length, exponent);
                    }
                    wave.push_back(whole);
                    spectral.push_back(amplitude);
                }
            }
        }
        // the modes of a spectral amplitude below SMALLEST_AMPLITUDE of the largest are left out of the sum
        const double largest = spectral.empty() ? 0.0 : *std::max_element(spectral.begin(), spectral.end());
        size_t       kept    = 0;
        for (size_t m = 0; m < wave.size(); m++) {
            if (!(spectral[m] >= SMALLEST_AMPLITUDE * largest) || !(largest > 0.0)) continue;
            wave[kept]     = wave[m];
            spectral[kept] = spectral[m];
            kept++;
        }
        wave.resize(kept);
        spectral.resize(kept);
        if (wave.empty()) {
            logging::stop_run(
                "TURBULENCE: no Fourier mode with %g <= |k| L / 2 pi <= %g and a spectral amplitude", p.k_min, p.k_max);
        }

        const double zeta = p.sol_weight;
        turnover          = 1.0 / (p.k_driv * p.velocity);
        step_length       = turnover / (double)p.steps_per_turnover;
        const double rate = p.alpha_corr * p.velocity;
        deviation         = sqrt(rate * rate * rate / turnover) / (double)in_shell;
        norm = 2.0 * sqrt(3.0 / config::dim) * sqrt(3.0) / sqrt(1.0 - 2.0 * zeta + config::dim * zeta * zeta);
        ou.assign(2 * config::dim * wave.size(), 0.0);
        at_step = 0;
    }

    // the quotient can round across a whole number; the products decide
    long Driving::step_of(double time) const {
        long step = (long)floor(time / step_length);
        if (time_of_step(step + 1) <= time)
            step++;
        else if (time_of_step(step) > time)
            step--;
        return step;
    }

    double Driving::compressive_share() const {
        const double zeta = parameters.sol_weight;
        return (1.0 - zeta) * (1.0 - zeta) / (1.0 - 2.0 * zeta + config::dim * zeta * zeta);
    }

    void Driving::advance_to(long step) {
        if (step < at_step) {
            ou.assign(ou.size(), 0.0);
            at_step = 0;
        }
        const double   zeta    = parameters.sol_weight;
        const double   damping = exponential(-step_length / turnover);
        const double   kick    = deviation * sqrt(1.0 - damping * damping);
        const uint64_t seed    = (uint64_t)parameters.random_seed;
        for (; at_step < step; at_step++) {
            const uint64_t this_step = (uint64_t)(at_step + 1);
            for (size_t m = 0; m < wave.size(); m++) {
                const Vec&   n  = wave[m];
                const double n2 = norm2(n);
                for (int part = 0; part < 2; part++) {
                    Vec z{};
                    for (int d = 0; d < config::dim; d++)
                        z[d] = normal_deviate(seed, this_step, (2 * m + part) * config::dim + d);
                    const double along_n = dot(n, z) / n2;
                    for (int d = 0; d < config::dim; d++) {
                        const double projected = zeta * z[d] + (1.0 - 2.0 * zeta) * n[d] * along_n;
                        double&      x         = ou[2 * (config::dim * m + d) + part];
                        x                      = damping * x + kick * projected;
                    }
                }
            }
        }
    }

    // a = norm A (re cos(k . x) - im sin(k . x)) per mode
    std::vector<Mode> Driving::modes(const Vec& amplitude) const {
        std::vector<Mode> result(wave.size());
        for (size_t m = 0; m < wave.size(); m++) {
            Mode&        mode   = result[m];
            const double factor = norm * spectral[m];
            mode.n              = wave[m];
            for (int d = 0; d < config::dim; d++) {
                mode.along_cos[d] = amplitude[d] * factor * ou[2 * (config::dim * m + d)];
                mode.along_sin[d] = -amplitude[d] * factor * ou[2 * (config::dim * m + d) + 1];
            }
        }
        return result;
    }

    // ==========================================================
    // Turbulence: the field on the cells
    // ==========================================================

    void Turbulence::set_up(const Parameters&             parameters,
                            double                        time,
                            bool                          from_snapshot,
                            const State&                  kept,
                            const Vec*                    position,
                            const gas::PrimitivePointers& state,
                            const mesh::MeshPointers&     mesh) {
        if constexpr (!config::turbulence) return;
        this->parameters = parameters;
        driving.set_up(parameters);
        modes = device::Array<Mode>("turbulence: modes", driving.n_modes());

        if (from_snapshot) {
            // the kept pattern with its kept amplitude and mean, as the run without the restart had them, of the same
            // OU process
            const Parameters& was = kept.parameters;
            if (was.velocity != parameters.velocity || was.sol_weight != parameters.sol_weight ||
                was.k_min != parameters.k_min || was.k_max != parameters.k_max || was.k_driv != parameters.k_driv ||
                was.steps_per_turnover != parameters.steps_per_turnover || was.random_seed != parameters.random_seed) {
                logging::stop_run(
                    "TURBULENCE: the snapshot comes from a run of another driving: velocity %g, sol_weight "
                    "%g, k %g to %g, k_driv %g, steps_per_turnover %ld, random_seed %ld; only alpha_corr "
                    "can change on a restart",
                    was.velocity,
                    was.sol_weight,
                    was.k_min,
                    was.k_max,
                    was.k_driv,
                    was.steps_per_turnover,
                    was.random_seed);
            }
            now = kept;
            driving.advance_to(now.pattern);
            const std::vector<Mode> of_now = driving.modes(now.amplitude);
            std::copy(of_now.begin(), of_now.end(), modes.data());
        } else {
            now = State{};
            for (int d = 0; d < config::dim; d++)
                now.amplitude[d] = 1.0;
            constexpr int     D      = config::dim;
            const double*     volume = mesh.volume;
            const Sums<2 + D> sums   = sum_over_cells<2 + D>(mesh.n_cells, [=] HD(long i) {
                const gas::Primitive w = gas::load(state, (int)i);
                Sums<2 + D>          s{};
                s.of[0] = w.density * volume[i];
                s.of[1] = w.pressure * config::gamma_minus_one_inv * volume[i];
                for (int d = 0; d < D; d++)
                    s.of[2 + d] = s.of[0] * w.velocity[d];
                return s;
            });
            for (int d = 0; d < D; d++)
                now.bulk_velocity[d] = sums.of[2 + d] / sums.of[0];
            if constexpr (config::turbulence_thermal_balance) {
                now.thermal_energy          = sums.of[1];
                now.thermal_energy_at_start = sums.of[1];
            }
            now.work_exponent = exponent_of_scale(sums.of[0] * parameters.velocity * parameters.velocity);
            now.heat_exponent = exponent_of_scale(
                (sums.of[1] > 0.0) ? sums.of[1] : sums.of[0] * parameters.velocity * parameters.velocity);
            driving.advance_to(driving.step_of(time));
            take_new_pattern(position, state, mesh);
        }
        now.parameters = parameters;

        logging::print(
            "TURBULENCE: %d modes of a %s spectrum, of %d in the shell %g <= |k| L / 2 pi <= %g, k_driv = %g",
            driving.n_modes(),
            name_of_spectrum(),
            driving.n_in_shell(),
            parameters.k_min,
            parameters.k_max,
            parameters.k_driv);
        logging::print(
            "TURBULENCE: V = %g, T = %g, OU step T / %ld = %g, sigma = %g (alpha_corr = %g), sol_weight = %g "
            "(compressive share %g)",
            parameters.velocity,
            driving.turnover_time(),
            parameters.steps_per_turnover,
            driving.length_of_a_step(),
            driving.sigma(),
            parameters.alpha_corr,
            parameters.sol_weight,
            driving.compressive_share());
        if (from_snapshot) logging::print("TURBULENCE: replayed the OU process to pattern %ld", driving.step());
        if constexpr (config::turbulence_thermal_balance)
            logging::print("TURBULENCE: thermal balance holds the thermal energy at %g", now.thermal_energy);
    }

    double Turbulence::end_of_pattern(double time) const {
        if constexpr (!config::turbulence) return std::numeric_limits<double>::infinity();
        return driving.time_of_step(driving.step_of(time) + 1);
    }

    void Turbulence::update(double                        time,
                            const Vec*                    position,
                            const gas::PrimitivePointers& state,
                            const mesh::MeshPointers&     mesh) {
        if constexpr (!config::turbulence) return;
        const long step = driving.step_of(time);
        if (step <= driving.step()) return;
        if constexpr (config::turbulence_auto_amplitude) {
            if (time > AUTO_AMPLITUDE_START * driving.turnover_time()) adjust_amplitude(time, state, mesh);
        }
        driving.advance_to(step);
        take_new_pattern(position, state, mesh);
    }

    // the dispersion of each component: the volume-weighted mean square about the bulk velocity (mass-weighted), the
    // same in any frame: <(v - u)^2>_V = <v^2>_V - 2 u <v>_V + u^2, all relative to the bulk velocity of the start
    void Turbulence::adjust_amplitude(double                        time,
                                      const gas::PrimitivePointers& state,
                                      const mesh::MeshPointers&     mesh) {
        constexpr int         D    = config::dim;
        const Sums<2 + 3 * D> sums = velocity_sums(state, mesh, now.bulk_velocity);
        const double          T    = driving.turnover_time();
        const double          step = driving.length_of_a_step();
        for (int d = 0; d < D; d++) {
            const double bulk        = sums.of[2 + d] / sums.of[1];
            const double mean        = sums.of[2 + D + d] / sums.of[0];
            const double mean_square = sums.of[2 + 2 * D + d] / sums.of[0];
            const double dispersion  = sqrt(std::max(0.0, mean_square - 2.0 * bulk * mean + bulk * bulk));
            if (!(dispersion > 0.0)) continue;
            const double g         = now.amplitude[d];
            const double target    = g * power(parameters.velocity / (dispersion * sqrt((double)D)), 1.5);
            const double timescale = sqrt(target / g) * T;
            const double damping   = exponential(-step / timescale);
            now.amplitude[d]       = g * damping + (1.0 - damping) * target;
        }
        if constexpr (config::dim == 2) {
            logging::print("TURBULENCE: auto amplitude at t = %g: %g %g", time, now.amplitude[0], now.amplitude[1]);
        } else {
            logging::print("TURBULENCE: auto amplitude at t = %g: %g %g %g",
                           time,
                           now.amplitude[0],
                           now.amplitude[1],
                           now.amplitude[2]);
        }
    }

    // the coefficients of the OU step, then the mass-weighted mean of their field
    void Turbulence::take_new_pattern(const Vec*                    position,
                                      const gas::PrimitivePointers& state,
                                      const mesh::MeshPointers&     mesh) {
        constexpr int D                = config::dim;
        now.pattern                    = driving.step();
        const std::vector<Mode> of_now = driving.modes(now.amplitude);
        std::copy(of_now.begin(), of_now.end(), modes.data());

        Pattern without_mean   = pattern();
        without_mean.mean      = Vec{};
        const Sums<2 + D> sums = field_sums(without_mean, position, state, mesh);
        for (int d = 0; d < D; d++)
            now.mean[d] = sums.of[2 + d] / sums.of[0];
        const double rms = sqrt(sums.of[1] / sums.of[0]);
        logging::print("TURBULENCE: pattern %ld (t / T = %.3f), rms acceleration %g, mean taken off %g of it",
                       driving.step(),
                       (double)driving.step() * driving.length_of_a_step() / driving.turnover_time(),
                       rms,
                       (rms > 0.0) ? sqrt(norm2(now.mean)) / rms : 0.0);
    }

    void Turbulence::shorten_cfl_steps(const mesh::CellList&     list,
                                       const Vec*                position,
                                       const mesh::MeshPointers& mesh,
                                       double                    cfl_fraction,
                                       double*                   cfl_step) const {
        if constexpr (!config::turbulence) return;
        const Pattern field  = pattern();
        const double* volume = mesh.volume;
        device::parallel_for(list.n, [=] HD(long i) {
            const int    cell     = list[(int)i];
            const double strength = sqrt(norm2(acceleration(field, position[cell])));
            if (strength > 0.0)
                cfl_step[cell] = fmin(cfl_step[cell], cfl_fraction * sqrt(radius_of_ball(volume[cell]) / strength));
        });
    }

    // the energy each cell gets goes to energy_given, kinetic then thermal, and from there to the counts of this rank
    void Turbulence::apply_half(const timesteps::SourceTimes& time,
                                const mesh::CellList&         active,
                                const Vec*                    position,
                                const double*                 volume,
                                const gas::PrimitivePointers& state,
                                double                        lowest_specific_energy) {
        if constexpr (!config::turbulence) return;
        energy_given.grow_to_at_least(2 * (long)active.n);
        const Pattern field   = pattern();
        const double  heating = now.heating_rate;
        double*       given   = energy_given.data();
        device::parallel_for(active.n, [=] HD(long i) {
            const int      cell   = active[(int)i];
            const double   rate   = heating;
            const double   lowest = lowest_specific_energy;
            gas::Primitive w      = gas::load(state, cell);
            const double   m      = w.density * volume[cell];
            const double   v2     = norm2(w.velocity);
            const double   u      = specific_energy_of(w);
            w.velocity += time[cell] * acceleration(field, position[cell]);
            double heated = 0.0;
            if constexpr (config::turbulence_thermal_balance && config::individual_timesteps) {
                const double u_new = fmax(u + rate * time[cell], lowest);
                w.pressure         = pressure_of_specific_energy(w.density, u_new);
                heated             = m * (u_new - u);
            }
            given[2 * i]     = 0.5 * m * (norm2(w.velocity) - v2);
            given[2 * i + 1] = heated;
            gas::store(state, cell, w);
        });
        const WholeSums<2> whole = whole_sums_of_pairs(active.n, given, now.work_exponent, now.heat_exponent);
        work_here += whole.of[0];
        heat_here += whole.of[1];
    }

    void Turbulence::begin_top_step(double top_step_length) {
        if constexpr (!config::turbulence_thermal_balance || !config::individual_timesteps) return;
        now.heating_rate = now.leftover / top_step_length - now.rate_of_others;
    }

    void Turbulence::end_top_step(double                        top_step_length,
                                  const gas::PrimitivePointers& state,
                                  const mesh::MeshPointers&     mesh,
                                  double                        lowest_specific_energy) {
        if constexpr (!config::turbulence) return;
        constexpr int D      = config::dim;
        const double* volume = mesh.volume;
        const Vec     start  = now.bulk_velocity;
        const auto    sums   = sum_over_cells<4 + D>(mesh.n_cells, [=] HD(long i) {
            const gas::Primitive w  = gas::load(state, (int)i);
            const double         m  = w.density * volume[i];
            const double         v2 = norm2(w.velocity - start);
            const double         c  = gas::sound_speed(w);
            const double         c2 = c * c;
            Sums<4 + D>          s{};
            s.of[0] = m;
            s.of[1] = m * v2;
            s.of[2] = (c2 > 0.0) ? m * v2 / c2 : 0.0;
            s.of[3] = m * specific_energy_of(w);
            for (int d = 0; d < D; d++)
                s.of[4 + d] = m * (w.velocity[d] - start[d]);
            return s;
        });
        const double  mass   = sums.of[0];
        Vec           bulk{};
        for (int d = 0; d < D; d++)
            bulk[d] = sums.of[4 + d] / mass;
        const double v_rms          = sqrt(std::max(0.0, sums.of[1] / mass - norm2(bulk)));
        const double mach           = sqrt(sums.of[2] / mass);
        const double thermal_energy = sums.of[3];

        const double difference = now.thermal_energy - thermal_energy;

        // every cell boosted back to the bulk velocity of the box at the start, so that the driving gives it no
        // momentum; the kinetic energy this changes counts in the work
        {
            energy_given.grow_to_at_least(2 * (long)mesh.n_cells);
            double*   given = energy_given.data();
            const Vec off   = bulk;
            device::parallel_for(mesh.n_cells, [=] HD(long i) {
                gas::Primitive w  = gas::load(state, (int)i);
                const double   m  = w.density * volume[i];
                const double   v2 = norm2(w.velocity);
                w.velocity -= off;
                given[2 * i]     = 0.5 * m * (norm2(w.velocity) - v2);
                given[2 * i + 1] = 0.0;
                gas::store(state, (int)i, w);
            });
            work_here += whole_sums_of_pairs(mesh.n_cells, given, now.work_exponent, now.heat_exponent).of[0];
        }

        // with global timesteps the thermal balance puts the difference in at once, the same per mass in every cell
        double per_mass = 0.0;
        if constexpr (config::turbulence_thermal_balance && !config::individual_timesteps) {
            per_mass = difference / mass;
            energy_given.grow_to_at_least(2 * (long)mesh.n_cells);
            double*      given  = energy_given.data();
            const double lowest = lowest_specific_energy;
            const double add    = per_mass;
            device::parallel_for(mesh.n_cells, [=] HD(long i) {
                gas::Primitive w     = gas::load(state, (int)i);
                const double   u     = specific_energy_of(w);
                const double   u_new = fmax(u + add, lowest);
                w.pressure           = pressure_of_specific_energy(w.density, u_new);
                given[2 * i]         = 0.0;
                given[2 * i + 1]     = w.density * volume[i] * (u_new - u);
                gas::store(state, (int)i, w);
            });
            heat_here += whole_sums_of_pairs(mesh.n_cells, given, now.work_exponent, now.heat_exponent).of[1];
        }

        // the energy the driving gave in this top step, over all ranks
        long long given_here[2] = {work_here, heat_here};
        mpi::sum_over_ranks(given_here, 2);
        work_here         = 0;
        heat_here         = 0;
        const double work = std::ldexp((double)given_here[0], now.work_exponent);
        const double heat = std::ldexp((double)given_here[1], now.heat_exponent);
        now.work += work;
        now.heat += heat;

        if constexpr (config::turbulence_thermal_balance && !config::individual_timesteps) {
            logging::print(
                "TURBULENCE: v_rms %g, Mach %g, bulk %g taken off; thermal energy %g of %g, heated back by %g per "
                "mass; work %g and heat %g in all",
                v_rms,
                mach,
                sqrt(norm2(bulk)),
                thermal_energy,
                now.thermal_energy,
                per_mass,
                now.work,
                now.heat);
        } else if constexpr (config::turbulence_thermal_balance) {
            // with individual timesteps a heating rate over the next top step, for the difference less the change the
            // other sources made in this one (the rate before after a top step too short to give one)
            const double by_others = thermal_energy - now.thermal_energy_at_start - heat;
            now.rate_of_others =
                rate_of_others_over(by_others, mass, top_step_length, driving.length_of_a_step(), now.rate_of_others);
            now.leftover                = difference / mass;
            now.thermal_energy_at_start = thermal_energy;
            logging::print(
                "TURBULENCE: v_rms %g, Mach %g, bulk %g taken off; thermal energy %g of %g, the other sources "
                "changed it by %g, leaving %g per mass; work %g and heat %g in all",
                v_rms,
                mach,
                sqrt(norm2(bulk)),
                thermal_energy,
                now.thermal_energy,
                by_others,
                now.leftover,
                now.work,
                now.heat);
        } else {
            logging::print("TURBULENCE: v_rms %g, Mach %g, bulk %g taken off; work %g in all",
                           v_rms,
                           mach,
                           sqrt(norm2(bulk)),
                           now.work);
        }
    }

} // namespace turbulence
