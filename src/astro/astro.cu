//  Astro module: implementation of astro.h

#include "astro/astro.h"

#include "logging/logging.h"
#include "mpi/mpi.h"

#include <cmath>
#include <cstdio>

namespace astro {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int BITS_BELOW_THE_LARGEST_COLD_MASS = 34;   // largest cold mass has at least 2^34 parts

        // helpers (defined at end of file)
        double cold_mass_summed_over_ranks(int n_cells, const double* cold_mass);
        void print_agn(double time, double cold_mass, const SourcePointers& sources, const CodeUnits& units);
        HD double shortened_cfl_step(const Agn&            agn,
                                     const Vec&            position,
                                     const gas::Primitive& w,
                                     double                volume,
                                     const Vec&            mesh_velocity,
                                     double                cfl_fraction);
        HD void apply_first_half_to_cell(const SourcePointers& sources, const Vec& position, double time, CellGas& gas);
        HD void apply_second_half_to_cell(const SourcePointers& sources,
                                          const Vec&            position,
                                          double                time,
                                          CellGas&              gas);

    } // namespace

    /* ---- set up ---- */

    // convert sources of the switches turned on into code units
    void Sources::set_up(const Parameters& parameters) {

        // return without astro physics
        if constexpr (!config::astro_physics) return;

        // convert sources into code units
        units = code_units_of(parameters.units);
        if constexpr (config::cooling) {
            read_cooling_table(parameters.cooling_table, cooling_table);
            cooling = cooling_of(parameters, units, cooling_table);
        }
        if constexpr (config::star_feedback) stars = stars_of(parameters, units);
        if constexpr (config::agn) agn = agn_of(parameters, units);
        if constexpr (config::limiters) limiters = limiters_of(parameters, units);

        // print units
        logging::print("UNITS: 1 code unit = %g cm, %g g, %g cm/s",
                       parameters.units.length_in_cm,
                       parameters.units.mass_in_g,
                       parameters.units.velocity_in_cm_per_s);

        // print sources turned on
        if constexpr (config::star_feedback) logging::print("STARS: SNIa + particle-free SF feedback enabled");
        if constexpr (config::agn) {
            char thermal[64] = "", kinetic[64] = "";
            if constexpr (config::agn_thermal) {
                std::snprintf(thermal, sizeof thermal, ", thermal f_T=%g", agn.thermal_share);
            }
            if constexpr (config::agn_kinetic) {
                std::snprintf(kinetic, sizeof kinetic, ", kinetic f_K=%g v_jet=%g", agn.kinetic_share, agn.jet_speed);
            }
            logging::print("AGN: cold-accretion trigger (R_acc=%g code)%s%s enabled",
                           std::sqrt(agn.accretion_radius_squared),
                           thermal,
                           kinetic);
        }
        if constexpr (config::limiters) {
            logging::print("LIMITERS: r<%g code, T<%g K, |v|<%g code enabled",
                           std::sqrt(limiters.radius_squared),
                           parameters.temperature_cap_in_k,
                           std::sqrt(limiters.speed_cap_squared));
        }
    }

    /* ---- AGN ---- */

    // find cold gas near the centre, check if AGN fires or switched on (at START, before CFL steps)
    void Sources::prepare(const timesteps::Sync&        sync,
                          const Vec*                    position,
                          const gas::PrimitivePointers& state,
                          const mesh::MeshPointers&     mesh) {

        // return without AGN
        if constexpr (!config::agn) return;

        // cold mass of each cell (0 if it does not feed the black hole)
        cold_mass.grow_to_at_least(mesh.n_cells);
        double*   cold = cold_mass.data();
        const Agn agn  = this->agn;
        device::parallel_for(mesh.n_cells, [=] HD(long i) {
            const int cell = (int)i;

            const CellGas gas   = to_cell_gas(gas::load(state, cell));
            const bool    feeds = feeds_the_black_hole(agn, from_centre(position[cell]), gas);
            cold[cell]          = feeds ? gas.density * mesh.volume[cell] : 0.0;
        });

        // sum over all ranks
        cold_mass_near_the_centre = cold_mass_summed_over_ranks(mesh.n_cells, cold);

        // AGN fires if there is cold gas (switched on: fires now but not before, inside a top step)
        const bool fires = cold_mass_near_the_centre > 0.0;
        agn_switched     = fires && !agn_fired && !sync.ends_top_step;
        agn_fired        = fires;

        // print AGN at end of top step
        if (sync.ends_top_step) print_agn(sync.time, cold_mass_near_the_centre, pointers(), units);
    }

    // shorten CFL steps of the cells in heated sphere and jets (while AGN fires)
    void Sources::shorten_cfl_steps_near_the_agn(const mesh::CellList&         cells,
                                                 const Vec*                    position,
                                                 const gas::PrimitivePointers& state,
                                                 const Vec*                    mesh_velocity,
                                                 const mesh::MeshPointers&     mesh,
                                                 double                        cfl_fraction,
                                                 double*                       cfl_step) const {

        // return without AGN or if it does not fire
        if constexpr (!config::agn) return;
        if (!agn_fired) return;

        // shorten CFL step of each cell
        const Agn agn = this->agn;
        device::parallel_for(cells.n, [=] HD(long i) {
            const int cell = cells[(int)i];

            const Vec    velocity_of_mesh = config::moving_mesh ? mesh_velocity[cell] : Vec{};
            const double step             = shortened_cfl_step(
                agn, position[cell], gas::load(state, cell), mesh.volume[cell], velocity_of_mesh, cfl_fraction);
            if (step < cfl_step[cell]) cfl_step[cell] = step;
        });
    }

    // check if AGN switched on at last START (inside a top step)
    bool Sources::agn_switched_on() const {
        return agn_switched;
    }

    /* ---- apply sources ---- */

    // apply 1st half before the hydro: static gravity, cooling, stars, AGN
    void Sources::apply_first_half(const timesteps::SourceTimes& time,
                                   const mesh::CellList&         active,
                                   const Vec*                    position,
                                   const gas::PrimitivePointers& state) const {

        // return without astro physics
        if constexpr (!config::astro_physics) return;

        // apply sources to each active cell
        const SourcePointers sources = pointers();
        device::parallel_for(active.n, [=] HD(long i) {
            const int cell = active[(int)i];

            CellGas gas = to_cell_gas(gas::load(state, cell));
            apply_first_half_to_cell(sources, position[cell], time[cell], gas);
            gas::store(state, cell, to_primitive(gas));
        });
    }

    // apply 2nd half after the hydro: same in reverse order, then limiters
    void Sources::apply_second_half(const timesteps::SourceTimes& time,
                                    const mesh::CellList&         active,
                                    const Vec*                    position,
                                    const gas::PrimitivePointers& state) const {

        // return without astro physics
        if constexpr (!config::astro_physics) return;

        // apply sources to each active cell
        const SourcePointers sources = pointers();
        device::parallel_for(active.n, [=] HD(long i) {
            const int cell = active[(int)i];

            CellGas gas = to_cell_gas(gas::load(state, cell));
            apply_second_half_to_cell(sources, position[cell], time[cell], gas);
            gas::store(state, cell, to_primitive(gas));
        });
    }

    /* ---- info ---- */

    // get lowest specific energy (temp floor with COOLING, else 0)
    double Sources::lowest_specific_energy() const {

        if constexpr (!config::cooling) return 0.0;
        return cooling.temperature_floor / cooling.kelvin_per_specific_energy;
    }

    // get sources for kernels
    SourcePointers Sources::pointers() const {

        // accretion rate (cold mass drains over accretion time)
        const double accretion_rate = cold_mass_near_the_centre / agn.accretion_time;

        // AGN power (share of rest energy of the accreted mass)
        const double power = agn.efficiency * accretion_rate * agn.speed_of_light_squared;

        return SourcePointers{gravity, cooling, stars, agn, limiters, accretion_rate, power};
    }

    /* ---- helpers for AGN ---- */

    namespace {

        // sum cold mass over ranks (in whole parts, so same result on any number of ranks)
        double cold_mass_summed_over_ranks(int n_cells, const double* cold_mass) {

            // return 0 if no rank has cold mass
            const double largest = mpi::max_over_ranks(device::max(n_cells, [=] HD(long c) { return cold_mass[c]; }));
            if (!(largest > 0.0)) return 0.0;

            // sum whole parts on this rank (size of a part from largest cold mass)
            const int       exponent = std::ilogb(largest) - BITS_BELOW_THE_LARGEST_COLD_MASS;
            const long long on_this_rank =
                device::sum(n_cells, [=] HD(long c) { return (long long)floor(ldexp(cold_mass[c], -exponent) + 0.5); });

            // sum over ranks, then back to mass
            return std::ldexp((double)mpi::sum_over_ranks(on_this_rank), exponent);
        }

        // print cold mass, accretion rate and power of the AGN (in solar masses, years and erg)
        void print_agn(double time, double cold_mass, const SourcePointers& sources, const CodeUnits& units) {

            // code mass and energy in solar masses and erg
            const double solar_masses = units.base.mass_in_g / SOLAR_MASS_IN_G;
            const double erg = units.base.mass_in_g * units.base.velocity_in_cm_per_s * units.base.velocity_in_cm_per_s;

            // print
            logging::print("AGN_POWER: t=%g Mcold_Msun=%g Mdot_Msun_per_yr=%g Edot_erg_per_s=%g",
                           time,
                           cold_mass * solar_masses,
                           sources.accretion_rate * solar_masses * YEAR_IN_S / units.time_in_s,
                           sources.power * erg / units.time_in_s);
        }

        // calc CFL step near the AGN (sound speed of hottest heated gas, jet speed cap)
        HD double shortened_cfl_step(const Agn&            agn,
                                     const Vec&            position,
                                     const gas::Primitive& w,
                                     double                volume,
                                     const Vec&            mesh_velocity,
                                     double                cfl_fraction) {

            // lower limits: sound speed in heated sphere, gas speed in jets
            const Vec    offset = from_centre(position);
            const double sound  = in_the_heated_sphere(agn, offset) ? agn.sound_speed_of_hottest : 0.0;
            const double speed  = (config::agn_kinetic && in_a_jet(agn, offset)) ? agn.jet_speed_cap : 0.0;

            return hydro::cfl_step_of(w, volume, mesh_velocity, cfl_fraction, sound, speed);
        }

    } // namespace

    /* ---- helpers for apply sources ---- */

    namespace {

        // apply 1st half to a cell: static gravity, cooling, stars, AGN
        HD void apply_first_half_to_cell(const SourcePointers& sources,
                                         const Vec&            position,
                                         double                time,
                                         CellGas&              gas) {

            if constexpr (config::gravity_static) pull(sources.gravity, position, time, gas);
            if constexpr (config::cooling) cool(sources.cooling, time, gas);
            if constexpr (config::star_feedback) let_stars_act(sources.stars, position, time, gas);
            if constexpr (config::agn) {
                if (sources.accretion_rate > 0.0) { // AGN fires
                    const AgnDose dose = dose_of(sources.agn, sources.accretion_rate, sources.power, time);
                    feed_back(sources.agn, position, dose, gas);
                }
            }
        }

        // apply 2nd half to a cell: AGN, stars, cooling, static gravity, then limiters
        HD void apply_second_half_to_cell(const SourcePointers& sources,
                                          const Vec&            position,
                                          double                time,
                                          CellGas&              gas) {

            if constexpr (config::agn) {
                if (sources.accretion_rate > 0.0) { // AGN fires
                    const AgnDose dose = dose_of(sources.agn, sources.accretion_rate, sources.power, time);
                    feed_back(sources.agn, position, dose, gas);
                }
            }
            if constexpr (config::star_feedback) let_stars_act(sources.stars, position, time, gas);
            if constexpr (config::cooling) cool(sources.cooling, time, gas);
            if constexpr (config::gravity_static) pull(sources.gravity, position, time, gas);
            if constexpr (config::limiters) limit(sources.limiters, position, gas);
        }

    } // namespace

} // namespace astro
