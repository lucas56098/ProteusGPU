//  Params module: implementation of params.h

#include "params/params.h"

#include "config/toml.h"
#include "logging/logging.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace params {

    namespace toml = config::toml;

    /* ---- constants and helpers ---- */

    namespace {

        constexpr double SMALLEST_POSITIVE = std::numeric_limits<double>::min();   // range: above 0
        constexpr double NO_UPPER_END      = std::numeric_limits<double>::max();   // range: no upper end
        constexpr long   MOST_PER_SIDE     = 1L << 20;                             // max for acoustic test numbers

        class Section;

        // stores the config file and which keys were read
        class ParameterFile {
          public:
            // read and parse the config file
            explicit ParameterFile(const char* path);

            // get a section (empty if not in the file)
            Section section(const char* name);

            // stop run if [options] differ from this build (only warn for [build])
            void stop_if_built_with_other_options() const;

            // get number of keys read
            int n_read() const { return (int)read.size(); }

            // stop run if a key was not read
            void stop_if_a_key_was_not_read() const;

          private:
            friend class Section;
            std::string           path;
            toml::Document        document;
            std::set<std::string> read; // keys read, as "[section] key"
        };

        // stores a section of the config file
        class Section {
          public:
            Section(ParameterFile& file, const char* name) : file(file), name(name) {}

            // read value of key (meaning is shown in error messages)
            double number(const char* key, double smallest, double largest, const char* meaning);
            long whole_number(const char* key, long smallest, long largest, const char* meaning);
            std::string text(const char* key, const char* meaning);
            bool flag(const char* key, const char* meaning);
            Vec vector(const char* key, const char* meaning);

            // check if key is in the section
            bool has(const char* key) const;

          private:
            ParameterFile& file;
            std::string    name;

            // get value of key (stops run if missing)
            const toml::Value& value(const char* key, const char* meaning);

            // get "[section] key" for messages
            std::string where(const char* key) const { return "[" + name + "] " + key; }

            // stop run with an error about key
            [[noreturn]] void stop(const char* key, const char* problem, const char* meaning);
        };

        // helpers (defined at end of file)
        void read_astro_parameters(Section section, astro::Parameters& astro);
        void read_gravity_static_parameters(Section gravity_section, gravity_static::Parameters& gravity);
        void read_turbulence_parameters(Section section, turbulence::Parameters& turbulence);
        std::string range_in_words(double smallest, double largest);

    } // namespace

    /* ---- read parameters ---- */

    // read all parameters from the config file (stops the run if anything is wrong)
    RunParameters read_parameters(int argc, char* argv[]) {

        // open config file, check its options
        if (argc != 2) logging::stop_run("INPUT: start a run as %s <config file>", argv[0]);
        const char*   path = argv[1];
        ParameterFile file(path);
        file.stop_if_built_with_other_options();
        RunParameters run;

        // [run] and [acoustic_test]
        Section run_section = file.section("run");
        if constexpr (config::acoustic_test) {
            Section acoustic            = file.section("acoustic_test");
            run.acoustic_cells_per_wave = acoustic.whole_number(
                "cells_per_wave", 1, MOST_PER_SIDE, "the cells along a side of one acoustic wave");
            run.acoustic_waves_per_side =
                acoustic.whole_number("waves_per_side", 1, MOST_PER_SIDE, "the acoustic waves along a side of the box");
        } else {
            run.ic_file = run_section.text("ic_file", "the initial conditions, an HDF5 file");
        }
        run.output_directory = run_section.text("output_directory", "where the snapshots go");
        run.output_dt =
            run_section.number("output_dt", SMALLEST_POSITIVE, NO_UPPER_END, "the time between two snapshots");
        run.time_end = run_section.number("time_end", SMALLEST_POSITIVE, NO_UPPER_END, "the time the run ends at");
        if (run_section.has("write_snapshots")) {
            run.write_snapshots =
                run_section.flag("write_snapshots", "true to write snapshots, false for only the profile");
        }
        run.memory_limit_in_gb = run_section.number(
            "memory_limit_in_gb", SMALLEST_POSITIVE, NO_UPPER_END, "the memory one rank may use, in GB");
        if (run_section.has("most_cells_per_rank")) {
            run.most_cells_per_rank = (long long)run_section.number(
                "most_cells_per_rank", 1.0, NO_UPPER_END, "the most cells the rebalancing gives a rank");
        }

        // [hydro]
        run.cfl_fraction =
            file.section("hydro").number("CFL_frac", SMALLEST_POSITIVE, 1.0, "the share of its CFL step a cell takes");

        // [mesh]
        if constexpr (config::regularization_speed_by_volume > 0.0) {
            Section mesh = file.section("mesh");
            if (mesh.has("vol_ref_cell_size")) {
                run.reference_cell_size = mesh.number(
                    "vol_ref_cell_size", SMALLEST_POSITIVE, NO_UPPER_END, "the cell size of the volume regularization");
            }
        }

        // [gravity_static] and [astro]
        if constexpr (config::gravity_static) {
            read_gravity_static_parameters(file.section("gravity_static"), run.gravity_static);
        }
        if constexpr (config::turbulence) read_turbulence_parameters(file.section("turbulence"), run.turbulence);
        if constexpr (config::astro_physics) read_astro_parameters(file.section("astro"), run.astro);

        // stop if a key was not read
        file.stop_if_a_key_was_not_read();
        logging::print("INPUT: Loaded %d parameters from %s", file.n_read(), path);
        return run;
    }

    /* ---- helpers ---- */

    namespace {

        // read [gravity_static] (field along an axis only)
        void read_gravity_static_parameters(Section gravity_section, gravity_static::Parameters& gravity) {

            // nothing to read without the field along an axis
            if constexpr (!config::gravity_static_axis) return;

            // acceleration (exactly one non-zero component)
            gravity.acceleration =
                gravity_section.vector("acceleration", "the static acceleration in code units, one component per axis");
            int along = 0;
            for (int d = 0; d < config::dim; d++)
                along += (gravity.acceleration[d] != 0.0);
            if (along != 1) {
                logging::stop_run(
                    "INPUT: [gravity_static] acceleration must have exactly one component other than zero, "
                    "it has %d; the field lies along one axis of the box",
                    along);
            }

            // half width of the uniform core
            gravity.core =
                gravity_section.number("core",
                                       SMALLEST_POSITIVE,
                                       0.5,
                                       "the half width of the uniform part around the centre, 0.5 for no buffer");
        }

        // read [turbulence], in code units, wave numbers in units of 2 pi / L; the wave numbers have defaults, 
        // and k_driv lies between k_min and k_max
        void read_turbulence_parameters(Section section, turbulence::Parameters& turbulence) {
            constexpr double MOST_WAVE_NUMBER = 32.0;
            turbulence.velocity               = section.number(
                "velocity", SMALLEST_POSITIVE, NO_UPPER_END, "the velocity dispersion the driving aims at");
            turbulence.alpha_corr = section.number("alpha_corr",
                                                   SMALLEST_POSITIVE,
                                                   NO_UPPER_END,
                                                   "the amplitude coefficient, energy input (alpha_corr V)^3 / L");
            turbulence.sol_weight =
                section.number("sol_weight", 0.0, 1.0, "the solenoidal weight, 1 solenoidal, 0 compressive");
            if (section.has("k_min")) {
                turbulence.k_min = section.number(
                    "k_min", SMALLEST_POSITIVE, MOST_WAVE_NUMBER, "the smallest driven wave number, in 2 pi / L");
            }
            if (section.has("k_max")) {
                turbulence.k_max = section.number(
                    "k_max", SMALLEST_POSITIVE, MOST_WAVE_NUMBER, "the largest driven wave number, in 2 pi / L");
            }
            if (section.has("k_driv")) {
                turbulence.k_driv = section.number(
                    "k_driv", SMALLEST_POSITIVE, MOST_WAVE_NUMBER, "the driving wave number, in 2 pi / L");
            }
            if (!(turbulence.k_min < turbulence.k_driv && turbulence.k_driv < turbulence.k_max)) {
                logging::stop_run("INPUT: [turbulence] needs k_min < k_driv < k_max, they are %g, %g, %g",
                                  turbulence.k_min,
                                  turbulence.k_driv,
                                  turbulence.k_max);
            }
            if (section.has("steps_per_turnover")) {
                turbulence.steps_per_turnover = section.whole_number(
                    "steps_per_turnover", 1, 1L << 30, "the OU steps per turnover time, new driving patterns");
            }
            turbulence.random_seed =
                section.whole_number("random_seed", 0, 1L << 53, "the seed of the random driving sequence");
        }

        // read [astro] (only keys of the options switched on)
        void read_astro_parameters(Section section, astro::Parameters& astro) {

            // code units
            astro.units.length_in_cm = section.number(
                "UnitLength_in_cm", SMALLEST_POSITIVE, NO_UPPER_END, "the length of the code unit in cm");
            astro.units.mass_in_g =
                section.number("UnitMass_in_g", SMALLEST_POSITIVE, NO_UPPER_END, "the mass of the code unit in g");
            astro.units.velocity_in_cm_per_s = section.number(
                "UnitVelocity_in_cm_per_s", SMALLEST_POSITIVE, NO_UPPER_END, "the velocity of the code unit in cm/s");

            // NFW halo
            if constexpr (config::gravity_static_nfw) {
                astro.halo_mass_in_solar_masses =
                    section.number("M_NFW", SMALLEST_POSITIVE, NO_UPPER_END, "the mass of the NFW halo in Msun");
                astro.halo_concentration =
                    section.number("c_NFW", SMALLEST_POSITIVE, NO_UPPER_END, "the concentration of the NFW halo");
                astro.hubble_constant_in_km_per_s_mpc =
                    section.number("H0", SMALLEST_POSITIVE, NO_UPPER_END, "the Hubble constant in km/s/Mpc");
            }

            // galaxy
            if constexpr (config::gravity_static_hernquist || config::star_feedback) {
                astro.galaxy_mass_in_solar_masses =
                    section.number("M_BCG", 0.0, NO_UPPER_END, "the mass of the galaxy in Msun");
                astro.galaxy_radius_in_kpc =
                    section.number("R_BCG", SMALLEST_POSITIVE, NO_UPPER_END, "the radius of the galaxy in kpc");
            }

            // black hole
            if constexpr (config::gravity_static_smbh) {
                astro.black_hole_mass_in_solar_masses =
                    section.number("M_BH", 0.0, NO_UPPER_END, "the black hole mass in Msun");
                astro.black_hole_softening_in_kpc = section.number(
                    "smbh_softening", SMALLEST_POSITIVE, NO_UPPER_END, "the softening of the black hole in kpc");
            }

            // cooling
            if constexpr (config::cooling) {
                astro.cooling_table = section.text(
                    "cooling_table",
                    "the cooling table: log10 T in K, log10 Lambda_N and Lambda_hd (per n_H^2) in erg cm^3/s");
                astro.temperature_floor_in_k =
                    section.number("T_floor", SMALLEST_POSITIVE, NO_UPPER_END, "the lowest temperature in K");
            }

            // star formation and feedback
            if constexpr (config::star_feedback) {
                astro.supernova_rate_per_year_and_solar_mass =
                    section.number("Gamma_SNIa", 0.0, NO_UPPER_END, "the supernova Ia rate per year and Msun of stars");
                astro.supernova_energy_in_erg =
                    section.number("E_SNIa", 0.0, NO_UPPER_END, "the energy of a supernova Ia in erg");
                astro.mass_loss_rate_per_s =
                    section.number("alpha_SNIa", 0.0, NO_UPPER_END, "the mass the stars lose per time and mass, per s");
                astro.star_formation_efficiency =
                    section.number("eff_SF", 0.0, 1.0, "the share of the rest energy star formation gives as heat");
                astro.star_formation_density_in_per_cm3 =
                    section.number("n_SF", 0.0, NO_UPPER_END, "the hydrogen density above which stars form, per cm^3");
                astro.star_formation_temperature_in_k =
                    section.number("T_SF", 0.0, NO_UPPER_END, "the temperature below which stars form, in K");
                astro.star_formation_radius_in_kpc =
                    section.number("R_SF", 0.0, NO_UPPER_END, "the radius inside which stars form, in kpc");
            }

            // accretion
            if constexpr (config::star_feedback || config::agn) {
                astro.accretion_radius_in_kpc = section.number(
                    "R_acc", 0.0, NO_UPPER_END, "the radius of the cold gas the black hole feeds on, in kpc");
            }

            // AGN
            if constexpr (config::agn) {
                astro.cold_temperature_in_k = section.number(
                    "T_cold_acc", 0.0, NO_UPPER_END, "the temperature below which gas feeds the black hole, in K");
                astro.accretion_time_in_myr = section.number(
                    "t_acc", SMALLEST_POSITIVE, NO_UPPER_END, "the time over which the cold gas falls in, in Myr");
                astro.feedback_efficiency =
                    section.number("eta_agn", 0.0, 1.0, "the share of the rest energy that comes back out");
                astro.heated_radius_in_kpc =
                    section.number("R_T", SMALLEST_POSITIVE, NO_UPPER_END, "the radius of the heated sphere in kpc");
                astro.thermal_share = section.number("f_T", 0.0, 1.0, "the share of the feedback as heat");
            }

            // AGN jets
            if constexpr (config::agn_kinetic) {
                astro.kinetic_share = section.number("f_K", 0.0, 1.0, "the share of the feedback in the jets");
                astro.jet_radius_in_kpc =
                    section.number("R_jet", SMALLEST_POSITIVE, NO_UPPER_END, "the radius of a jet in kpc");
                astro.jet_height_in_kpc =
                    section.number("h_jet", SMALLEST_POSITIVE, NO_UPPER_END, "the height of the zone of a jet in kpc");
                astro.jet_distance_in_kpc =
                    section.number("L_jet", 0.0, NO_UPPER_END, "the distance of a jet from the centre in kpc");
                astro.jet_speed_cap_in_speed_of_light =
                    section.number("v_cap", SMALLEST_POSITIVE, 1.0, "the largest speed in a jet, in speeds of light");
            }

            // limiters
            if constexpr (config::limiters) {
                astro.limited_radius_in_kpc =
                    section.number("R_lim", 0.0, NO_UPPER_END, "the radius of the limiters in kpc");
                astro.temperature_cap_in_k =
                    section.number("T_max_lim", SMALLEST_POSITIVE, NO_UPPER_END, "the highest temperature there, in K");
                astro.speed_cap_in_speed_of_light =
                    section.number("v_cap_lim", SMALLEST_POSITIVE, 1.0, "the largest speed there, in speeds of light");
            }
        }

        // read and parse the config file
        ParameterFile::ParameterFile(const char* path) : path(path) {

            std::ifstream file(path);
            if (!file.is_open()) logging::stop_run("INPUT: cannot open the config file %s", path);
            std::stringstream text;
            text << file.rdbuf();
            const std::string error = toml::parse(text.str(), document);
            if (!error.empty()) logging::stop_run("INPUT: %s, %s", path, error.c_str());
        }

        // get a section (empty if not in the file)
        Section ParameterFile::section(const char* name) {
            return Section(*this, name);
        }

        // get difference between options in the file and in the build ("" if the same)
        std::string difference(const std::string& wanted, const std::string& built) {

            // same options
            if (wanted == built) return "";

            // split into words
            std::set<std::string> in_file, in_build;
            std::istringstream    file_words(wanted), build_words(built);
            for (std::string word; file_words >> word;)
                in_file.insert(word);
            for (std::string word; build_words >> word;)
                in_build.insert(word);

            // words only in the file or only in the build
            std::string only_file, only_build;
            for (const std::string& word : in_file)
                if (!in_build.count(word)) only_file += " " + word;
            for (const std::string& word : in_build)
                if (!in_file.count(word)) only_build += " " + word;
            return "only in the file:" + (only_file.empty() ? std::string(" none") : only_file) +
                   "; only in the build:" + (only_build.empty() ? std::string(" none") : only_build);
        }

        // stop run if [options] differ from this build (only warn for [build])
        void ParameterFile::stop_if_built_with_other_options() const {

            // [options] change the physics: stop
            const std::string options =
                difference(toml::compile_time_options(document, "options"), CONFIG_OPTIONS_BUILT);
            if (!options.empty()) {
                logging::stop_run("INPUT: the [options] of %s are not the ones of this build, %s. Build again with "
                                  "make CONFIG=%s",
                                  path.c_str(),
                                  options.c_str(),
                                  path.c_str());
            }

            // [build] (GPU, MPI, OpenMP, profiling) does not: warn
            const std::string build = difference(toml::compile_time_options(document, "build"), CONFIG_BUILD_BUILT);
            if (!build.empty()) {
                logging::warn("INPUT: WARNING, the [build] of %s is not the one of this build, %s. The run goes on, "
                              "as these options do not change the physics",
                              path.c_str(),
                              build.c_str());
            }
        }

        // stop run if a key was not read (typo, or key of an option that is off)
        void ParameterFile::stop_if_a_key_was_not_read() const {

            // find keys not read
            std::string not_read;
            for (const auto& [name, section] : document) {
                if (toml::is_compile_time(name)) continue;
                for (const auto& entry : section) {
                    const std::string key = "[" + name + "] " + entry.first;
                    if (read.count(key) == 0) not_read += (not_read.empty() ? "" : ", ") + key;
                }
            }

            // stop run
            if (!not_read.empty()) {
                logging::stop_run("INPUT: %s in %s is not a parameter of this run", not_read.c_str(), path.c_str());
            }
        }

        // check if key is in the section
        bool Section::has(const char* key) const {

            const auto section = file.document.find(name);
            return section != file.document.end() && section->second.count(key) > 0;
        }

        // get value of key (stops run if missing)
        const toml::Value& Section::value(const char* key, const char* meaning) {

            const auto section = file.document.find(name);
            if (section == file.document.end() || section->second.count(key) == 0) {
                logging::stop_run(
                    "INPUT: %s is missing in %s; it is %s", where(key).c_str(), file.path.c_str(), meaning);
            }
            file.read.insert(where(key));
            return section->second.at(key);
        }

        // write value as in the file (for messages)
        std::string as_written(const toml::Value& value) {

            if (value.kind == toml::Value::Kind::string) return "\"" + value.text + "\"";
            if (value.kind != toml::Value::Kind::array) return value.text;
            std::string items;
            for (const toml::Value& item : value.items)
                items += (items.empty() ? "" : ", ") + as_written(item);
            return "[" + items + "]";
        }

        // stop run with an error about key
        void Section::stop(const char* key, const char* problem, const char* meaning) {

            const toml::Value& wrong = file.document.at(name).at(key);
            logging::stop_run("INPUT: %s = %s on line %d of %s %s; %s is %s",
                              where(key).c_str(),
                              as_written(wrong).c_str(),
                              wrong.line,
                              file.path.c_str(),
                              problem,
                              key,
                              meaning);
        }

        // read a number in [smallest, largest]
        double Section::number(const char* key, double smallest, double largest, const char* meaning) {

            const toml::Value& found = value(key, meaning);
            if (!found.is_number()) stop(key, "is not a number", meaning);
            if (!(found.number >= smallest && found.number <= largest)) {
                const std::string problem = "must be " + range_in_words(smallest, largest);
                stop(key, problem.c_str(), meaning);
            }
            return found.number;
        }

        // read a whole number in [smallest, largest]
        long Section::whole_number(const char* key, long smallest, long largest, const char* meaning) {

            const double found = number(key, (double)smallest, (double)largest, meaning);
            if (found != std::floor(found)) stop(key, "must be a whole number", meaning);
            return (long)found;
        }

        // read a "string"
        std::string Section::text(const char* key, const char* meaning) {

            const toml::Value& found = value(key, meaning);
            if (found.kind != toml::Value::Kind::string) stop(key, "must be a \"string\" in double quotes", meaning);
            return found.text;
        }

        // read true or false
        bool Section::flag(const char* key, const char* meaning) {

            const toml::Value& found = value(key, meaning);
            if (found.kind != toml::Value::Kind::boolean) stop(key, "must be true or false", meaning);
            return found.boolean;
        }

        // read dim numbers
        Vec Section::vector(const char* key, const char* meaning) {

            const toml::Value& found = value(key, meaning);
            bool               valid = found.kind == toml::Value::Kind::array && (int)found.items.size() == config::dim;
            Vec                result{};
            for (int d = 0; valid && d < config::dim; d++) {
                valid     = found.items[d].is_number() && std::isfinite(found.items[d].number);
                result[d] = found.items[d].number;
            }
            if (!valid) {
                const std::string problem = "must be [" + std::to_string(config::dim) + " numbers]";
                stop(key, problem.c_str(), meaning);
            }
            return result;
        }

        // write range in words (for messages)
        std::string range_in_words(double smallest, double largest) {

            char low[64], high[64];
            std::snprintf(low, sizeof(low), "at least %g", smallest);
            std::snprintf(high, sizeof(high), " and at most %g", largest);
            return std::string((smallest == SMALLEST_POSITIVE) ? "above 0" : low) +
                   ((largest == NO_UPPER_END) ? "" : high);
        }

    } // namespace

} // namespace params
