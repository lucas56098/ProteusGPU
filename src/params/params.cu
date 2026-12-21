// implements the reading of the command line and the config file (params.h)

#include "params/params.h"

#include "config/toml.h"
#include "logging/logging.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace params {

    namespace toml = config::toml;

    namespace {

        constexpr double SMALLEST_POSITIVE = std::numeric_limits<double>::min();
        constexpr double NO_UPPER_END      = std::numeric_limits<double>::max();

        // the acoustic wave: cells per wave and waves per side; their product is checked where the wave is made
        constexpr long MOST_PER_SIDE = 1L << 20;

        class Section;

        // the sections of a config file, and which of their keys were read
        class ParameterFile {
          public:
            explicit ParameterFile(const char* path);

            // the parameters of one section; a section that is not in the file has none
            Section section(const char* name);

            // stops the run if [options] asks for other options than this build has; only warns for [build]
            void stop_if_built_with_other_options() const;
            int n_read() const { return (int)read.size(); }
            void stop_if_a_key_was_not_read() const;

          private:
            friend class Section;
            std::string           path;
            toml::Document        document;
            std::set<std::string> read; // as "[section] key"
        };

        // the parameters of one section of the file
        class Section {
          public:
            Section(ParameterFile& file, const char* name) : file(file), name(name) {}

            // value of key, a number in [smallest, largest], a "string", true or false, or config::dim numbers;
            // meaning goes into the message when it is wrong
            double number(const char* key, double smallest, double largest, const char* meaning);
            long whole_number(const char* key, long smallest, long largest, const char* meaning);
            std::string text(const char* key, const char* meaning);
            bool flag(const char* key, const char* meaning);
            Vec vector(const char* key, const char* meaning);

            bool has(const char* key) const;

          private:
            ParameterFile& file;
            std::string    name;

            const toml::Value& value(const char* key, const char* meaning);
            std::string where(const char* key) const { return "[" + name + "] " + key; }
            [[noreturn]] void stop(const char* key, const char* problem, const char* meaning);
        };

        void read_astro_parameters(Section section, astro::Parameters& astro);
        void read_gravity_static_parameters(Section gravity_section, gravity_static::Parameters& gravity);
        std::string range_in_words(double smallest, double largest);

    } // namespace

    // every parameter of a run: its section and key in the file, its range, what it means
    RunParameters read_parameters(int argc, char* argv[]) {
        const bool flag_is_known = argc == 2 || (argc == 3 && (!strcmp(argv[2], "0") || !strcmp(argv[2], "1")));
        if (!flag_is_known) {
            logging::stop_run("INPUT: start a run as %s <config file> [1 to go on from the last snapshot]", argv[0]);
        }
        const char*   path = argv[1];
        ParameterFile file(path);
        file.stop_if_built_with_other_options();
        RunParameters run;
        run.from_last_snapshot = argc == 3 && !strcmp(argv[2], "1");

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
        run.cfl_fraction =
            file.section("hydro").number("CFL_frac", SMALLEST_POSITIVE, 1.0, "the share of its CFL step a cell takes");
        if constexpr (config::regularization_speed_by_volume > 0.0) {
            Section mesh = file.section("mesh");
            if (mesh.has("vol_ref_cell_size")) {
                run.reference_cell_size = mesh.number(
                    "vol_ref_cell_size", SMALLEST_POSITIVE, NO_UPPER_END, "the cell size of the volume regularization");
            }
        }
        if constexpr (config::gravity_static) {
            read_gravity_static_parameters(file.section("gravity_static"), run.gravity_static);
        }
        if constexpr (config::astro_physics) read_astro_parameters(file.section("astro"), run.astro);

        file.stop_if_a_key_was_not_read();
        logging::print("INPUT: Loaded %d parameters from %s", file.n_read(), path);
        return run;
    }

    namespace {

        // the field is aligned with a box axis, and the buffer that balances it is periodic along that axis
        void read_gravity_static_parameters(Section gravity_section, gravity_static::Parameters& gravity) {
            if constexpr (!config::gravity_static_axis) return;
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
            gravity.core =
                gravity_section.number("core",
                                       SMALLEST_POSITIVE,
                                       0.5,
                                       "the half width of the uniform part around the centre, 0.5 for no buffer");
        }

        // only the keys of the switches turned on
        void read_astro_parameters(Section section, astro::Parameters& astro) {
            astro.units.length_in_cm = section.number(
                "UnitLength_in_cm", SMALLEST_POSITIVE, NO_UPPER_END, "the length of the code unit in cm");
            astro.units.mass_in_g =
                section.number("UnitMass_in_g", SMALLEST_POSITIVE, NO_UPPER_END, "the mass of the code unit in g");
            astro.units.velocity_in_cm_per_s = section.number(
                "UnitVelocity_in_cm_per_s", SMALLEST_POSITIVE, NO_UPPER_END, "the velocity of the code unit in cm/s");

            if constexpr (config::gravity_static_nfw) {
                astro.halo_mass_in_solar_masses =
                    section.number("M_NFW", SMALLEST_POSITIVE, NO_UPPER_END, "the mass of the NFW halo in Msun");
                astro.halo_concentration =
                    section.number("c_NFW", SMALLEST_POSITIVE, NO_UPPER_END, "the concentration of the NFW halo");
                astro.hubble_constant_in_km_per_s_mpc =
                    section.number("H0", SMALLEST_POSITIVE, NO_UPPER_END, "the Hubble constant in km/s/Mpc");
            }
            if constexpr (config::gravity_static_hernquist || config::star_feedback) {
                astro.galaxy_mass_in_solar_masses =
                    section.number("M_BCG", 0.0, NO_UPPER_END, "the mass of the galaxy in Msun");
                astro.galaxy_radius_in_kpc =
                    section.number("R_BCG", SMALLEST_POSITIVE, NO_UPPER_END, "the radius of the galaxy in kpc");
            }
            if constexpr (config::gravity_static_smbh) {
                astro.black_hole_mass_in_solar_masses =
                    section.number("M_BH", 0.0, NO_UPPER_END, "the black hole mass in Msun");
                astro.black_hole_softening_in_kpc = section.number(
                    "smbh_softening", SMALLEST_POSITIVE, NO_UPPER_END, "the softening of the black hole in kpc");
            }
            if constexpr (config::cooling) {
                astro.cooling_table =
                    section.text("cooling_table", "the cooling table: temperature in K, rate in erg cm^3/s");
                astro.temperature_floor_in_k =
                    section.number("T_floor", SMALLEST_POSITIVE, NO_UPPER_END, "the lowest temperature in K");
            }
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
            if constexpr (config::star_feedback || config::agn) {
                astro.accretion_radius_in_kpc = section.number(
                    "R_acc", 0.0, NO_UPPER_END, "the radius of the cold gas the black hole feeds on, in kpc");
            }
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
            if constexpr (config::limiters) {
                astro.limited_radius_in_kpc =
                    section.number("R_lim", 0.0, NO_UPPER_END, "the radius of the limiters in kpc");
                astro.temperature_cap_in_k =
                    section.number("T_max_lim", SMALLEST_POSITIVE, NO_UPPER_END, "the highest temperature there, in K");
                astro.speed_cap_in_speed_of_light =
                    section.number("v_cap_lim", SMALLEST_POSITIVE, 1.0, "the largest speed there, in speeds of light");
            }
        }

        ParameterFile::ParameterFile(const char* path) : path(path) {
            std::ifstream file(path);
            if (!file.is_open()) logging::stop_run("INPUT: cannot open the config file %s", path);
            std::stringstream text;
            text << file.rdbuf();
            const std::string error = toml::parse(text.str(), document);
            if (!error.empty()) logging::stop_run("INPUT: %s, %s", path, error.c_str());
        }

        Section ParameterFile::section(const char* name) {
            return Section(*this, name);
        }

        // how the macros of a table in the file differ from those of the build, "" if they do not
        std::string difference(const std::string& wanted, const std::string& built) {
            if (wanted == built) return "";
            std::set<std::string> in_file, in_build;
            std::istringstream    file_words(wanted), build_words(built);
            for (std::string word; file_words >> word;)
                in_file.insert(word);
            for (std::string word; build_words >> word;)
                in_build.insert(word);
            std::string only_file, only_build;
            for (const std::string& word : in_file)
                if (!in_build.count(word)) only_file += " " + word;
            for (const std::string& word : in_build)
                if (!in_file.count(word)) only_build += " " + word;
            return "only in the file:" + (only_file.empty() ? std::string(" none") : only_file) +
                   "; only in the build:" + (only_build.empty() ? std::string(" none") : only_build);
        }

        // the options are compared as config_options.py wrote them into the build. [options] changes the physics, so
        // a run never goes with others than its file; [build] (GPU, MPI, OpenMP, profiling) does not, so the same file
        // can run on another machine, with a warning
        void ParameterFile::stop_if_built_with_other_options() const {
            const std::string options =
                difference(toml::compile_time_options(document, "options"), CONFIG_OPTIONS_BUILT);
            if (!options.empty()) {
                logging::stop_run("INPUT: the [options] of %s are not the ones of this build, %s. Build again with "
                                  "make CONFIG=%s",
                                  path.c_str(),
                                  options.c_str(),
                                  path.c_str());
            }
            const std::string build = difference(toml::compile_time_options(document, "build"), CONFIG_BUILD_BUILT);
            if (!build.empty()) {
                logging::warn("INPUT: WARNING, the [build] of %s is not the one of this build, %s. The run goes on, "
                              "as these options do not change the physics",
                              path.c_str(),
                              build.c_str());
            }
        }

        // a key no parameter of this run reads is a typo, or belongs to an option that is off
        void ParameterFile::stop_if_a_key_was_not_read() const {
            std::string not_read;
            for (const auto& [name, section] : document) {
                if (toml::is_compile_time(name)) continue;
                for (const auto& entry : section) {
                    const std::string key = "[" + name + "] " + entry.first;
                    if (read.count(key) == 0) not_read += (not_read.empty() ? "" : ", ") + key;
                }
            }
            if (!not_read.empty()) {
                logging::stop_run("INPUT: %s in %s is not a parameter of this run", not_read.c_str(), path.c_str());
            }
        }

        bool Section::has(const char* key) const {
            const auto section = file.document.find(name);
            return section != file.document.end() && section->second.count(key) > 0;
        }

        const toml::Value& Section::value(const char* key, const char* meaning) {
            const auto section = file.document.find(name);
            if (section == file.document.end() || section->second.count(key) == 0) {
                logging::stop_run(
                    "INPUT: %s is missing in %s; it is %s", where(key).c_str(), file.path.c_str(), meaning);
            }
            file.read.insert(where(key));
            return section->second.at(key);
        }

        // a value as it stands in the file, for the messages
        std::string as_written(const toml::Value& value) {
            if (value.kind == toml::Value::Kind::string) return "\"" + value.text + "\"";
            if (value.kind != toml::Value::Kind::array) return value.text;
            std::string items;
            for (const toml::Value& item : value.items)
                items += (items.empty() ? "" : ", ") + as_written(item);
            return "[" + items + "]";
        }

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

        double Section::number(const char* key, double smallest, double largest, const char* meaning) {
            const toml::Value& found = value(key, meaning);
            if (!found.is_number()) stop(key, "is not a number", meaning);
            if (!(found.number >= smallest && found.number <= largest)) {
                const std::string problem = "must be " + range_in_words(smallest, largest);
                stop(key, problem.c_str(), meaning);
            }
            return found.number;
        }

        long Section::whole_number(const char* key, long smallest, long largest, const char* meaning) {
            const double found = number(key, (double)smallest, (double)largest, meaning);
            if (found != std::floor(found)) stop(key, "must be a whole number", meaning);
            return (long)found;
        }

        std::string Section::text(const char* key, const char* meaning) {
            const toml::Value& found = value(key, meaning);
            if (found.kind != toml::Value::Kind::string) stop(key, "must be a \"string\" in double quotes", meaning);
            return found.text;
        }

        bool Section::flag(const char* key, const char* meaning) {
            const toml::Value& found = value(key, meaning);
            if (found.kind != toml::Value::Kind::boolean) stop(key, "must be true or false", meaning);
            return found.boolean;
        }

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

        std::string range_in_words(double smallest, double largest) {
            char low[64], high[64];
            std::snprintf(low, sizeof(low), "at least %g", smallest);
            std::snprintf(high, sizeof(high), " and at most %g", largest);
            return std::string((smallest == SMALLEST_POSITIVE) ? "above 0" : low) +
                   ((largest == NO_UPPER_END) ? "" : high);
        }

    } // namespace

} // namespace params
