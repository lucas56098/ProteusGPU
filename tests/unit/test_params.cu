// params: the subset of TOML of a config file, and the compile-time options read from it.

#include "doctest.h"
#include "params/toml.h"

#include <string>

using params::toml::Document;
using params::toml::Value;

namespace {

    // the error of reading text, "" if there is none
    std::string error_of(const std::string& text) {
        Document document;
        return params::toml::parse(text, document);
    }

    Document parsed(const std::string& text) {
        Document          document;
        const std::string error = params::toml::parse(text, document);
        REQUIRE(error == "");
        return document;
    }

    bool error_says(const std::string& text, const std::string& part) {
        return error_of(text).find(part) != std::string::npos;
    }

} // namespace

TEST_CASE("params: the values of the subset") {
    const Document document = parsed("# a comment\n"
                                     "\n"
                                     "[run]\n"
                                     "  ic_file = \"ics/IC.hdf5\"   # behind a value\n"
                                     "time_end = 2\n"
                                     "output_dt = -2.5e-3\n"
                                     "big = 1.989E+33\n"
                                     "write_snapshots = false\n"
                                     "quoted = \"a \\\"b\\\" c\\\\ # not a comment\"\n"
                                     "[ gravity_static ]\n"
                                     "acceleration = [0, -0.05]\n"
                                     "empty = [ ]\n"
                                     "trailing = [1, 2,]\n");
    const auto&    run      = document.at("run");
    CHECK(run.at("ic_file").kind == Value::Kind::string);
    CHECK(run.at("ic_file").text == "ics/IC.hdf5");
    CHECK(run.at("ic_file").line == 4);
    CHECK(run.at("time_end").kind == Value::Kind::integer);
    CHECK(run.at("time_end").number == 2.0);
    CHECK(run.at("output_dt").kind == Value::Kind::floating);
    CHECK(run.at("output_dt").number == -2.5e-3);
    CHECK(run.at("output_dt").text == "-2.5e-3");
    CHECK(run.at("big").number == 1.989e33);
    CHECK(run.at("write_snapshots").kind == Value::Kind::boolean);
    CHECK_FALSE(run.at("write_snapshots").boolean);
    CHECK(run.at("quoted").text == "a \"b\" c\\ # not a comment");

    const auto& gravity = document.at("gravity_static");
    REQUIRE(gravity.at("acceleration").items.size() == 2);
    CHECK(gravity.at("acceleration").items[0].number == 0.0);
    CHECK(gravity.at("acceleration").items[1].number == -0.05);
    CHECK(gravity.at("empty").items.empty());
    CHECK(gravity.at("trailing").items.size() == 2);
}

TEST_CASE("params: what is not in the subset is an error, with its line") {
    CHECK(error_of("[a]\n\nx = ics/IC.hdf5") == "line 3: not a value: true, false, a number, a \"string\" or a "
                                                "[list] on one line");
    CHECK(error_says("x = 1", "before the first [section]"));
    CHECK(error_says("[a]\n[a]", "is there twice"));
    CHECK(error_says("[a]\nx = 1\nx = 2", "set twice"));
    CHECK(error_says("[[a]]", "no arrays of tables"));
    CHECK(error_says("[a..b]", "not a section name"));
    CHECK(error_says("[a] x", "after the value"));
    CHECK(error_says("[a]\nx = 'single'", "double quotes"));
    CHECK(error_says("[a]\nx = 01", "not a value"));
    CHECK(error_says("[a]\nx = .5", "not a value"));
    CHECK(error_says("[a]\nx = 1.", "not a value"));
    CHECK(error_says("[a]\nx = inf", "not a value"));
    CHECK(error_says("[a]\nx = True", "not a value"));
    CHECK(error_says("[a]\nx = [[1], [2]]", "no arrays in arrays"));
    CHECK(error_says("[a]\nx = [1, 2", "must close on its line"));
    CHECK(error_says("[a]\nx = [1 2]", "apart by commas"));
    CHECK(error_says("[a]\nx = {y = 1}", "not a value"));
    CHECK(error_says("[a]\nx.y = 1", "bare key"));
    CHECK(error_says("[a]\n\"x\" = 1", "bare key"));
    CHECK(error_says("[a]\nx =", "not a value"));
    CHECK(error_says("[a]\nx = \"open", "closing quote"));
    CHECK(error_says("[a]\nx = \"\\n\"", "escapes"));
    CHECK(error_says("[a]\nx = 1 2", "after the value"));
}

TEST_CASE("params: the compile-time options, as config_options.py writes them into the build") {
    const Document document = parsed("[build]\n"
                                     "use_openmp = true\n"
                                     "cuda = false\n"
                                     "[options]\n"
                                     "dim = 2\n"
                                     "adiabatic_index = 1.6666666666666667\n"
                                     "moving_mesh = true\n"
                                     "[options.gravity]\n"
                                     "gravity_static = true\n"
                                     "[run]\n"
                                     "time_end = 2\n");
    CHECK(params::toml::compile_time_options(document) ==
          "ADIABATIC_INDEX=1.6666666666666667 DIM=2 GRAVITY_STATIC MOVING_MESH USE_OPENMP");
    CHECK(params::toml::is_compile_time("build"));
    CHECK(params::toml::is_compile_time("options.gravity"));
    CHECK_FALSE(params::toml::is_compile_time("optionsx"));
    CHECK_FALSE(params::toml::is_compile_time("run"));
}
