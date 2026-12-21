// gravity_static: the fields switched on in the config file; a test of a field checks nothing when it is off.

#include "doctest.h"
#include "gravity_static/gravity_static.h"

#include <cmath>

namespace {

    // the acceleration: the kick over unit time from rest
    Vec acceleration_at(const gravity_static::Field& field, const Vec& position) {
        Vec velocity{};
        gravity_static::kick(field, position, 1.0, velocity);
        return velocity;
    }

    gravity_static::Field along_axis(int axis, double g, double core) {
        gravity_static::Field field;
        field.axis = axis;
        field.g    = g;
        field.core = core;
        return field;
    }

    // midpoint sum of the acceleration over h in [from, to)
    double integral(const gravity_static::Field& field, double from, double to) {
        const int    n   = 200000;
        const double dh  = (to - from) / n;
        double       sum = 0.0;
        for (int i = 0; i < n; i++)
            sum += gravity_static::acceleration_along_axis(field, from + (i + 0.5) * dh) * dh;
        return sum;
    }

} // namespace

TEST_CASE("gravity_static: uniform in the core, twice as strong on the plateau at the edge") {
    if constexpr (config::gravity_static_axis) {
        const gravity_static::Field field = along_axis(1, -0.05, 0.4);
        CHECK(gravity_static::acceleration_along_axis(field, 0.0) == -0.05);
        CHECK(gravity_static::acceleration_along_axis(field, 0.3999) == -0.05);
        CHECK(gravity_static::acceleration_along_axis(field, -0.3999) == -0.05);
        CHECK(gravity_static::acceleration_along_axis(field, 0.4) == doctest::Approx(-0.05));
        CHECK(gravity_static::acceleration_along_axis(field, -0.5) == doctest::Approx(-0.1));
        CHECK(gravity_static::acceleration_along_axis(field, 0.4999999) == doctest::Approx(-0.1));
        // the plateau: the outer half of the buffer of width 0.1
        CHECK(gravity_static::acceleration_along_axis(field, 0.45) == -0.1);
        CHECK(gravity_static::acceleration_along_axis(field, -0.47) == -0.1);
    }
}

TEST_CASE("gravity_static: the buffer turns the field around") {
    if constexpr (config::gravity_static_axis) {
        const gravity_static::Field field = along_axis(1, -0.05, 0.4);
        // in the middle of the turn, h = 0.425: smooth = 1/2, bump = 15/16, turn = 4 (1/2 3/2 + 1/2 2 + 4) = 23
        CHECK(gravity_static::acceleration_along_axis(field, 0.425) ==
              doctest::Approx(-0.05 * (1.5 - 23.0 * 15.0 / 16.0)));
    }
}

TEST_CASE("gravity_static: no net pull over each half of the box, so the potential is periodic") {
    if constexpr (config::gravity_static_axis) {
        for (const double core : {0.1, 0.25, 0.4, 0.49}) {
            const gravity_static::Field field = along_axis(0, 0.3, core);
            CHECK(fabs(integral(field, 0.0, 0.5)) < 1e-9);
            CHECK(fabs(integral(field, -0.5, 0.0)) < 1e-9);
        }
    }
}

TEST_CASE("gravity_static: a core of one half is uniform everywhere") {
    if constexpr (config::gravity_static_axis) {
        const gravity_static::Field field = along_axis(0, 2.0, 0.5);
        for (const double h : {-0.5, -0.25, 0.0, 0.25, 0.49})
            CHECK(gravity_static::acceleration_along_axis(field, h) == 2.0);
    }
}

TEST_CASE("gravity_static: the radial fields pull towards the centre and add up") {
    if constexpr (config::gravity_static_smbh && config::gravity_static_hernquist) {
        gravity_static::Field field;
        field.black_hole_gm     = 2.0;
        field.softening_squared = 1e-8;
        Vec position{};
        for (int d = 0; d < config::dim; d++)
            position[d] = 0.5;
        position[0] = 0.75;
        // far outside the softening: G M / r^2 towards the centre
        const Vec a = acceleration_at(field, position);
        CHECK(a[0] == doctest::Approx(-2.0 / (0.25 * 0.25)));
        CHECK(a[1] == 0.0);
        // the Hernquist galaxy adds G M / (r + a)^2
        field.galaxy_gm     = 1.0;
        field.galaxy_radius = 0.25;
        CHECK(acceleration_at(field, position)[0] == doctest::Approx(-2.0 / 0.0625 - 1.0 / 0.25));
        // and nothing right at the centre
        position[0] = 0.5;
        CHECK(acceleration_at(field, position)[0] == 0.0);
    }
}

TEST_CASE("gravity_static: the NFW halo pulls with its enclosed mass") {
    if constexpr (config::gravity_static_nfw) {
        gravity_static::Field field;
        field.halo_strength     = 3.0;
        field.halo_scale_radius = 0.1;
        Vec position{};
        for (int d = 0; d < config::dim; d++)
            position[d] = 0.5;
        position[1]    = 0.8;
        const double x = 0.3 / 0.1;
        CHECK(acceleration_at(field, position)[1] ==
              doctest::Approx(-3.0 / (0.3 * 0.3) * (std::log(1.0 + x) - x / (1.0 + x))));
    }
}
