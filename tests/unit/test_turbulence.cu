// turbulence: the deviates, the modes and their OU process on the CPU, and the field they give; the sine and cosine
// of turns it takes.

#include "doctest.h"
#include "turbulence/turbulence.h"

#include <cmath>
#include <vector>

namespace {

    turbulence::Parameters parameters_with(double sol_weight, long steps_per_turnover = 50) {
        turbulence::Parameters p;
        p.velocity           = 0.5;
        p.alpha_corr         = 2.5;
        p.sol_weight         = sol_weight;
        p.steps_per_turnover = steps_per_turnover;
        p.random_seed        = 42;
        return p;
    }

    Vec ones() {
        Vec v{};
        for (int d = 0; d < config::dim; d++)
            v[d] = 1.0;
        return v;
    }

    // a driving after some OU steps, and its modes
    struct Field {
        turbulence::Driving           driving;
        std::vector<turbulence::Mode> modes;
        turbulence::Pattern pattern() const { return turbulence::Pattern{modes.data(), (int)modes.size(), Vec{}}; }
    };

    Field field_of(double sol_weight, long steps) {
        Field field;
        field.driving.set_up(parameters_with(sol_weight));
        field.driving.advance_to(steps);
        field.modes = field.driving.modes(ones());
        return field;
    }

    Vec point(double x, double y, double z) {
        Vec p{};
        p[0] = x;
        p[1] = y;
        if constexpr (config::dim == 3) p[2] = z;
        return p;
    }

    // d a_i / d x_j by central differences
    double derivative(const turbulence::Pattern& pattern, const Vec& at, int i, int j) {
        const double h     = 1e-5;
        Vec          ahead = at, behind = at;
        ahead[j] += h;
        behind[j] -= h;
        return (turbulence::acceleration(pattern, ahead)[i] - turbulence::acceleration(pattern, behind)[i]) / (2.0 * h);
    }

    // the largest |d a_i / d x_j| over the points, the scale of the derivatives
    double largest_derivative(const turbulence::Pattern& pattern, const std::vector<Vec>& points) {
        double largest = 0.0;
        for (const Vec& at : points)
            for (int i = 0; i < config::dim; i++)
                for (int j = 0; j < config::dim; j++)
                    largest = fmax(largest, fabs(derivative(pattern, at, i, j)));
        return largest;
    }

    std::vector<Vec> some_points() {
        std::vector<Vec> points;
        for (int i = 0; i < 20; i++)
            points.push_back(point(0.037 + 0.047 * i, 0.91 - 0.043 * i, 0.5 + 0.021 * i));
        return points;
    }

} // namespace

TEST_CASE("turbulence: sin_cos_of_turns is the sine and cosine of 2 pi turns") {
    double largest_error = 0.0;
    for (int i = -20000; i <= 20000; i++) {
        const double turns = i * 4.5e-4 + 1e-7;
        double       sine, cosine;
        sin_cos_of_turns(turns, sine, cosine);
        largest_error = fmax(largest_error, fabs(sine - std::sin(2.0 * M_PI * turns)));
        largest_error = fmax(largest_error, fabs(cosine - std::cos(2.0 * M_PI * turns)));
    }
    CHECK(largest_error < 1e-14);
    double sine, cosine;
    sin_cos_of_turns(0.25, sine, cosine);
    CHECK(sine == 1.0);
    CHECK(fabs(cosine) < 1e-16);
    sin_cos_of_turns(-3.0, sine, cosine);
    CHECK(sine == 0.0);
    CHECK(cosine == 1.0);
}

TEST_CASE("turbulence: the normal deviates have zero mean and unit variance, and repeat for the same key") {
    const int n   = 400000;
    double    sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < n; i++) {
        const double g = turbulence::normal_deviate(7, 3, (uint64_t)i);
        CHECK(std::isfinite(g));
        sum += g;
        sum2 += g * g;
    }
    CHECK(fabs(sum / n) < 0.01);
    CHECK(sum2 / n == doctest::Approx(1.0).epsilon(0.01));
    CHECK(turbulence::normal_deviate(7, 3, 11) == turbulence::normal_deviate(7, 3, 11));
    CHECK(turbulence::normal_deviate(7, 3, 11) != turbulence::normal_deviate(8, 3, 11));
    CHECK(turbulence::normal_deviate(7, 3, 11) != turbulence::normal_deviate(7, 4, 11));
}

TEST_CASE("turbulence: the modes of the shell 1 <= |n| <= 3") {
    turbulence::Driving driving;
    driving.set_up(parameters_with(0.5));
    // the paraboloid is zero on |n| = 1 and |n| = 3, which leaves those modes out of the sum, not out of N
    const int in_shell = (config::dim == 3) ? 122 : 28;
    int       expected = in_shell;
    if constexpr (!config::turbulence_spectrum_band) expected = (config::dim == 3) ? 86 : 20;
    CHECK(driving.n_modes() == expected);
    CHECK(driving.n_in_shell() == in_shell);
    // T = L / (k_driv V), and sigma = sqrt((alpha_corr V)^3 / T) / N
    CHECK(driving.turnover_time() == doctest::Approx(1.0));
    CHECK(driving.length_of_a_step() / 0.02 == doctest::Approx(1.0).epsilon(1e-14));
    CHECK(driving.sigma() * in_shell / std::pow(1.25, 1.5) == doctest::Approx(1.0).epsilon(1e-14));
    // the modes come in pairs n and -n
    const std::vector<Vec>& wave = driving.wave_numbers();
    for (const Vec& n : wave) {
        int pairs = 0;
        for (const Vec& m : wave)
            pairs += (norm2(n + m) == 0.0);
        CHECK(pairs == 1);
    }
}

TEST_CASE("turbulence: the OU process starts at zero, and replaying it gives the same pattern") {
    turbulence::Driving step_by_step, replayed;
    step_by_step.set_up(parameters_with(0.5));
    replayed.set_up(parameters_with(0.5));
    for (double x : step_by_step.process())
        CHECK(x == 0.0);
    for (long s = 1; s <= 37; s++)
        step_by_step.advance_to(s);
    replayed.advance_to(37);
    CHECK(replayed.step() == 37);
    CHECK(replayed.process() == step_by_step.process());
    // going back starts again from step 0
    replayed.advance_to(5);
    turbulence::Driving fresh;
    fresh.set_up(parameters_with(0.5));
    fresh.advance_to(5);
    CHECK(replayed.process() == fresh.process());
}

TEST_CASE("turbulence: the OU process has the variance sigma^2 times that of the projection") {
    // one OU step per turnover time, so the steps are nearly independent
    turbulence::Driving driving;
    const double        zeta = 0.5;
    driving.set_up(parameters_with(zeta, 1));
    driving.advance_to(50); // past the start from zero
    double sum2 = 0.0;
    long   n    = 0;
    for (long s = 51; s <= 1050; s++) {
        driving.advance_to(s);
        for (double x : driving.process()) {
            sum2 += x * x;
            n++;
        }
    }
    const double D        = config::dim;
    const double expected = driving.sigma() * driving.sigma() * (1.0 - 2.0 * zeta + D * zeta * zeta) / D;
    CHECK(sum2 / n / expected == doctest::Approx(1.0).epsilon(0.03));
}

TEST_CASE("turbulence: the OU process has the time correlation exp(-tau / T)") {
    // the correlation of the state at OU steps s and s + lag over a long run, from the stationary state on
    const int           steps_per_turnover = 50;
    const int           lags[]             = {1, 25, 50, 100};
    const int           longest            = 100;
    turbulence::Driving driving;
    driving.set_up(parameters_with(0.5, steps_per_turnover));
    driving.advance_to(5 * steps_per_turnover);
    std::vector<std::vector<double>> past;
    double                           product[4] = {0, 0, 0, 0}, square[4] = {0, 0, 0, 0};
    for (long s = 1; s <= 200 * steps_per_turnover; s++) {
        driving.advance_to(driving.step() + 1);
        past.push_back(driving.process());
        if ((int)past.size() > longest + 1) past.erase(past.begin());
        if ((int)past.size() <= longest) continue;
        const std::vector<double>& now = past.back();
        for (int l = 0; l < 4; l++) {
            const std::vector<double>& then = past[past.size() - 1 - lags[l]];
            for (size_t i = 0; i < now.size(); i++) {
                product[l] += now[i] * then[i];
                square[l] += then[i] * then[i];
            }
        }
    }
    for (int l = 0; l < 4; l++) {
        const double expected = std::exp(-(double)lags[l] / steps_per_turnover);
        CHECK(product[l] / square[l] == doctest::Approx(expected).epsilon(0.03).scale(1.0));
    }
}

TEST_CASE("turbulence: the power of the field along k is the compressive share of the projection") {
    // per mode, the power of the field of n along n against that across it, over nearly independent OU steps
    for (double zeta : {0.0, 0.3, 0.5, 0.8, 1.0}) {
        turbulence::Driving driving;
        driving.set_up(parameters_with(zeta, 1));
        driving.advance_to(20);
        double along = 0.0, total = 0.0;
        for (long s = 21; s <= 420; s++) {
            driving.advance_to(s);
            for (const turbulence::Mode& mode : driving.modes(ones())) {
                const double n2 = norm2(mode.n);
                for (const Vec& part : {mode.along_cos, mode.along_sin}) {
                    along += dot(mode.n, part) * dot(mode.n, part) / n2;
                    total += norm2(part);
                }
            }
        }
        const double D        = config::dim;
        const double expected = (1.0 - zeta) * (1.0 - zeta) / (1.0 - 2.0 * zeta + D * zeta * zeta);
        CHECK(driving.compressive_share() == doctest::Approx(expected));
        CHECK(along / total == doctest::Approx(expected).epsilon(0.02).scale(1.0));
    }
}

TEST_CASE("turbulence: the power of each shell is that of the spectrum") {
    // the mean power of the modes of each |n|, over nearly independent OU steps, divided by A^2, is the same for every
    // shell; and A is that of the spectrum
    const turbulence::Parameters p = parameters_with(0.5, 1);
    turbulence::Driving          driving;
    driving.set_up(p);
    const std::vector<double>& spectral = driving.spectral_amplitudes();
    const std::vector<Vec>&    wave     = driving.wave_numbers();
    const double               exponent = 0.5 * (config::dim - 1);
    for (size_t m = 0; m < wave.size(); m++) {
        const double length = sqrt(norm2(wave[m]));
        double       expected;
        if constexpr (config::turbulence_spectrum_band) {
            expected = std::pow(p.k_min / length, exponent);
        } else {
            const double from_peak = (length - p.k_driv) / (p.k_max - p.k_min);
            expected = std::sqrt(1.0 - 4.0 * from_peak * from_peak) * std::pow(p.k_driv / length, exponent);
        }
        CHECK(spectral[m] == doctest::Approx(expected).epsilon(1e-14));
    }

    std::vector<double> power(wave.size(), 0.0);
    driving.advance_to(20);
    const long samples = 2000;
    for (long s = 1; s <= samples; s++) {
        driving.advance_to(driving.step() + 1);
        const std::vector<turbulence::Mode> modes = driving.modes(ones());
        for (size_t m = 0; m < wave.size(); m++)
            power[m] += norm2(modes[m].along_cos) + norm2(modes[m].along_sin);
    }
    // the shells by |n|^2, a whole number
    const double D = config::dim, zeta = p.sol_weight;
    // each part of a mode is norm A times a vector of variance sigma^2 (1 - 2 zeta + dim zeta^2)
    const double expected_per_A2 = 2.0 * driving.normalisation() * driving.normalisation() * driving.sigma() *
                                   driving.sigma() * (1.0 - 2.0 * zeta + D * zeta * zeta);
    for (int n2 = 1; n2 <= 9; n2++) {
        double sum   = 0.0;
        int    count = 0;
        for (size_t m = 0; m < wave.size(); m++) {
            if ((int)std::lround(norm2(wave[m])) != n2) continue;
            sum += power[m] / samples / (spectral[m] * spectral[m]);
            count++;
        }
        if (count == 0) continue;
        CAPTURE(n2);
        CHECK(sum / count / expected_per_A2 == doctest::Approx(1.0).epsilon(0.03));
    }
}

TEST_CASE("turbulence: the rms of the field does not depend on the solenoidal weight") {
    // <|a|^2> over the box and nearly independent OU steps is 36 sigma^2 sum A^2 / dim for every zeta
    std::vector<Vec> points;
    const int        per_side = 6;
    for (int i = 0; i < per_side; i++)
        for (int j = 0; j < per_side; j++)
            for (int k = 0; k < (config::dim == 3 ? per_side : 1); k++)
                points.push_back(point((i + 0.31) / per_side, (j + 0.67) / per_side, (k + 0.13) / per_side));
    for (double zeta : {0.0, 0.5, 1.0}) {
        turbulence::Driving driving;
        driving.set_up(parameters_with(zeta, 1));
        driving.advance_to(20);
        double sum   = 0.0;
        long   count = 0;
        for (long s = 21; s <= 2020; s++) {
            driving.advance_to(s);
            const std::vector<turbulence::Mode> modes = driving.modes(ones());
            const turbulence::Pattern           pattern{modes.data(), (int)modes.size(), Vec{}};
            for (const Vec& at : points) {
                sum += norm2(turbulence::acceleration(pattern, at));
                count++;
            }
        }
        double sum_A2 = 0.0;
        for (double A : driving.spectral_amplitudes())
            sum_A2 += A * A;
        const double D        = config::dim;
        const double expected = 36.0 * driving.sigma() * driving.sigma() * sum_A2 / D;
        CAPTURE(zeta);
        CHECK(sum / count / expected == doctest::Approx(1.0).epsilon(0.03));
    }
}

TEST_CASE("turbulence: the rate of the other sources, and the rate before over a top step too short") {
    const double ou_step = 2.28467e-4, mass = 1.0e4, rate_before = -1.5e6;
    const double shortest = turbulence::SHORTEST_TOP_STEP_FOR_RATE * ou_step;

    // a top step of an OU step, or as short as allowed: the change over its length
    for (double length : {ou_step, 0.05 * ou_step, shortest}) {
        const double by_others = rate_before * mass * length * 1.1;
        CAPTURE(length);
        CHECK(turbulence::rate_of_others_over(by_others, mass, length, ou_step, rate_before) ==
              doctest::Approx(1.1 * rate_before).epsilon(1e-14));
    }

    // a sliver before time_end, with rounding noise for the change: the rate before, not noise over 1.6e-16
    for (double length : {1.6e-16, 0.0, std::nextafter(shortest, 0.0)}) {
        CAPTURE(length);
        CHECK(turbulence::rate_of_others_over(0.13, mass, length, ou_step, rate_before) == rate_before);
    }
}

TEST_CASE("turbulence: the pattern of a time is exact at the starts of the patterns") {
    for (double velocity : {0.5, 0.7, 0.3, 42.78}) {
        for (long steps_per_turnover : {50L, 10L, 7L}) {
            turbulence::Parameters p = parameters_with(0.5, steps_per_turnover);
            p.velocity               = velocity;
            turbulence::Driving driving;
            driving.set_up(p);
            int wrong = 0;
            for (long s = 0; s <= 100000; s++) {
                const double start = driving.time_of_step(s);
                wrong += (driving.step_of(start) != s);
                if (s > 0) wrong += (driving.step_of(std::nextafter(start, 0.0)) != s - 1);
            }
            CAPTURE(velocity);
            CAPTURE(steps_per_turnover);
            CHECK(wrong == 0);
        }
    }
}

TEST_CASE("turbulence: the field is periodic in the unit box") {
    const Field               field   = field_of(0.5, 20);
    const turbulence::Pattern pattern = field.pattern();
    for (const Vec& at : some_points()) {
        for (int d = 0; d < config::dim; d++) {
            Vec shifted = at;
            shifted[d] += 1.0;
            const Vec a = turbulence::acceleration(pattern, at);
            const Vec b = turbulence::acceleration(pattern, shifted);
            for (int i = 0; i < config::dim; i++)
                CHECK(b[i] == doctest::Approx(a[i]).epsilon(1e-12).scale(1.0));
        }
    }
}

TEST_CASE("turbulence: solenoidal driving has no divergence, compressive driving no curl") {
    const std::vector<Vec> points = some_points();
    {
        const Field               field   = field_of(1.0, 20);
        const turbulence::Pattern pattern = field.pattern();
        const double              scale   = largest_derivative(pattern, points);
        CHECK(scale > 0.0);
        for (const Vec& at : points) {
            double divergence = 0.0;
            for (int d = 0; d < config::dim; d++)
                divergence += derivative(pattern, at, d, d);
            CHECK(fabs(divergence) < 1e-6 * scale);
        }
    }
    {
        const Field               field   = field_of(0.0, 20);
        const turbulence::Pattern pattern = field.pattern();
        const double              scale   = largest_derivative(pattern, points);
        CHECK(scale > 0.0);
        for (const Vec& at : points)
            for (int i = 0; i < config::dim; i++)
                for (int j = i + 1; j < config::dim; j++)
                    CHECK(fabs(derivative(pattern, at, i, j) - derivative(pattern, at, j, i)) < 1e-6 * scale);
    }
}

TEST_CASE("turbulence: the mean taken off and the amplitude of each component scale the field") {
    Field               field   = field_of(0.5, 20);
    turbulence::Pattern pattern = field.pattern();
    const Vec           at      = point(0.3, 0.6, 0.2);
    const Vec           a       = turbulence::acceleration(pattern, at);
    Vec                 mean{};
    mean[0]      = 0.125;
    pattern.mean = mean;
    CHECK(turbulence::acceleration(pattern, at)[0] == doctest::Approx(a[0] - 0.125));
    Vec twice                                  = ones();
    twice[1]                                   = 2.0;
    const std::vector<turbulence::Mode> scaled = field.driving.modes(twice);
    const turbulence::Pattern           of_scaled{scaled.data(), (int)scaled.size(), Vec{}};
    const Vec                           b = turbulence::acceleration(of_scaled, at);
    CHECK(b[0] == doctest::Approx(a[0]));
    CHECK(b[1] == doctest::Approx(2.0 * a[1]));
}

TEST_CASE("turbulence: random parameters give the shell, a periodic field and the projection") {
    // fixed draws of the wave numbers and the solenoidal weight, among them a k_min below 1e-9 and shells of one |n|
    const double draws[][4] = {{0.5, 1.7, 2.4, 1.0},
                               {1.2, 2.0, 4.3, 0.0},
                               {1e-12, 1.0, 2.0, 1.0},
                               {1.9, 2.0, 2.1, 0.0},
                               {1.5, 3.1, 3.9, 1.0},
                               {0.9, 1.0, 1.1, 0.0}};
    for (const auto& draw : draws) {
        turbulence::Parameters p = parameters_with(draw[3]);
        p.k_min                  = draw[0];
        p.k_driv                 = draw[1];
        p.k_max                  = draw[2];
        turbulence::Driving driving;
        driving.set_up(p);
        // N by brute force: every wave vector n != 0 of the shell
        int       in_shell = 0;
        const int most     = (int)floor(p.k_max + 1e-9);
        for (int i = -most; i <= most; i++)
            for (int j = -most; j <= most; j++)
                for (int k = (config::dim == 3 ? -most : 0); k <= (config::dim == 3 ? most : 0); k++) {
                    const double length = sqrt((double)(i * i + j * j + k * k));
                    if (length > 0.0 && length >= p.k_min - 1e-9 && length <= p.k_max + 1e-9) in_shell++;
                }
        CHECK(driving.n_in_shell() == in_shell);
        CHECK(driving.n_modes() <= in_shell);
        if (driving.n_modes() == 0) continue;
        CHECK(std::isfinite(driving.sigma()));
        driving.advance_to(9);
        const std::vector<turbulence::Mode> modes = driving.modes(ones());
        const turbulence::Pattern           pattern{modes.data(), (int)modes.size(), Vec{}};
        double                              scale = 0.0;
        for (const Vec& at : some_points())
            scale = fmax(scale, sqrt(norm2(turbulence::acceleration(pattern, at))));
        CHECK(scale > 0.0);
        CHECK(std::isfinite(scale));
        for (const Vec& at : some_points()) {
            Vec shifted = at;
            shifted[config::dim - 1] += 1.0;
            const Vec a = turbulence::acceleration(pattern, at), b = turbulence::acceleration(pattern, shifted);
            for (int d = 0; d < config::dim; d++)
                CHECK(fabs(a[d] - b[d]) <= 1e-10 * scale);
        }
        // zeta 1 has no divergence, zeta 0 no curl, relative to the scale of the derivatives
        const double largest = largest_derivative(pattern, some_points());
        for (const Vec& at : some_points()) {
            if (draw[3] == 1.0) {
                double divergence = 0.0;
                for (int d = 0; d < config::dim; d++)
                    divergence += derivative(pattern, at, d, d);
                CHECK(fabs(divergence) <= 1e-6 * largest);
            } else {
                CHECK(fabs(derivative(pattern, at, 0, 1) - derivative(pattern, at, 1, 0)) <= 1e-6 * largest);
            }
        }
    }
}
