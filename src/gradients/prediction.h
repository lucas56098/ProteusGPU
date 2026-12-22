#pragma once

//  Gradients module: implementation of load, store and prediction of gradients.h

namespace gradients {

    // helpers (defined at end of file)
    HD inline gas::Primitive rate_of_change(const gas::Primitive& w, const Gradient& gradient);

    /* ---- load and store ---- */

    // load gradients of a cell from the arrays
    HD inline Gradient load(const GradientPointers& gradients, int cell) {

        Gradient value;
        value.density = gradients.density[cell];
        for (int d = 0; d < config::dim; d++)
            value.velocity[d] = gradients.velocity[d][cell];
        value.pressure = gradients.pressure[cell];
        value.anchor   = gradients.anchor[cell];

        return value;
    }

    // store gradients of a cell into the arrays
    HD inline void store(const GradientPointers& gradients, int cell, const Gradient& value) {

        gradients.density[cell] = value.density;
        for (int d = 0; d < config::dim; d++)
            gradients.velocity[d][cell] = value.velocity[d];
        gradients.pressure[cell] = value.pressure;
        gradients.anchor[cell]   = value.anchor;
    }

    /* ---- prediction ---- */

    // predict primvars at a point and dt later (keeps w if density or pressure would get <= 0)
    HD inline gas::Primitive predicted(const gas::Primitive& w,
                                       const Gradient&       gradient,
                                       const Vec&            from_anchor,
                                       double                dt) {

        // predict in space
        gas::Primitive w_predicted;
        w_predicted.density = w.density + dot(gradient.density, from_anchor);
        for (int d = 0; d < config::dim; d++)
            w_predicted.velocity[d] = w.velocity[d] + dot(gradient.velocity[d], from_anchor);
        w_predicted.pressure = w.pressure + dot(gradient.pressure, from_anchor);

        // predict in time
        if (dt != 0.0) {
            const gas::Primitive rate = rate_of_change(w, gradient);
            w_predicted.density += dt * rate.density;
            w_predicted.velocity += dt * rate.velocity;
            w_predicted.pressure += dt * rate.pressure;
        }

        // return prediction (or w if density or pressure not positive)
        return (w_predicted.density > 0.0 && w_predicted.pressure > 0.0) ? w_predicted : w;
    }

    /* ---- helpers ---- */

    // calc time derivative of primvars (from Euler equations)
    HD inline gas::Primitive rate_of_change(const gas::Primitive& w, const Gradient& gradient) {

        // velocity divergence
        double divergence = 0.0;
        for (int d = 0; d < config::dim; d++)
            divergence += gradient.velocity[d][d];

        // time derivatives
        gas::Primitive rate;
        if constexpr (config::moving_mesh) { // moving mesh: without v * grad (gas motion is in from_anchor)
            rate.density = -w.density * divergence;
            for (int d = 0; d < config::dim; d++)
                rate.velocity[d] = -gradient.pressure[d] / w.density;
            rate.pressure = -config::adiabatic_index * w.pressure * divergence;
        } else { // static mesh: with v * grad
            rate.density = -(dot(w.velocity, gradient.density) + w.density * divergence);
            for (int d = 0; d < config::dim; d++)
                rate.velocity[d] = -dot(w.velocity, gradient.velocity[d]) - gradient.pressure[d] / w.density;
            rate.pressure = -(dot(w.velocity, gradient.pressure) + config::adiabatic_index * w.pressure * divergence);
        }

        return rate;
    }

} // namespace gradients
