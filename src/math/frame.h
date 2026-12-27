#pragma once

//  Math module: implementation of the orthonormal frame

#include <cmath>

constexpr double NEARLY_ALONG_Z = 1e-12;   // below this squared x-y length, the normal counts as along z

// calc frame with normal along direction
HD inline Frame frame_around(const Vec& direction) {

    // normal (unit length)
    Frame frame{};
    frame.normal = (1.0 / sqrt(norm2(direction))) * direction;

    // 1st tangent: normal turned by 90 degrees in the x-y plane (x axis if normal is along z)
    const Vec&   n        = frame.normal;
    const double in_plane = n[0] * n[0] + n[1] * n[1]; // squared length of normal in x-y plane
    if (in_plane > NEARLY_ALONG_Z) {
        const double one_over_length = 1.0 / sqrt(in_plane);
        frame.tangent[0][0]          = -n[1] * one_over_length;
        frame.tangent[0][1]          = n[0] * one_over_length;
    } else {
        frame.tangent[0][0] = 1.0;
    }

    // 2nd tangent (3D only): normal x 1st tangent
    if constexpr (config::dim == 3) frame.tangent[config::dim - 2] = cross(n, frame.tangent[0]);

    return frame;
}
