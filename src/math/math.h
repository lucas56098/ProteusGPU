#pragma once

//  Math module:
//      - vector (dim components) and its operations
//      - orthonormal frame around a direction (normal + tangents)
//      - math functions with the same bits on CPU and GPU
//      - periodic unit box (nearest image, wrapping, rounding)

#include "config/config.h"

/* ---- vector ---- */

// stores a vector with dim components
struct Vec {
    double c[config::dim];

    // get component d
    HD double& operator[](int d) { return c[d]; }
    HD double operator[](int d) const { return c[d]; }
};

// vector arithmetic (component by component)
HD inline Vec operator+(Vec a, const Vec& b);
HD inline Vec operator-(Vec a, const Vec& b);
HD inline Vec operator-(Vec a);
HD inline Vec operator*(double s, Vec a);
HD inline Vec operator*(Vec a, double s);
HD inline Vec operator/(Vec a, double s);
HD inline Vec& operator+=(Vec& a, const Vec& b);
HD inline Vec& operator-=(Vec& a, const Vec& b);

// dot product, cross product (3D only) and squared length
HD inline double dot(const Vec& a, const Vec& b);
HD inline Vec cross(const Vec& a, const Vec& b);
HD inline double norm2(const Vec& a);

/* ---- frame ---- */

// stores orthonormal frame (normal + tangents)
struct Frame {
    Vec normal;
    Vec tangent[config::dim - 1];
};

// calc frame with normal along direction
HD inline Frame frame_around(const Vec& direction);

/* ---- math functions ---- */

// math functions with the same bits on CPU and GPU
HD inline double cube_root(double x);
HD inline double natural_log(double x);
HD inline double exponential(double x);
HD inline double power(double base, double exponent);
HD inline void sin_cos_of_turns(double turns, double& sine, double& cosine); // of the angle 2 pi turns

// calc radius of a ball with given volume (2D: disc with given area)
HD inline double radius_of_ball(double volume);

/* ---- periodic box ---- */

// calc a - b to the nearest periodic image
HD inline Vec periodic_difference(const Vec& a, const Vec& b);

// wrap point into the box (and round to box precision)
HD inline Vec wrapped_into_box(const Vec& p);

// round point to box precision (so adding +-1 is exact)
HD inline Vec rounded_to_box_precision(Vec p);

// implementation
#include "frame.h"
#include "functions.h"
#include "periodic.h"
#include "vector.h"
