// config: every constexpr flag matches its switch in Config.sh.

#include "config/config.h"
#include "doctest.h"

TEST_CASE("config::dim matches dim_2D or dim_3D") {
#ifdef dim_2D
    CHECK(config::dim == 2);
#endif
#ifdef dim_3D
    CHECK(config::dim == 3);
#endif
}

TEST_CASE("config::use_gpu matches CUDA") {
#ifdef CUDA
    CHECK(config::use_gpu);
#else
    CHECK_FALSE(config::use_gpu);
#endif
}

TEST_CASE("config::use_mpi matches USE_MPI") {
#ifdef USE_MPI
    CHECK(config::use_mpi);
#else
    CHECK_FALSE(config::use_mpi);
#endif
}

TEST_CASE("config::use_openmp matches USE_OPENMP") {
#ifdef USE_OPENMP
    CHECK(config::use_openmp);
#else
    CHECK_FALSE(config::use_openmp);
#endif
}

TEST_CASE("config::gravity_static matches GRAVITY_STATIC, and makes source terms") {
#ifdef GRAVITY_STATIC
    CHECK(config::gravity_static);
    CHECK(config::has_sources);
#else
    CHECK_FALSE(config::gravity_static);
#endif
}

TEST_CASE("config::gravity_static_* match their switches") {
#ifdef GRAVITY_STATIC_AXIS
    CHECK(config::gravity_static_axis);
#else
    CHECK_FALSE(config::gravity_static_axis);
#endif
#ifdef GRAVITY_STATIC_NFW
    CHECK(config::gravity_static_nfw);
#else
    CHECK_FALSE(config::gravity_static_nfw);
#endif
#ifdef GRAVITY_STATIC_HERNQUIST
    CHECK(config::gravity_static_hernquist);
#else
    CHECK_FALSE(config::gravity_static_hernquist);
#endif
#ifdef GRAVITY_STATIC_SMBH
    CHECK(config::gravity_static_smbh);
#else
    CHECK_FALSE(config::gravity_static_smbh);
#endif
}
