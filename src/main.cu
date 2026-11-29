/*=========================================================================
        _____           _                    _____ _____  _    _
       |  __ \         | |                  / ____|  __ \| |  | |
       | |__) | __ ___ | |_ ___ _   _ ___  | |  __| |__) | |  | |
       |  ___/ '__/ _ \| __/ _ \ | | / __| | | |_ |  ___/| |  | |
       | |   | | | (_) | ||  __/ |_| \__ \ | |__| | |    | |__| |
       |_|   |_|  \___/ \__\___|\__,_|___/  \_____|_|     \____/

       GPU-accelerated moving mesh hydrodynamics for astrophysics
===========================================================================
Version: 0.8
Authors: Lucas Schleuss (MPA Garching), Dylan Nelson (ITA Heidelberg)
===========================================================================*/

#include "integrator/integrator.h"
#include "mpi/mpi.h"
#include "setup/setup.h"
#include "simulation/simulation.h"
#include "timers/timers.h"
#include <cstdlib>

int main(int argc, char* argv[]) {
    mpi::init(&argc, &argv);
    {
        const timers::Scope total("TOTAL");

        simulation::Simulation sim;
        setup::begrun(argc, argv, sim);

        integrator::run(sim);

        setup::endrun(sim);
    }
    mpi::finalize();
    return EXIT_SUCCESS;
}
