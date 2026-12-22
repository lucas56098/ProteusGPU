/*=========================================================================
                  _____           _
                 |  __ \         | |
                 | |__) | __ ___ | |_ ___ _   _ ___
                 |  ___/ '__/ _ \| __/ _ \ | | / __|
                 | |   | | | (_) | ||  __/ |_| \__ \
                 |_|   |_|  \___/ \__\___|\__,_|___/

       GPU-accelerated moving mesh hydrodynamics for astrophysics
===========================================================================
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
        if (setup::init(argc, argv, sim)) {
            integrator::run(sim);
            setup::finish(sim);
        }
    }
    mpi::finalize();
    return EXIT_SUCCESS;
}
