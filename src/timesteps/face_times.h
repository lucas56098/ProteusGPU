#pragma once

//  Timesteps module: implementation of face times and step times

namespace timesteps {

    /* ---- work and face times ---- */

    // get flux times of a face in this half
    HD inline FaceTimes face_times(const StepPointers& steps, int cell, int neighbour, Half half) {

        if constexpr (!config::individual_timesteps) { // one step: half of the top step per half
            const int    ticks_open          = TICKS_PER_TOP_STEP;
            const int    ticks_of_half       = (half == Half::first) ? ticks_open / 2 : ticks_open - ticks_open / 2;
            const double since_start_of_both = since_start(steps, cell);
            return FaceTimes{(double)ticks_of_half * steps.tick_length, since_start_of_both, since_start_of_both};
        } else { // individual timesteps
            // face is planned open from the later start to the earlier planned end
            const int    start_of_cell      = steps.start[cell];
            const int    start_of_neighbour = steps.start[neighbour];
            const int    opened             = (start_of_cell > start_of_neighbour) ? start_of_cell : start_of_neighbour;
            const int    planned_close      = (steps.planned_end[cell] < steps.planned_end[neighbour])
                                                  ? steps.planned_end[cell]
                                                  : steps.planned_end[neighbour];
            const double half_of_plan       = 0.5 * (double)(planned_close - opened);

            // 1st half when it opens: half of the plan
            double ticks = 0.0;
            if (half == Half::first && (start_of_cell == steps.tick || start_of_neighbour == steps.tick)) {
                ticks = half_of_plan;
            }

            // 2nd half when it closes: rest of the time it was open (>= 0)
            if (half == Half::second && (steps.end[cell] == steps.tick || steps.end[neighbour] == steps.tick)) {
                ticks = fmax((double)(steps.tick - opened) - half_of_plan, 0.0);
            }

            return FaceTimes{ticks * steps.tick_length, since_start(steps, cell), since_start(steps, neighbour)};
        }
    }

    // get time since step start of a cell
    HD inline double since_start(const StepPointers& steps, int cell) {

        if constexpr (!config::individual_timesteps) {
            return (double)steps.tick * steps.tick_length;
        } else {
            return (double)(steps.tick - steps.start[cell]) * steps.tick_length;
        }
    }

    // get planned step length of a cell
    HD inline double planned_length_of_step(const StepPointers& steps, int cell) {

        if constexpr (!config::individual_timesteps) {
            return (double)TICKS_PER_TOP_STEP * steps.tick_length;
        } else {
            return (double)(steps.planned_end[cell] - steps.start[cell]) * steps.tick_length;
        }
    }

    // get start tick of the step of a cell
    HD inline int start_of_step(const StepPointers& steps, int cell) {

        if constexpr (!config::individual_timesteps) {
            return 0;
        } else {
            return steps.start[cell];
        }
    }

} // namespace timesteps
