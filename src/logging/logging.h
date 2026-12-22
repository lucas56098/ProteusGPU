#pragma once

//  Logging module:
//      - prints messages, warnings and labelled lines
//      - stops the run on errors
//      - messages start with the part of the run they are about (e.g. "VORONOI: ...")

#include <string>

namespace logging {

    /* ---- print ---- */

    // print message from rank 0
    void print(const char* format, ...) __attribute__((format(printf, 1, 2)));

    // print message from this rank (caller adds the rank to the message)
    void print_from_this_rank(const char* format, ...) __attribute__((format(printf, 1, 2)));

    // print warning from rank 0 (orange on a terminal, does not stop the run)
    void warn(const char* format, ...) __attribute__((format(printf, 1, 2)));

    // print message from rank 0 with "label:" in front
    void print_labelled(const char* label, const char* format, ...) __attribute__((format(printf, 2, 3)));

    // align text of all following labelled messages in one column
    void align_labelled_text();

    /* ---- format ---- */

    // format seconds as hh:mm:ss (rounded to seconds, negative as zero)
    std::string hours_minutes_seconds(double seconds);

    /* ---- stop run ---- */

    // print error from this rank and stop all ranks
    [[noreturn]] void stop_run(const char* format, ...) __attribute__((format(printf, 1, 2)));

} // namespace logging
