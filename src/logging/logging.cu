//  Logging module: implementation of logging.h

#include "logging/logging.h"

#include "mpi/mpi.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <unistd.h>

namespace logging {

    /* ---- constants and helpers ---- */

    namespace {

        constexpr int MAX_LINE_LENGTH        = 1024;   // max length of a message
        constexpr int COLUMN_OF_ALIGNED_TEXT = 12;     // column where aligned text of labelled messages starts

        bool text_is_aligned = false; // set by align_labelled_text

        // helpers (defined at end of file)
        void print_line(FILE* stream, bool with_rank, const char* format, va_list args);

    } // namespace

    /* ---- print ---- */

    // print message from rank 0
    void print(const char* format, ...) {

        // only rank 0 prints
        if (!mpi::is_root()) return;

        // print line
        va_list args;
        va_start(args, format);
        print_line(stdout, false, format, args);
        va_end(args);
    }

    // print message from this rank (caller adds the rank to the message)
    void print_from_this_rank(const char* format, ...) {

        va_list args;
        va_start(args, format);
        print_line(stdout, false, format, args);
        va_end(args);
    }

    // print warning from rank 0 (orange on a terminal, does not stop the run)
    void warn(const char* format, ...) {

        // only rank 0 prints
        if (!mpi::is_root()) return;

        // format message
        char    text[MAX_LINE_LENGTH];
        va_list args;
        va_start(args, format);
        std::vsnprintf(text, sizeof text, format, args);
        va_end(args);

        // print in orange only on a terminal (log files of batch jobs stay plain text)
        if (isatty(fileno(stdout))) {
            std::fprintf(stdout, "\033[38;5;208m%s\033[0m\n", text);
        } else {
            std::fprintf(stdout, "%s\n", text);
        }
        std::fflush(stdout);
    }

    // print message from rank 0 with "label:" in front
    void print_labelled(const char* label, const char* format, ...) {

        // only rank 0 prints
        if (!mpi::is_root()) return;

        // format message
        char    text[MAX_LINE_LENGTH];
        va_list args;
        va_start(args, format);
        std::vsnprintf(text, sizeof text, format, args);
        va_end(args);

        // spaces after "label:" (fill up to the aligned column if set)
        const int label_with_colon = (int)std::strlen(label) + 1;
        const int spaces           = text_is_aligned ? std::max(1, COLUMN_OF_ALIGNED_TEXT - label_with_colon) : 1;

        // print line
        std::fprintf(stdout, "%s:%*s%s\n", label, spaces, "", text);
        std::fflush(stdout);
    }

    // align text of all following labelled messages in one column
    void align_labelled_text() {
        text_is_aligned = true;
    }

    /* ---- format ---- */

    // format seconds as hh:mm:ss (rounded to seconds, negative as zero)
    std::string hours_minutes_seconds(double seconds) {

        const long long total = (long long)(std::max(seconds, 0.0) + 0.5); // whole seconds
        char            text[64];
        std::snprintf(text, sizeof text, "%02lld:%02lld:%02lld", total / 3600, (total % 3600) / 60, total % 60);
        return std::string(text);
    }

    /* ---- stop run ---- */

    // print error from this rank and stop all ranks
    void stop_run(const char* format, ...) {

        // print error with rank
        va_list args;
        va_start(args, format);
        print_line(stderr, true, format, args);
        va_end(args);

        // stop all ranks
        mpi::stop_all_ranks();
    }

    /* ---- helpers ---- */

    namespace {

        // print whole line at once (so lines of different ranks do not mix)
        void print_line(FILE* stream, bool with_rank, const char* format, va_list args) {

            // format message
            char message[MAX_LINE_LENGTH];
            std::vsnprintf(message, sizeof message, format, args);

            // print with or without rank
            if (with_rank) {
                std::fprintf(stream, "[rank %d] %s\n", mpi::rank(), message);
            } else {
                std::fprintf(stream, "%s\n", message);
            }
            std::fflush(stream);
        }

    } // namespace

} // namespace logging
