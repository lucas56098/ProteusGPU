#pragma once

//  Keys module: implementation of Hilbert keys

#include "morton.h"

namespace keys {

    /* ---- constants and helpers ---- */

    constexpr int          BOX_BITS      = GRID_BITS - 1;          // bits per axis in the box (half of the grid)
    constexpr unsigned int LAST_BOX_CELL = (1u << BOX_BITS) - 1;   // last grid cell in the box
    static_assert(BOX_BITS == HILBERT_LEVELS, "a cube of the last level is one cell of the grid");

    // helpers (defined at end of file)
    HD inline uint64_t hilbert_index(unsigned int cell[config::dim], int bits);
    HD inline unsigned int box_cell(double x);

    /* ---- Hilbert keys ---- */

    // calc Hilbert key of a point in [0, 1)
    HD inline uint64_t hilbert_key(const Vec& p) {

        // grid cell of the point in the box
        unsigned int cell[config::dim];
        for (int d = 0; d < config::dim; d++)
            cell[d] = box_cell(p[d]);

        return hilbert_index(cell, BOX_BITS);
    }

    // calc first and last Hilbert key of a cube (side 2^-level, corner at corner * 2^-level)
    HD inline void hilbert_keys_of_cube(int level, const unsigned int* corner, uint64_t* first, uint64_t* last) {

        // number of key bits below the level of the cube
        const int unused_bits = config::dim * (HILBERT_LEVELS - level);

        // copy corner (hilbert_index changes it)
        unsigned int cell[config::dim];
        for (int d = 0; d < config::dim; d++)
            cell[d] = corner[d];

        // first key: index of the cube, shifted up; last key: first key + all lower bits set
        *first = (level == 0) ? 0 : hilbert_index(cell, level) << unused_bits;
        *last  = *first + ((1ull << unused_bits) - 1);
    }

    /* ---- helpers ---- */

    // calc Hilbert index of a grid cell with given bits per axis (Skilling 2004, changes cell)
    HD inline uint64_t hilbert_index(unsigned int cell[config::dim], int bits) {

        const unsigned int highest_bit = 1u << (bits - 1);

        // Skilling's AxesToTranspose: from the highest bit down, invert or exchange the lower bits
        for (unsigned int bit = highest_bit; bit > 1; bit >>= 1) {
            const unsigned int lower_bits = bit - 1;
            for (int d = 0; d < config::dim; d++) {
                if (cell[d] & bit) {
                    cell[0] ^= lower_bits;
                } else {
                    const unsigned int exchange = (cell[0] ^ cell[d]) & lower_bits;
                    cell[0] ^= exchange;
                    cell[d] ^= exchange;
                }
            }
        }

        // Gray code
        for (int d = 1; d < config::dim; d++)
            cell[d] ^= cell[d - 1];
        unsigned int flip = 0;
        for (unsigned int bit = highest_bit; bit > 1; bit >>= 1)
            if (cell[config::dim - 1] & bit) flip ^= bit - 1;
        for (int d = 0; d < config::dim; d++)
            cell[d] ^= flip;

        // interleave bits of all axes into the index (highest bit first)
        uint64_t index = 0;
        for (int b = bits - 1; b >= 0; b--)
            for (int d = 0; d < config::dim; d++)
                index = (index << 1) | ((cell[d] >> b) & 1u);

        return index;
    }

    // get grid cell of x in the box (edge cells outside [0, 1))
    HD inline unsigned int box_cell(double x) {

        const unsigned int cell = grid_cell(x);
        if (cell < CELLS_BELOW_BOX) return 0;
        return (cell - CELLS_BELOW_BOX > LAST_BOX_CELL) ? LAST_BOX_CELL : cell - CELLS_BELOW_BOX;
    }

} // namespace keys
