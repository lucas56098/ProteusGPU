#pragma once

//  Ghosts module: implementation of the copy functions of ghosts.h

namespace ghosts {

    /* ---- copies to ghost cells ---- */

    // copy fields of cells to their ghost cells (for_each_field calls a function on each cell array)
    template <typename FieldList> void Ghosts::copy_to_ghost_cells(int, FieldList for_each_field) {

        // bytes per cell (all fields together)
        int item_bytes = 0;
        for_each_field([&](auto& field) { item_bytes += (int)sizeof(field[0]); });

        // grow send and receive memory
        values_sent.grow_to_at_least((long)n_cells_sent * item_bytes);
        values_received.grow_to_at_least((long)n_ghost_cells * item_bytes);

        // pack cells sent (one item per cell, each field at a fixed offset)
        int offset = 0;
        for_each_field([&](auto& field) {
            device::pack_into_items(field, cell_sent.data(), n_cells_sent, item_bytes, offset, values_sent);
            offset += (int)sizeof(field[0]);
        });

        // send cells to askers, receive values of ghost cells from owners
        device::exchange_items(
            values_sent.data(), cells_to_askers, values_received.data(), ghost_cells_from_owners, item_bytes);

        // unpack into ghost cells (item i goes to ghost_cell_place_by_owner[i])
        offset = 0;
        for_each_field([&](auto& field) {
            device::unpack_from_items_at(
                values_received, n_ghost_cells, item_bytes, offset, ghost_cell_place_by_owner.data(), field);
            offset += (int)sizeof(field[0]);
        });
    }

    // copy fields only to the new ghost cells of the last give_ghost_cells_to
    template <typename FieldList> void Ghosts::copy_to_new_ghost_cells(FieldList for_each_field) {

        // bytes per cell (all fields together)
        int item_bytes = 0;
        for_each_field([&](auto& field) { item_bytes += (int)sizeof(field[0]); });

        // grow send and receive memory
        values_sent.grow_to_at_least((long)new_to_askers.total * item_bytes);
        values_received.grow_to_at_least((long)new_from_owners.total * item_bytes);

        // pack cells of the new ghost cells (in the order they were asked for)
        int offset = 0;
        for_each_field([&](auto& field) {
            device::pack_into_items(
                field, cell_of_new_asked.data(), new_to_askers.total, item_bytes, offset, values_sent);
            offset += (int)sizeof(field[0]);
        });

        // send cells to askers, receive values of new ghost cells from owners
        device::exchange_items(values_sent.data(), new_to_askers, values_received.data(), new_from_owners, item_bytes);

        // unpack into new ghost cells
        offset = 0;
        for_each_field([&](auto& field) {
            device::unpack_from_items_at(
                values_received, new_from_owners.total, item_bytes, offset, place_of_new_ghost_cell.data(), field);
            offset += (int)sizeof(field[0]);
        });
    }

    // copy fields of active cells to their ghost cells
    template <typename FieldList>
    void Ghosts::copy_active_to_ghost_cells(bool every_cell_is_active, int n_cells, FieldList for_each_field) {

        // all cells active: copy to all ghost cells
        if (every_cell_is_active) {
            copy_to_ghost_cells(n_cells, for_each_field);
            return;
        }

        // bytes per cell (all fields together)
        int item_bytes = 0;
        for_each_field([&](auto& field) { item_bytes += (int)sizeof(field[0]); });

        // grow send and receive memory
        values_sent.grow_to_at_least((long)n_active_cells_sent * item_bytes);
        values_received.grow_to_at_least((long)n_active_ghost_cells * item_bytes);

        // pack active cells sent
        int offset = 0;
        for_each_field([&](auto& field) {
            device::pack_into_items(
                field, active_cell_sent.data(), n_active_cells_sent, item_bytes, offset, values_sent);
            offset += (int)sizeof(field[0]);
        });

        // send cells to askers, receive values from owners (cell and its ghost cells end their step at same tick)
        device::exchange_items(
            values_sent.data(), active_to_askers, values_received.data(), active_from_owners, item_bytes);

        // unpack into active ghost cells
        offset = 0;
        for_each_field([&](auto& field) {
            device::unpack_from_items_at(
                values_received, n_active_ghost_cells, item_bytes, offset, active_ghost_cell.data(), field);
            offset += (int)sizeof(field[0]);
        });
    }

} // namespace ghosts
