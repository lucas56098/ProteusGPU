//  Ngbtree module: implementation of building the tree (Morton sort, nodes as Karras 2012, boxes from leaves up)

#include "ngbtree/ngbtree.h"

#include "keys/keys.h"

namespace ngbtree {

    /* ---- constants and helpers ---- */

    namespace {

        // helpers (defined at end of file)
        void sort_along_morton_curve(const Vec* points,
                                     int        n,
                                     uint64_t*  keys,
                                     int*       input_index_of_point,
                                     Vec*       positions);
        void link_nodes(int n, const uint64_t* keys, Node* nodes, int* parent_of_node, int* parent_of_point);
        void compute_boxes(int        n,
                           const Vec* positions,
                           Node*      nodes,
                           const int* parent_of_node,
                           const int* parent_of_point,
                           int*       arrivals);

    } // namespace

    /* ---- tree ---- */

    // build tree over n points in [-0.5, 1.5) (memory is reused by the next build)
    void Tree::build(const Vec* points, int n) {

        // make room
        n_points = n;
        positions.grow_to_at_least(n);
        keys.grow_to_at_least(n);
        input_index_of_point.grow_to_at_least(n);
        parent_of_point.grow_to_at_least(n);
        nodes.grow_to_at_least(n - 1);
        parent_of_node.grow_to_at_least(n - 1);
        arrivals.grow_to_at_least(n - 1);

        // sort points along the Morton curve
        sort_along_morton_curve(points, n, keys.data(), input_index_of_point.data(), positions.data());
        if (n < 2) return; // no internal node

        // link nodes and make boxes
        link_nodes(n, keys.data(), nodes.data(), parent_of_node.data(), parent_of_point.data());
        compute_boxes(
            n, positions.data(), nodes.data(), parent_of_node.data(), parent_of_point.data(), arrivals.data());
    }

    // move the points of the last build (keeps the order, only makes new boxes)
    void Tree::move_points(const Vec* points) {

        // new positions in tree order
        const int* input_index = input_index_of_point.data();
        Vec*       moved       = positions.data();
        device::parallel_for(n_points, [=] HD(long t) { moved[t] = points[input_index[t]]; });
        if (n_points < 2) return; // no internal node

        // make new boxes
        compute_boxes(
            n_points, positions.data(), nodes.data(), parent_of_node.data(), parent_of_point.data(), arrivals.data());
    }

    // get pointers for GPU kernels
    TreePointers Tree::pointers() const {
        return TreePointers{n_points, positions.data(), nodes.data(), parent_of_node.data(), parent_of_point.data()};
    }

    // get input index of each point (by tree index)
    const int* Tree::input_indices() const {
        return input_index_of_point.data();
    }

    /* ---- helpers ---- */

    namespace {

        // stores first and last tree index below a node
        struct Range {
            int first;
            int last;
        };

        // helpers (defined below)
        HD Range range_of_node(const uint64_t* keys, int n, int node);
        HD int split_of_range(const uint64_t* keys, int n, Range range);
        HD int common_prefix(const uint64_t* keys, int n, long a, long b);
        HD void box_of_child(const Node* nodes, const Vec* positions, int child, Vec* box_min, Vec* box_max);

        // sort points along the Morton curve (same keys keep their input order)
        void sort_along_morton_curve(const Vec* points,
                                     int        n,
                                     uint64_t*  keys,
                                     int*       input_index_of_point,
                                     Vec*       positions) {

            // Morton key of each point, then sort
            device::parallel_for(n, [=] HD(long i) {
                keys[i]                 = keys::morton_key(points[i]);
                input_index_of_point[i] = (int)i;
            });
            device::sort_by_key(n, keys, input_index_of_point);

            // positions in tree order
            device::parallel_for(n, [=] HD(long i) { positions[i] = points[input_index_of_point[i]]; });
        }

        // link nodes (each node finds its range and split, small children become leaves)
        void link_nodes(int n, const uint64_t* keys, Node* nodes, int* parent_of_node, int* parent_of_point) {

            device::parallel_for(n - 1, [=] HD(long i) {
                const int node = (int)i;

                // skip nodes inside a leaf
                const Range range = range_of_node(keys, n, node);
                if (node != ROOT && range.last - range.first + 1 <= config::tree_leaf_points) return;

                // split range into two children (leaf if at most tree_leaf_points points)
                const int split    = split_of_range(keys, n, range);
                const int in_left  = split - range.first + 1;
                const int in_right = range.last - split;
                const int most     = config::tree_leaf_points;
                const int left     = (in_left <= most) ? child_of_leaf(range.first, in_left) : split;
                const int right    = (in_right <= most) ? child_of_leaf(split + 1, in_right) : split + 1;

                // link children and node
                nodes[node].child[0] = left;
                nodes[node].child[1] = right;
                for (int h = 0; h < 2; h++) {
                    const int child = nodes[node].child[h];
                    if (child_is_leaf(child)) {
                        const int first = first_point_of_leaf(child);
                        for (int t = first; t < first + points_in_leaf(child); t++)
                            parent_of_point[t] = node;
                    } else {
                        parent_of_node[child] = node;
                    }
                }
                if (node == ROOT) parent_of_node[ROOT] = NO_NODE;
            });
        }

        // find range of a node (one end is the node index, the other on the side sharing more bits)
        HD Range range_of_node(const uint64_t* keys, int n, int node) {

            // side that shares more bits
            const int direction =
                (common_prefix(keys, n, node, node + 1) > common_prefix(keys, n, node, node - 1)) ? 1 : -1;
            const int shared_with_outside = common_prefix(keys, n, node, node - direction);

            // length of the range: double, then bisect
            long max_length = 2;
            while (common_prefix(keys, n, node, node + max_length * direction) > shared_with_outside)
                max_length *= 2;
            long length = 0;
            for (long step = max_length / 2; step >= 1; step /= 2) {
                if (common_prefix(keys, n, node, node + (length + step) * direction) > shared_with_outside)
                    length += step;
            }

            const int other_end = (int)(node + length * direction);
            return (other_end < node) ? Range{other_end, node} : Range{node, other_end};
        }

        // find split of a range (last tree index of the left child)
        HD int split_of_range(const uint64_t* keys, int n, Range range) {

            // bisect for the farthest key sharing more bits with first than the whole range does
            const int shared_by_range = common_prefix(keys, n, range.first, range.last);
            int       split           = range.first;
            int       step            = range.last - range.first;
            do {
                step                = (step + 1) / 2;
                const int candidate = split + step;
                if (candidate < range.last && common_prefix(keys, n, range.first, candidate) > shared_by_range) {
                    split = candidate;
                }
            } while (step > 1);
            return split;
        }

        // count leading bits keys a and b share (for equal keys also of a and b; -1 if b is outside)
        HD int common_prefix(const uint64_t* keys, int n, long a, long b) {

            if (b < 0 || b >= n) return -1;
            if (keys[a] != keys[b]) return device::count_leading_zero_bits(keys[a] ^ keys[b]);
            return 64 + device::count_leading_zero_bits((uint32_t)a ^ (uint32_t)b);
        }

        // make boxes from the leaves up (first child to arrive stops, second makes both boxes and goes on)
        void compute_boxes(int        n,
                           const Vec* positions,
                           Node*      nodes,
                           const int* parent_of_node,
                           const int* parent_of_point,
                           int*       arrivals) {

            // reset arrivals
            device::parallel_for(n - 1, [=] HD(long i) { arrivals[i] = 0; });

            // walk up from the first point of each leaf
            device::parallel_for(n, [=] HD(long i) {
                int node = parent_of_point[i];
                if (!is_first_point_of_leaf(nodes[node], (int)i)) return;
                while (node != NO_NODE) {
                    if (device::atomic_add(&arrivals[node], 1) == 0) return;
                    for (int h = 0; h < 2; h++) {
                        box_of_child(nodes,
                                     positions,
                                     nodes[node].child[h],
                                     &nodes[node].child_box_min[h],
                                     &nodes[node].child_box_max[h]);
                    }
                    node = parent_of_node[node];
                }
            });
        }

        // make box of a child
        HD void box_of_child(const Node* nodes, const Vec* positions, int child, Vec* box_min, Vec* box_max) {

            // leaf: box of its points
            if (child_is_leaf(child)) {
                const int first = first_point_of_leaf(child);
                *box_min        = positions[first];
                *box_max        = positions[first];
                for (int t = first + 1; t < first + points_in_leaf(child); t++) {
                    for (int d = 0; d < config::dim; d++) {
                        if (positions[t][d] < (*box_min)[d]) (*box_min)[d] = positions[t][d];
                        if (positions[t][d] > (*box_max)[d]) (*box_max)[d] = positions[t][d];
                    }
                }
                return;
            }

            // node: box of its two child boxes (read past the cache, another thread may have just written them)
            const Node& node  = nodes[child];
            const Vec   min_0 = device::read_written_by_other_thread(&node.child_box_min[0]);
            const Vec   min_1 = device::read_written_by_other_thread(&node.child_box_min[1]);
            const Vec   max_0 = device::read_written_by_other_thread(&node.child_box_max[0]);
            const Vec   max_1 = device::read_written_by_other_thread(&node.child_box_max[1]);
            for (int d = 0; d < config::dim; d++) {
                (*box_min)[d] = (min_1[d] < min_0[d]) ? min_1[d] : min_0[d];
                (*box_max)[d] = (max_1[d] > max_0[d]) ? max_1[d] : max_0[d];
            }
        }

    } // namespace

} // namespace ngbtree
