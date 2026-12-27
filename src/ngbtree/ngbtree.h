#pragma once

//  Ngbtree module:
//      - builds a search tree over points (Morton order, binary tree as Karras 2012)
//      - finds nearest neighbours and all points in a ball
//      - walks the tree box by box (the caller decides which boxes to enter)

#include "device/device.h"
#include "math/math.h"

namespace ngbtree {

    /* ---- tree ---- */

    // stores an internal node (two children, each a node or a leaf, and their boxes)
    struct Node {
        Vec child_box_min[2];
        Vec child_box_max[2];
        int child[2];
    };

    // stores pointers to the tree (for GPU kernels)
    struct TreePointers {
        int         n_points;
        const Vec*  positions; // by tree index
        const Node* nodes;
        const int*  parent_of_node;  // NO_NODE for the root
        const int*  parent_of_point; // by tree index
    };

    // stores the tree (points sorted along the Morton curve, binary tree over them)
    class Tree {
      public:
        // build tree over n points in [-0.5, 1.5) (memory is reused by the next build)
        void build(const Vec* points, int n);

        // move the points of the last build (keeps the order, only makes new boxes)
        void move_points(const Vec* points);

        // get pointers for GPU kernels
        TreePointers pointers() const;

        // get input index of each point (by tree index)
        const int* input_indices() const;

      private:
        int                     n_points = 0;
        device::Array<Vec>      positions{"ngbtree: positions", 0};
        device::Array<uint64_t> keys{"ngbtree: Morton keys", 0};
        device::Array<int>      input_index_of_point{"ngbtree: input indices", 0};
        device::Array<Node>     nodes{"ngbtree: nodes", 0};
        device::Array<int>      parent_of_node{"ngbtree: parents of nodes", 0};
        device::Array<int>      parent_of_point{"ngbtree: parents of points", 0};
        device::Array<int>      arrivals{"ngbtree: arrivals", 0}; // children that reached a node (for the boxes)
    };

    /* ---- searches ---- */

    // find K nearest neighbours of a point (tree indices, nearest first, -1 if fewer)
    template <int K> HD void nearest_neighbours(const TreePointers& tree, int tree_index, int* neighbour_tree_indices);

    // call function(tree_index) for each point at most radius from center
    template <typename Function>
    HD void for_each_point_in_ball(const TreePointers& tree, const Vec& center, double radius, Function function);

    // walk tree nearer child first (enters boxes the caller wants, calls function on the points reached)
    template <typename BoxTest, typename Function>
    HD void walk_nearest_first(const TreePointers& tree,
                               const Vec&          position,
                               BoxTest             box_is_worth_entering,
                               Function            function);

    // walk tree lower value first (enters boxes with value below limit(), which may fall during the walk)
    template <typename BoxValue, typename Limit, typename Function>
    HD void walk_lowest_value_first(const TreePointers& tree, BoxValue value_of_box, Limit limit, Function function);

    // combine values from the leaves up into each node (Value made of doubles; arrivals: n_points - 1 ints)
    template <typename Value, typename PointValue, typename Combine>
    void fill_node_values(const TreePointers& tree,
                          PointValue          point_value,
                          Combine             combine,
                          int*                arrivals,
                          Value*              value_of_node);

    /* ---- distances ---- */

    // calc squared distance to the nearest point of a box (never larger than to a point in it)
    HD inline double squared_distance_to_box(const Vec& position, const Vec& box_min, const Vec& box_max);

    // calc squared distance to the farthest point of a box (rounded, so keep a margin)
    HD inline double farthest_squared_distance_to_box(const Vec& position, const Vec& box_min, const Vec& box_max);

} // namespace ngbtree

// implementation of searches
#include "search.h"

// implementation of fill_node_values (uses search.h)
#include "node_values.h"
