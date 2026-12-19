#include <gtest/gtest.h>

#ifdef TEST_CUSTOM_PARALLEL
#include "custom_parallel.h"
#endif

#include <memory>
#include <vector>

#include "umappp/umappp.hpp"

TEST(InverseTransform, WeightedInterpolation) {
    const std::vector<double> data{
        0,  0,  0,   // Embedding position 0
        7,  14, 21,  // Embedding position 3
        14, 28, 42   // Embedding position 6
    };
    const std::vector<double> embedding{0, 3, 6};
    const std::vector<double> queries{1, 6};
    umappp::Options opt;
    opt.num_neighbors = 2;
    opt.a = opt.b = 1;

    const umappp::NeighborList<int, double> neighbors{{{0, 1}, {1, 2}},
                                                      {{2, 0}, {1, 3}}};
    // Query 1 has neighbors at distances 1 and 2
    // With a = b = 1 the weighted average is:
    // ((0, 0, 0) / 2 + (7, 14, 21) / 5) / (1/2 + 1/5) = (2, 4, 6)
    const std::vector<double> expected{
        2,  4,  6,  // Reconstruction at position 1.
        14, 28, 42  // Reconstruction at position 6.
    };

    // Use a precomputed neighbor list
    std::vector<double> precomputed(expected.size());
    umappp::inverse_transform(3, data.data(), neighbors, precomputed.data(), opt);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_DOUBLE_EQ(precomputed[i], expected[i]);
    }

    // Use a prebuild VP-tree
    std::vector<double> vp_tree(expected.size());
    knncolle::VptreeBuilder<int, double, double> builder(
        std::make_shared<knncolle::EuclideanDistance<double, double> >());
    const auto index = builder.build_unique(
        knncolle::SimpleMatrix<int, double>(1, 3, embedding.data()));
    umappp::inverse_transform(3, data.data(), *index, 2, queries.data(),
        vp_tree.data(), opt);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_DOUBLE_EQ(vp_tree[i], expected[i]);
    }

    // Use prebuild VP-tree with 2 threads
    opt.num_threads = 2;
    std::vector<double> vp_tree_parallel(expected.size());
    umappp::inverse_transform(3, 3, data.data(), 1, embedding.data(), builder, 2,
        queries.data(), vp_tree_parallel.data(), opt);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_DOUBLE_EQ(vp_tree_parallel[i], expected[i]);
    }
}

TEST(InverseTransform, AveragesExactMatches) {
    // The original values 1 and 5 both map to position 0 in the embedding
    const std::vector<float> data{1, 5, 9};
    const std::vector<float> embedding{0, 0, 2};
    knncolle::BruteforceBuilder<int, float, float> builder(
        std::make_shared<knncolle::EuclideanDistance<float, float> >());

    // Use the first embedding coordinate (0) as the only query
    float output = 0;
    umappp::inverse_transform(1, 3, data.data(), 1, embedding.data(), builder, 1,
        embedding.data(), &output);
    // Only the two exact matches contribute, giving (1 + 5) / 2 = 3
    EXPECT_EQ(output, 3);
}
