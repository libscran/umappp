#ifndef UMAPPP_INVERSE_TRANSFORM_HPP
#define UMAPPP_INVERSE_TRANSFORM_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "NeighborList.hpp"
#include "Options.hpp"
#include "find_ab.hpp"
#include "knncolle/knncolle.hpp"
#include "parallelize.hpp"
#include "sanisizer/sanisizer.hpp"

/**
 * @file inverse_transform.hpp
 * @brief Reconstruct observations from UMAP embedding coordinates.
 */

namespace umappp {

/**
 * @brief Approximate original coordinates by interpolating nearest neighbors in
 * the embedding.
 *
 * Each neighbor at distance `d` receives weight `1 / (1 + a * d^(2b))`.
 * Weights are normalized to sum to one.
 * If any selected neighbors coincide with the query, only those matches
 * contribute, with equal weights.
 *
 * Reconstruction is approximate as dimensionality reduction can discard information.
 * Using more neighbors generally yields smoother reconstructions at the cost of local detail.
 * Each reconstruction lies within the convex hull of the selected observations in the original space,
 * so the method cannot extrapolate beyond those observations.
 *
 * @tparam Index_ Integer type of the observation indices.
 * @tparam Float_ Floating-point type of the data and distances.
 *
 * @param data_dim Number of dimensions of the original dataset.
 * @param[in] data Column-major original data with one observation per column.
 * @param neighbors One list of (observation index, embedding distance) pairs
 * per query, sorted by increasing distance. Indices refer to columns of `data`,
 * so a query may have a neighbor with the same index as itself.
 * @param[out] output Column-major matrix with `data_dim` rows and one column
 * per query. Columns for empty neighbor lists are left unchanged.
 * @param options Use the same curve parameters as for initialize().
 * `Options::num_neighbors` is ignored as the neighbors are already supplied.
 */
template<typename Index_, typename Float_>
void inverse_transform(const std::size_t data_dim, const Float_* const data,
    const NeighborList<Index_, Float_>& neighbors,
    Float_* const output, const Options& options = {}) {
    if (!data_dim) {
        return;
    }

    const auto curve = options.a && options.b
        ? std::make_pair(*options.a, *options.b)
        : find_ab(options.spread, options.min_dist);

    parallelize(
        options.num_threads, neighbors.size(),
        [&](const int, const std::size_t start,
            const std::size_t length) -> void {
            std::vector<double> sums(data_dim);
            for (std::size_t i = start; i < start + length; ++i) {
                const auto& current = neighbors[i];
                if (current.empty()) {
                    continue;
                }

                std::fill(sums.begin(), sums.end(), 0);
                double total = 0;
                for (const auto& neighbor : current) {
                    // Avoid smoothing an exact match with nearby observations.
                    // Ties at zero distance are averaged as we cannot distinguish them
                    // in the embedding.
                    if (current.front().second == 0 && neighbor.second != 0) {
                        break;
                    }

                    const double weight =
                        1 /
                        (1 + curve.first * std::pow(neighbor.second, 2 * curve.second));
                    total += weight;

                    const Float_* const source = data + data_dim * neighbor.first;
                    for (std::size_t d = 0; d < data_dim; ++d) {
                        sums[d] += weight * source[d];
                    }
                }

                Float_* const dest = output + data_dim * i;
                for (std::size_t d = 0; d < data_dim; ++d) {
                    dest[d] = sums[d] / total;
                }
            }
        });
}

/**
 * @brief Reconstruct queries using an existing search index on the embedding.
 *
 * Neighbor indices and distances are stored for all queries before interpolation.
 * Temporary storage for these lists scales with the number of queries times the number of neighbors.
 *
 * @tparam Index_ Integer type of the observation indices.
 * @tparam Input_ Floating-point type of the query coordinates.
 * @tparam Float_ Floating-point type of the original data and neighbor
 * distances.
 *
 * @param data_dim Number of dimensions of the original dataset.
 * @param[in] data Column-major original data in the same order as the index.
 * @param prebuilt Search index built on the fitted embedding.
 * @param num_queries Number of query points.
 * @param[in] queries Column-major query coordinates with
 * `prebuilt.num_dimensions()` rows and `num_queries` columns.
 * @param[out] output Column-major matrix with `data_dim` rows and `num_queries`
 * columns.
 * @param options Use the same curve parameters as for initialize().
 * `Options::num_neighbors` should be positive and is capped at the index size.
 */
template<typename Index_, typename Input_, typename Float_>
void inverse_transform(
    const std::size_t data_dim, const Float_* const data,
    const knncolle::Prebuilt<Index_, Input_, Float_>& prebuilt,
    const std::size_t num_queries, const Input_* const queries,
    Float_* const output, const Options& options = {}) {
    if (options.num_neighbors <= 0) {
        return;
    }

    const Index_ num_neighbors =
        sanisizer::min(prebuilt.num_observations(), options.num_neighbors);
    const std::size_t num_dim = prebuilt.num_dimensions();
    NeighborList<Index_, Float_> neighbors(num_queries);

    // Query indices need not correspond to observation indices, so we search by
    // coordinates.
    parallelize(options.num_threads, num_queries,
        [&](const int, const std::size_t start,
            const std::size_t length) -> void {
            auto searcher = prebuilt.initialize();
            std::vector<Index_> indices;
            std::vector<Float_> distances;
            for (std::size_t i = start; i < start + length; ++i) {
                searcher->search(queries + i * num_dim, num_neighbors,
                    &indices, &distances);
                neighbors[i].reserve(indices.size());
                for (std::size_t j = 0; j < indices.size(); ++j) {
                    neighbors[i].emplace_back(indices[j], distances[j]);
                }
            }
        });

    inverse_transform(data_dim, data, neighbors, output, options);
}

/**
 * @brief Build a search index on the embedding and reconstruct queries.
 *
 * Neighbor indices and distances are stored for all queries before interpolation.
 * Temporary storage for these lists scales with the number of queries times the number of neighbors.
 *
 * @tparam Index_ Integer type of the observation indices.
 * @tparam Float_ Floating-point type of the original data, embedding and
 * neighbor distances.
 * @tparam Matrix_ Class of the input matrix for the neighbor search.
 * This should be a `knncolle::SimpleMatrix` or `knncolle::Matrix`.
 *
 * @param data_dim Number of dimensions of the original dataset.
 * @param num_obs Number of observations in the original dataset.
 * @param[in] data Column-major original data with `data_dim` rows and `num_obs`
 * columns.
 * @param num_dim Number of dimensions of the embedding.
 * @param[in] embedding Column-major embedding with `num_dim` rows and `num_obs`
 * columns in the same order as `data`.
 * @param builder Algorithm for the nearest neighbor search.
 * @param num_queries Number of query points.
 * @param[in] queries Column-major matrix with `num_dim` rows and `num_queries`
 * columns.
 * @param[out] output Column-major matrix with `data_dim` rows and `num_queries`
 * columns.
 * @param options Use the same curve parameters as for initialize().
 * `Options::num_neighbors` should be positive and is capped at `num_obs`.
 */
template<typename Index_, typename Float_,
    class Matrix_ = knncolle::Matrix<Index_, Float_> >
void inverse_transform(
    const std::size_t data_dim, const Index_ num_obs, const Float_* const data,
    const std::size_t num_dim, const Float_* const embedding,
    const knncolle::Builder<Index_, Float_, Float_, Matrix_>& builder,
    const std::size_t num_queries, const Float_* const queries,
    Float_* const output, const Options& options = {}) {
    const auto prebuilt = builder.build_unique(
        knncolle::SimpleMatrix<Index_, Float_>(num_dim, num_obs, embedding));
    inverse_transform(data_dim, data, *prebuilt, num_queries, queries, output,
        options);
}

}  // namespace umappp

#endif
