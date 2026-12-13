#include "fetchbench_core/geometry_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace fetchbench {
namespace {

// Deterministic SplitMix64 PRNG (bit-identical across platforms/compilers/Python versions).
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_unit() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct VoxelKey {
    int64_t x, y, z;
    bool operator==(const VoxelKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL ^
                     static_cast<uint64_t>(k.y) * 19349663ULL ^
                     static_cast<uint64_t>(k.z) * 83492791ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

inline uint64_t pack_edge(int a, int b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

}  // namespace

std::vector<float> sample_surface_points(
    const TriMeshData& mesh,
    const Eigen::Isometry3d& world_from_mesh,
    size_t num_points,
    uint64_t seed) {
    if (num_points == 0 || mesh.triangles.empty() || mesh.vertices.empty()) {
        return {};
    }

    const size_t nv = mesh.vertices.size();
    std::vector<Eigen::Vector3d> verts_w(nv);
    const Eigen::Matrix3d R = world_from_mesh.linear();
    const Eigen::Vector3d t = world_from_mesh.translation();
    for (size_t i = 0; i < nv; ++i) {
        verts_w[i] = R * mesh.vertices[i] + t;
    }

    const size_t nt = mesh.triangles.size();
    std::vector<double> cdf(nt);
    double total_area = 0.0;
    for (size_t i = 0; i < nt; ++i) {
        const auto& tri = mesh.triangles[i];
        const Eigen::Vector3d& v0 = verts_w[tri[0]];
        const Eigen::Vector3d& v1 = verts_w[tri[1]];
        const Eigen::Vector3d& v2 = verts_w[tri[2]];
        const double area = 0.5 * (v1 - v0).cross(v2 - v0).norm();
        total_area += area;
        cdf[i] = total_area;
    }
    if (total_area <= 1e-18) {
        return {};
    }

    SplitMix64 rng(seed);
    std::vector<float> out(num_points * 3);
    for (size_t k = 0; k < num_points; ++k) {
        const double r = rng.next_unit() * total_area;
        auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
        const size_t tid = (it == cdf.end()) ? (nt - 1) : static_cast<size_t>(it - cdf.begin());
        const auto& tri = mesh.triangles[tid];
        const double sq_u1 = std::sqrt(rng.next_unit());
        const double u2 = rng.next_unit();
        const double w0 = 1.0 - sq_u1;
        const double w1 = sq_u1 * (1.0 - u2);
        const double w2 = sq_u1 * u2;
        const Eigen::Vector3d p = w0 * verts_w[tri[0]] + w1 * verts_w[tri[1]] + w2 * verts_w[tri[2]];
        out[k * 3 + 0] = static_cast<float>(p.x());
        out[k * 3 + 1] = static_cast<float>(p.y());
        out[k * 3 + 2] = static_cast<float>(p.z());
    }
    return out;
}

std::vector<float> sample_mesh_edge_points(
    const TriMeshData& mesh,
    const Eigen::Isometry3d& world_from_mesh,
    double step_m,
    double voxel_dedup_m) {
    if (mesh.triangles.empty() || mesh.vertices.empty() || step_m <= 0.0) {
        return {};
    }

    const size_t nv = mesh.vertices.size();
    std::vector<Eigen::Vector3d> verts_w(nv);
    const Eigen::Matrix3d R = world_from_mesh.linear();
    const Eigen::Vector3d t = world_from_mesh.translation();
    for (size_t i = 0; i < nv; ++i) {
        verts_w[i] = R * mesh.vertices[i] + t;
    }

    std::unordered_set<uint64_t> seen_edges;
    seen_edges.reserve(mesh.triangles.size() * 2);

    const bool dedup = (voxel_dedup_m > 0.0);
    const double inv_vox = dedup ? (1.0 / voxel_dedup_m) : 0.0;
    std::unordered_set<VoxelKey, VoxelKeyHash> seen_voxels;
    if (dedup) seen_voxels.reserve(mesh.triangles.size() * 4);

    std::vector<float> out;
    out.reserve(mesh.triangles.size() * 12);

    auto emit = [&](const Eigen::Vector3d& p) {
        if (dedup) {
            VoxelKey vk{
                static_cast<int64_t>(std::floor(p.x() * inv_vox)),
                static_cast<int64_t>(std::floor(p.y() * inv_vox)),
                static_cast<int64_t>(std::floor(p.z() * inv_vox)),
            };
            if (!seen_voxels.insert(vk).second) return;
        }
        out.push_back(static_cast<float>(p.x()));
        out.push_back(static_cast<float>(p.y()));
        out.push_back(static_cast<float>(p.z()));
    };

    for (const auto& tri : mesh.triangles) {
        const int e[3][2] = {{tri[0], tri[1]}, {tri[1], tri[2]}, {tri[2], tri[0]}};
        for (int k = 0; k < 3; ++k) {
            if (!seen_edges.insert(pack_edge(e[k][0], e[k][1])).second) continue;
            const Eigen::Vector3d& pa = verts_w[e[k][0]];
            const Eigen::Vector3d& pb = verts_w[e[k][1]];
            const double len = (pb - pa).norm();
            const int n_sub = std::max(1, static_cast<int>(std::ceil(len / step_m)));
            for (int s = 0; s <= n_sub; ++s) {
                const double alpha = static_cast<double>(s) / static_cast<double>(n_sub);
                emit(pa + alpha * (pb - pa));
            }
        }
    }
    return out;
}

std::vector<float> crop_workspace_sphere(
    const float* pts_nx3,
    size_t num_points,
    const Eigen::Vector3d& center,
    double max_radius_m) {
    if (num_points == 0 || pts_nx3 == nullptr) return {};
    const double r2_max = max_radius_m * max_radius_m;
    std::vector<float> out;
    out.reserve(num_points * 3);
    for (size_t i = 0; i < num_points; ++i) {
        const float px = pts_nx3[i * 3 + 0];
        const float py = pts_nx3[i * 3 + 1];
        const float pz = pts_nx3[i * 3 + 2];
        const double dx = static_cast<double>(px) - center.x();
        const double dy = static_cast<double>(py) - center.y();
        const double dz = static_cast<double>(pz) - center.z();
        if (dx * dx + dy * dy + dz * dz <= r2_max) {
            out.push_back(px);
            out.push_back(py);
            out.push_back(pz);
        }
    }
    return out;
}

std::vector<double> fit_spheres_from_cloud(
    const double* pts_nx3,
    size_t num_points,
    size_t max_spheres,
    double voxel_m) {
    if (num_points == 0 || pts_nx3 == nullptr || max_spheres == 0 || voxel_m <= 0.0) {
        return {};
    }
    const double inv_v = 1.0 / voxel_m;
    std::unordered_set<VoxelKey, VoxelKeyHash> seen;
    seen.reserve(num_points);
    std::vector<Eigen::Vector3d> centers;
    centers.reserve(std::min<size_t>(num_points, 4096));

    for (size_t i = 0; i < num_points; ++i) {
        const double x = pts_nx3[i * 3 + 0];
        const double y = pts_nx3[i * 3 + 1];
        const double z = pts_nx3[i * 3 + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        VoxelKey vk{
            static_cast<int64_t>(std::floor(x * inv_v)),
            static_cast<int64_t>(std::floor(y * inv_v)),
            static_cast<int64_t>(std::floor(z * inv_v)),
        };
        if (seen.insert(vk).second) {
            centers.emplace_back((static_cast<double>(vk.x) + 0.5) * voxel_m,
                                 (static_cast<double>(vk.y) + 0.5) * voxel_m,
                                 (static_cast<double>(vk.z) + 0.5) * voxel_m);
        }
    }

    // Sort lexicographically so FPS seeding is 100% deterministic independent of hash iteration order.
    std::sort(centers.begin(), centers.end(), [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
        if (a.x() != b.x()) return a.x() < b.x();
        if (a.y() != b.y()) return a.y() < b.y();
        return a.z() < b.z();
    });

    const size_t M = centers.size();
    if (M == 0) return {};

    if (M <= max_spheres) {
        std::vector<double> out(M * 4);
        for (size_t i = 0; i < M; ++i) {
            out[i * 4 + 0] = centers[i].x();
            out[i * 4 + 1] = centers[i].y();
            out[i * 4 + 2] = centers[i].z();
            out[i * 4 + 3] = voxel_m;
        }
        return out;
    }

    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const auto& c : centers) centroid += c;
    centroid /= static_cast<double>(M);

    size_t first = 0;
    double best_d2 = -1.0;
    for (size_t i = 0; i < M; ++i) {
        const double d2 = (centers[i] - centroid).squaredNorm();
        if (d2 > best_d2) {
            best_d2 = d2;
            first = i;
        }
    }

    std::vector<size_t> chosen;
    chosen.reserve(max_spheres);
    chosen.push_back(first);

    std::vector<double> min_d2(M);
    for (size_t i = 0; i < M; ++i) {
        min_d2[i] = (centers[i] - centers[first]).squaredNorm();
    }
    min_d2[first] = -1.0;

    for (size_t k = 1; k < max_spheres; ++k) {
        size_t nxt = 0;
        double mx = -1.0;
        for (size_t i = 0; i < M; ++i) {
            if (min_d2[i] > mx) {
                mx = min_d2[i];
                nxt = i;
            }
        }
        chosen.push_back(nxt);
        min_d2[nxt] = -1.0;
        const auto& cn = centers[nxt];
        for (size_t i = 0; i < M; ++i) {
            if (min_d2[i] < 0.0) continue;
            const double d2 = (centers[i] - cn).squaredNorm();
            if (d2 < min_d2[i]) min_d2[i] = d2;
        }
    }

    const size_t K = chosen.size();
    std::vector<double> nn_dists(K, std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = i + 1; j < K; ++j) {
            const double d = (centers[chosen[i]] - centers[chosen[j]]).norm();
            if (d < nn_dists[i]) nn_dists[i] = d;
            if (d < nn_dists[j]) nn_dists[j] = d;
        }
    }
    std::sort(nn_dists.begin(), nn_dists.end());
    const double med_nn = (K % 2 == 1) ? nn_dists[K / 2] : 0.5 * (nn_dists[K / 2 - 1] + nn_dists[K / 2]);
    const double rad = std::clamp(0.6 * med_nn, voxel_m, 0.012);

    std::vector<double> out(K * 4);
    for (size_t i = 0; i < K; ++i) {
        const auto& c = centers[chosen[i]];
        out[i * 4 + 0] = c.x();
        out[i * 4 + 1] = c.y();
        out[i * 4 + 2] = c.z();
        out[i * 4 + 3] = rad;
    }
    return out;
}

std::vector<float> transform_points_f32(
    const float* pts_nx3,
    size_t num_points,
    const Eigen::Isometry3d& tf) {
    if (num_points == 0 || pts_nx3 == nullptr) return {};
    const Eigen::Matrix3f R = tf.linear().cast<float>();
    const Eigen::Vector3f t = tf.translation().cast<float>();
    std::vector<float> out(num_points * 3);
    for (size_t i = 0; i < num_points; ++i) {
        const Eigen::Vector3f p(pts_nx3[i * 3 + 0], pts_nx3[i * 3 + 1], pts_nx3[i * 3 + 2]);
        const Eigen::Vector3f q = R * p + t;
        out[i * 3 + 0] = q.x();
        out[i * 3 + 1] = q.y();
        out[i * 3 + 2] = q.z();
    }
    return out;
}

}  // namespace fetchbench
