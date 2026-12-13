#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "fetchbench_core/mesh_loader.hpp"

namespace fetchbench {

// Deterministic area-weighted uniform surface sampling on a transformed triangle mesh.
// Returns flat [N * 3] float32 XYZ coordinates.
std::vector<float> sample_surface_points(
    const TriMeshData& mesh,
    const Eigen::Isometry3d& world_from_mesh,
    size_t num_points,
    uint64_t seed);

// Subdivides all unique edges of a transformed triangle mesh at `step_m` and deduplicates
// in a 3D voxel grid of size `voxel_dedup_m`. Returns flat [M * 3] float32 XYZ coordinates.
std::vector<float> sample_mesh_edge_points(
    const TriMeshData& mesh,
    const Eigen::Isometry3d& world_from_mesh,
    double step_m = 0.005,
    double voxel_dedup_m = 0.003);

// Filters points to workspace sphere ||p - center|| <= max_radius_m.
std::vector<float> crop_workspace_sphere(
    const float* pts_nx3,
    size_t num_points,
    const Eigen::Vector3d& center = Eigen::Vector3d(0.0, 0.0, 0.333),
    double max_radius_m = 1.45);

// Voxelizes point cloud and fits <= max_spheres tight spheres via deterministic FPS.
// Returns flat [K * 4] float64 (cx, cy, cz, r).
std::vector<double> fit_spheres_from_cloud(
    const double* pts_nx3,
    size_t num_points,
    size_t max_spheres = 200,
    double voxel_m = 0.005);

// Applies rigid transform R * p + t to N float32 points.
std::vector<float> transform_points_f32(
    const float* pts_nx3,
    size_t num_points,
    const Eigen::Isometry3d& tf);

}  // namespace fetchbench
