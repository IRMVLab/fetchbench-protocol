#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <fcl/fcl.h>

#include "fetchbench_core/fr3_kinematics.hpp"
#include "fetchbench_core/mesh_loader.hpp"

namespace fetchbench {

struct StaticMeshInstance {
    std::string name;
    std::string mesh_path;       // Empty when inline_mesh is populated (e.g., table box)
    TriMeshData inline_mesh;     // Used if mesh_path is empty
    Eigen::Isometry3d world_from_mesh = Eigen::Isometry3d::Identity();
};

struct ContactPolicy {
    // Bitmask: self_ignore_mask[a] has bit b set if moving pair (a, b) is exempt.
    std::array<uint16_t, kNumMovingBodies> self_ignore_mask{};
    // Pairs of (moving_body_idx, static_object_name) exempt from scene collision.
    std::vector<std::pair<int, std::string>> scene_ignore_pairs;
};

struct AuditOptions {
    bool is_retrieval = false;
    bool skip_first_frame = false;       // Authoritative v2.0: true for retrieval, false for approach
    double carried_z_lift_m = 0.0;       // Authoritative v2.0: 0.0025 for retrieval, 0.0 for approach
    bool check_self_collision = true;
    bool check_link0 = true;
    double densify_step_rad = 0.0;       // 0.0 = audit exact given frames without re-densifying
    double joint_limit_tol_rad = 1e-4;
    int num_threads = 0;                 // 0 = OpenMP default
};

struct AuditReport {
    int64_t audited_pts = 0;
    int64_t col_steps = 0;
    int64_t col_step = -1;
    std::string col_body;
    std::string col_partner;
    double max_pen_mm = 0.0;
    int64_t self_col_steps = 0;
    int64_t scene_col_steps = 0;
    int64_t carried_col_steps = 0;
    bool limit_violated = false;
    double max_step_rad = 0.0;
    int64_t dedup_frames_skipped = 0;
};

class ExactMeshAuditor {
public:
    using BvhModel = fcl::BVHModel<fcl::OBBRSSd>;
    using BvhPtr = std::shared_ptr<BvhModel>;

    // robot_link_meshes: map from link name ("panda_link0".."panda_rightfinger") to mesh path.
    // expected_sha256: optional map from link name to expected lowercase 64-hex SHA-256 digest.
    ExactMeshAuditor(
        const std::unordered_map<std::string, std::string>& robot_link_meshes,
        const std::unordered_map<std::string, std::string>& expected_sha256 = {},
        bool verify_hashes = true);

    // Build / retrieve cached FCL BVH for a triangle mesh file.
    BvhPtr get_or_load_bvh(const std::string& path);
    static BvhPtr build_bvh(const TriMeshData& mesh);

    // Helper: map body name -> index in [0, 11], or -1 if unknown.
    static int moving_body_index(const std::string& name);

    // Audit a trajectory q (T, 7) with optional per-frame fingers (T, 2) against static scene + self + carried object.
    AuditReport audit_trajectory(
        const double* q_tx7,
        size_t num_frames,
        const double* fingers_tx2,
        const std::vector<StaticMeshInstance>& static_scene,
        const ContactPolicy& policy,
        const AuditOptions& options,
        const std::string& carried_mesh_path = "",
        const TriMeshData* carried_inline_mesh = nullptr,
        const Eigen::Isometry3d* hand_from_object = nullptr);

    const std::array<std::string, kNumRobotLinks>& robot_digests() const { return robot_digests_; }

private:
    std::array<BvhPtr, kNumRobotLinks> robot_bvhs_;
    std::array<std::string, kNumRobotLinks> robot_digests_;
    std::mutex cache_mu_;
    std::unordered_map<std::string, BvhPtr> bvh_cache_;
};

}  // namespace fetchbench
