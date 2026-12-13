#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace fetchbench {

// Exact FetchBench franka_r3_cvx.urdf constants (upstream commit 2ed02606).
inline constexpr int kNumArmJoints = 7;
inline constexpr int kNumRobotLinks = 11;    // link0..link7, hand, leftfinger, rightfinger
inline constexpr int kNumMovingBodies = 12;  // + carried_object

inline constexpr std::array<const char*, kNumMovingBodies> kMovingBodyNames = {
    "panda_link0",
    "panda_link1",
    "panda_link2",
    "panda_link3",
    "panda_link4",
    "panda_link5",
    "panda_link6",
    "panda_link7",
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
    "carried_object",
};

inline constexpr std::array<double, kNumArmJoints> kFr3QMin = {
    -2.7437, -1.7837, -2.9000, -3.0421, -2.8065, 0.5445, -3.0159
};
inline constexpr std::array<double, kNumArmJoints> kFr3QMax = {
    2.7437, 1.7837, 2.9000, -0.1518, 2.8065, 4.5169, 3.0159
};
// Exact revolute joint velocity limits from franka_r3_cvx.urdf [rad/s].
inline constexpr std::array<double, kNumArmJoints> kFr3VMax = {
    2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26
};
// Official FR3 / cuRobo nominal joint acceleration limits [rad/s^2].
inline constexpr std::array<double, kNumArmJoints> kFr3AMax = {
    15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0
};

inline constexpr double kFingerMinM = 0.0;
inline constexpr double kFingerMaxM = 0.04;
inline constexpr double kFingerMountZM = 0.0584;

inline constexpr const char* kUrdfExpectedSha256 =
    "23ef0f40b7ceb91eb67eaee1149c34ae86a5f5a88c3ad5d592ee5d6df2791e1b";

struct JointLimitResult {
    bool ok = true;
    int64_t first_bad_frame = -1;
    int bad_joint = -1;
    double max_violation_rad = 0.0;
};

struct So3CheckResult {
    bool ok = true;
    double max_ortho_err = 0.0;
    double min_det = 1.0;
    double max_det = 1.0;
};

// Quaternion helpers (explicit conventions: wxyz vs xyzw).
Eigen::Matrix3d quat_wxyz_to_matrix(double w, double x, double y, double z);
Eigen::Matrix3d quat_xyzw_to_matrix(double x, double y, double z, double w);
Eigen::Isometry3d pose_pq7_wxyz_to_iso(const double pq7[7]);

// Single-state exact FR3 FK (zero heap allocations).
Eigen::Isometry3d fr3_hand_pose(const double q[kNumArmJoints]);

// Computes transforms for all 11 FR3 collision links (and carried_object at index 11 if attachment != nullptr).
// carried_z_lift_m applies a world-Z translation on carried_object (FetchBench official +0.0025 m).
void fr3_collision_poses(
    const double q[kNumArmJoints],
    double left_finger_m,
    double right_finger_m,
    const Eigen::Isometry3d* hand_from_object,
    double carried_z_lift_m,
    std::array<Eigen::Isometry3d, kNumMovingBodies>& out_poses);

// Vectorized batch FK writing row-major (T, num_bodies, 4, 4) float64 matrices.
// num_bodies is 11 if hand_from_object == nullptr else 12.
// fingers may be nullptr (defaults to 0.04 m on both fingers).
void fr3_fk_batch(
    const double* q_tx7,
    size_t num_frames,
    const double* fingers_tx2,
    const Eigen::Isometry3d* hand_from_object,
    double carried_z_lift_m,
    double* out_txbx4x4);

// Limit checking over (T, 7) double or float trajectory.
JointLimitResult fr3_check_limits_f64(const double* q_tx7, size_t num_frames, double tol_rad = 0.0);
JointLimitResult fr3_check_limits_f32(const float* q_tx7, size_t num_frames, double tol_rad = 0.0);

// Goal matching (returns index in [0, num_targets-1], or -1 if no match).
// targets_mx7: row-major [x, y, z, qw, qx, qy, qz] for pose goals.
int64_t fr3_match_pose_goal(
    const double q[kNumArmJoints],
    const double* targets_mx7,
    size_t num_targets,
    double pre_offset_m,
    double pos_tol_m = 0.005,
    double rot_tol_rad = 0.05);

// targets_mx7: row-major 7-DoF joint goals.
int64_t fr3_match_joint_goal(
    const double q[kNumArmJoints],
    const double* targets_mx7,
    size_t num_targets,
    double joint_tol_rad = 0.001);

// Check batch of M row-major 3x3 rotation matrices for SO(3) validity.
So3CheckResult check_so3_batch(const double* mats_mx3x3, size_t num_mats, double tol = 1e-4);

}  // namespace fetchbench
