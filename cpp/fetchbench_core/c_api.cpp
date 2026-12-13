#include "fetchbench_core/c_api.h"

#include <cstdlib>
#include <cstring>

#include "fetchbench_core/fr3_kinematics.hpp"
#include "fetchbench_core/mesh_loader.hpp"
#include "fetchbench_core/trajectory.hpp"

using namespace fetchbench;

extern "C" {

void fb_get_fr3_limits(double out_q_min[7], double out_q_max[7], double out_v_max[7], double out_a_max[7]) {
    for (int j = 0; j < kNumArmJoints; ++j) {
        if (out_q_min) out_q_min[j] = kFr3QMin[j];
        if (out_q_max) out_q_max[j] = kFr3QMax[j];
        if (out_v_max) out_v_max[j] = kFr3VMax[j];
        if (out_a_max) out_a_max[j] = kFr3AMax[j];
    }
}

void fb_hand_pose(const double q[7], double out_tf_4x4_rowmajor[16]) {
    const Eigen::Isometry3d iso = fr3_hand_pose(q);
    const Eigen::Matrix4d m = iso.matrix();
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out_tf_4x4_rowmajor[r * 4 + c] = m(r, c);
        }
    }
}

int fb_check_limits_f64(const double* q_tx7, size_t num_frames, double tol_rad) {
    return fr3_check_limits_f64(q_tx7, num_frames, tol_rad).ok ? 1 : 0;
}

int64_t fb_match_pose_goal(
    const double q[7],
    const double* targets_mx7,
    size_t num_targets,
    double pre_offset_m,
    double pos_tol_m,
    double rot_tol_rad) {
    try {
        return fr3_match_pose_goal(q, targets_mx7, num_targets, pre_offset_m, pos_tol_m, rot_tol_rad);
    } catch (...) {
        return -2;
    }
}

int64_t fb_match_joint_goal(
    const double q[7],
    const double* targets_mx7,
    size_t num_targets,
    double joint_tol_rad) {
    return fr3_match_joint_goal(q, targets_mx7, num_targets, joint_tol_rad);
}

int64_t fb_retime_official(
    const double* path_mx7,
    size_t num_waypoints,
    double velocity_scale,
    double acceleration_scale,
    double dt,
    int hold_steps,
    int num_step_repeat,
    size_t max_frames,
    float** out_commands) {
    if (!out_commands) return -1;
    *out_commands = nullptr;
    try {
        auto vec = retime_trajectory_official(
            path_mx7, num_waypoints, velocity_scale, acceleration_scale,
            dt, hold_steps, num_step_repeat, max_frames);
        const size_t n_bytes = vec.size() * sizeof(float);
        auto* buf = static_cast<float*>(std::malloc(n_bytes));
        if (!buf) return -1;
        std::memcpy(buf, vec.data(), n_bytes);
        *out_commands = buf;
        return static_cast<int64_t>(vec.size() / kNumArmJoints);
    } catch (...) {
        return -1;
    }
}

int64_t fb_retime_cosine_legacy(
    const double* path_mx7,
    size_t num_waypoints,
    double max_step_rad,
    int num_step_repeat,
    size_t max_frames,
    float** out_commands) {
    if (!out_commands) return -1;
    *out_commands = nullptr;
    try {
        auto vec = retime_trajectory_cosine_legacy(
            path_mx7, num_waypoints, max_step_rad, num_step_repeat, max_frames);
        const size_t n_bytes = vec.size() * sizeof(float);
        auto* buf = static_cast<float*>(std::malloc(n_bytes));
        if (!buf) return -1;
        std::memcpy(buf, vec.data(), n_bytes);
        *out_commands = buf;
        return static_cast<int64_t>(vec.size() / kNumArmJoints);
    } catch (...) {
        return -1;
    }
}

void fb_free_buffer(void* ptr) {
    std::free(ptr);
}

int fb_sha256_bytes(const void* data, size_t size, char out_hex65[65]) {
    try {
        const std::string hex = sha256_bytes(data, size);
        std::memcpy(out_hex65, hex.c_str(), 65);
        return 0;
    } catch (...) {
        return -1;
    }
}

int fb_sha256_file(const char* path, char out_hex65[65]) {
    try {
        const std::string hex = sha256_file(path);
        std::memcpy(out_hex65, hex.c_str(), 65);
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
