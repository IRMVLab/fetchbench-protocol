#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// C ABI exported from libfetchbench_core.so for Python 3.8 Isaac Gym worker (via ctypes)
// guaranteeing bit-identical FK, limits, goal matching, retiming, and SHA-256 across py3.8 & py3.10+.

void fb_get_fr3_limits(double out_q_min[7], double out_q_max[7], double out_v_max[7], double out_a_max[7]);

void fb_hand_pose(const double q[7], double out_tf_4x4_rowmajor[16]);

int fb_check_limits_f64(const double* q_tx7, size_t num_frames, double tol_rad);

int64_t fb_match_pose_goal(
    const double q[7],
    const double* targets_mx7,
    size_t num_targets,
    double pre_offset_m,
    double pos_tol_m,
    double rot_tol_rad);

int64_t fb_match_joint_goal(
    const double q[7],
    const double* targets_mx7,
    size_t num_targets,
    double joint_tol_rad);

// Returns output frame count (>0), or -1 on error. Caller must free *out_commands via fb_free_buffer.
int64_t fb_retime_official(
    const double* path_mx7,
    size_t num_waypoints,
    double velocity_scale,
    double acceleration_scale,
    double dt,
    int hold_steps,
    int num_step_repeat,
    size_t max_frames,
    float** out_commands);

// Returns output frame count (>0), or -1 on error. Caller must free *out_commands via fb_free_buffer.
int64_t fb_retime_cosine_legacy(
    const double* path_mx7,
    size_t num_waypoints,
    double max_step_rad,
    int num_step_repeat,
    size_t max_frames,
    float** out_commands);

void fb_free_buffer(void* ptr);

// Writes 64-char hex + NUL into out_hex65. Returns 0 on success, -1 on error.
int fb_sha256_bytes(const void* data, size_t size, char out_hex65[65]);
int fb_sha256_file(const char* path, char out_hex65[65]);

#ifdef __cplusplus
}
#endif
