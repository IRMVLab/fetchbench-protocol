#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fetchbench {

struct TrajectoryValidation {
    bool ok = true;
    std::string error;
    size_t num_frames = 0;
    double max_step_rad = 0.0;
    double max_limit_violation_rad = 0.0;
    std::string command_sha256;
};

// Official FetchBench-aligned per-joint velocity & acceleration limited trajectory retimer.
// Respects per-joint FR3 limits: v_lim[j] = kFr3VMax[j] * velocity_scale,
// a_lim[j] = kFr3AMax[j] * acceleration_scale, sampled at dt, plus hold_steps at final state,
// and repeated num_step_repeat times per plan dt. Outputs contiguous row-major float32 (T_out, 7).
std::vector<float> retime_trajectory_official(
    const double* path_mx7,
    size_t num_waypoints,
    double velocity_scale = 0.1,
    double acceleration_scale = 0.1,
    double dt = 0.01,
    int hold_steps = 10,
    int num_step_repeat = 2,
    size_t max_frames = 20000);

// Legacy Work-2/6 uniform cosine ease-in/out retimer (kept for exact A/B historical reproduction).
std::vector<float> retime_trajectory_cosine_legacy(
    const double* path_mx7,
    size_t num_waypoints,
    double max_step_rad = 0.00262,
    int num_step_repeat = 2,
    size_t max_frames = 20000);

// Linear densification in joint L2 norm so adjacent steps <= step_rad.
std::vector<double> densify_path_rad(
    const double* path_mx7,
    size_t num_waypoints,
    double step_rad = 0.03);

// Canonical little-endian row-major float32 SHA-256 of command stream.
std::string command_sha256_f32(const float* commands_tx7, size_t num_frames);

// Single-pass C++ trajectory check: finiteness, FR3 limits, max step, frame count, and canonical SHA-256.
TrajectoryValidation validate_commands_f32(
    const float* commands_tx7,
    size_t num_frames,
    double max_step_rad = 0.02,
    double limit_tol_rad = 1e-4,
    size_t max_frames = 20000);

}  // namespace fetchbench
