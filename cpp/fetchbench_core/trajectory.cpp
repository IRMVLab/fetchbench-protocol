#include "fetchbench_core/trajectory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "fetchbench_core/fr3_kinematics.hpp"
#include "fetchbench_core/mesh_loader.hpp"

namespace fetchbench {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Computes time-optimal trapezoidal-velocity duration for a scalar displacement S >= 0
// under velocity limit v_max and acceleration limit a_max (start vel = end vel = 0).
inline double trapezoidal_duration(double S, double v_max, double a_max) {
    if (S <= 1e-12) return 0.0;
    const double t_ramp = v_max / a_max;
    const double s_ramp = v_max * t_ramp;  // 2 * 0.5 * a * t_ramp^2
    if (S >= s_ramp) {
        return 2.0 * t_ramp + (S - s_ramp) / v_max;
    }
    return 2.0 * std::sqrt(S / a_max);
}

// Evaluates normalized progress u(t) in [0, 1] for symmetric trapezoidal profile over total_T.
inline double eval_trapezoidal_s(double t, double S, double v_max, double a_max, double total_T) {
    if (total_T <= 1e-12 || S <= 1e-12) return S;
    if (t <= 0.0) return 0.0;
    if (t >= total_T) return S;
    const double t_ramp = v_max / a_max;
    const double s_ramp = v_max * t_ramp;
    if (S >= s_ramp) {
        const double t_cruise = total_T - 2.0 * t_ramp;
        if (t <= t_ramp) {
            return 0.5 * a_max * t * t;
        }
        if (t <= t_ramp + t_cruise) {
            return 0.5 * a_max * t_ramp * t_ramp + v_max * (t - t_ramp);
        }
        const double tr = total_T - t;
        return S - 0.5 * a_max * tr * tr;
    }
    // Triangular profile
    const double t_half = 0.5 * total_T;
    if (t <= t_half) {
        return 0.5 * a_max * t * t;
    }
    const double tr = total_T - t;
    return S - 0.5 * a_max * tr * tr;
}

}  // namespace

std::vector<float> retime_trajectory_official(
    const double* path_mx7,
    size_t num_waypoints,
    double velocity_scale,
    double acceleration_scale,
    double dt,
    int hold_steps,
    int num_step_repeat,
    size_t max_frames) {
    if (num_waypoints == 0 || path_mx7 == nullptr) {
        throw std::invalid_argument("empty waypoint path");
    }
    if (velocity_scale <= 0.0 || acceleration_scale <= 0.0 || dt <= 0.0 || num_step_repeat < 1 || hold_steps < 0) {
        throw std::invalid_argument("invalid retiming parameters");
    }

    // Per-joint velocity/accel limits scaled per official FetchBench (FetchMeshCurobo.yaml).
    std::array<double, kNumArmJoints> v_lim;
    std::array<double, kNumArmJoints> a_lim;
    for (int j = 0; j < kNumArmJoints; ++j) {
        v_lim[j] = kFr3VMax[j] * velocity_scale;
        a_lim[j] = kFr3AMax[j] * acceleration_scale;
    }

    // Compute normalized time-parameterized arc-length S where each segment's
    // minimum velocity-feasible duration ds_i = max_j |dq_ij| / v_lim[j].
    // This respects per-joint FR3 velocity ratios (joints 5..7 move ~2x faster than joints 1..4)!
    std::vector<double> cum_s(num_waypoints, 0.0);
    for (size_t i = 0; i + 1 < num_waypoints; ++i) {
        double ds_vel = 0.0;
        const double* a = path_mx7 + i * kNumArmJoints;
        const double* b = path_mx7 + (i + 1) * kNumArmJoints;
        for (int j = 0; j < kNumArmJoints; ++j) {
            const double dq = std::abs(b[j] - a[j]);
            if (!std::isfinite(dq)) {
                throw std::invalid_argument("non-finite joint value in path");
            }
            ds_vel = std::max(ds_vel, dq / v_lim[j]);
        }
        cum_s[i + 1] = cum_s[i] + ds_vel;
    }

    const double total_s = cum_s.back();
    // In velocity-normalized parameter s [seconds at full speed], effective max speed is 1.0,
    // and effective max acceleration is min_j (a_lim[j] / v_lim[j]).
    double a_eff = 1e9;
    for (int j = 0; j < kNumArmJoints; ++j) {
        a_eff = std::min(a_eff, a_lim[j] / v_lim[j]);
    }
    // Smooth global trapezoidal profile in s-space (zero start/end velocity, bounded per-joint vel & acc).
    const double total_T = trapezoidal_duration(total_s, 1.0, a_eff);
    const size_t n_move = (total_s < 1e-9)
                              ? 1
                              : static_cast<size_t>(std::max<int64_t>(2, static_cast<int64_t>(std::ceil(total_T / dt)) + 1));
    const size_t n_plan = n_move + static_cast<size_t>(hold_steps);
    const size_t n_out = n_plan * static_cast<size_t>(num_step_repeat);
    if (n_out > max_frames) {
        throw std::runtime_error("retimed command stream exceeds max_frames cap (" + std::to_string(n_out) + " > " +
                                 std::to_string(max_frames) + ")");
    }

    std::vector<float> out(n_out * kNumArmJoints);
    size_t seg_cursor = 0;

    for (size_t step = 0; step < n_plan; ++step) {
        std::array<float, kNumArmJoints> q_cur;
        if (step >= n_move || total_s < 1e-9) {
            const double* last = path_mx7 + (num_waypoints - 1) * kNumArmJoints;
            for (int j = 0; j < kNumArmJoints; ++j) {
                q_cur[j] = static_cast<float>(std::clamp(last[j], kFr3QMin[j], kFr3QMax[j]));
            }
        } else if (step == 0) {
            for (int j = 0; j < kNumArmJoints; ++j) {
                q_cur[j] = static_cast<float>(std::clamp(path_mx7[j], kFr3QMin[j], kFr3QMax[j]));
            }
        } else if (step == n_move - 1) {
            const double* last = path_mx7 + (num_waypoints - 1) * kNumArmJoints;
            for (int j = 0; j < kNumArmJoints; ++j) {
                q_cur[j] = static_cast<float>(std::clamp(last[j], kFr3QMin[j], kFr3QMax[j]));
            }
        } else {
            const double t_now = total_T * (static_cast<double>(step) / static_cast<double>(n_move - 1));
            const double s_now = eval_trapezoidal_s(t_now, total_s, 1.0, a_eff, total_T);
            while (seg_cursor + 2 < num_waypoints && cum_s[seg_cursor + 1] < s_now) {
                ++seg_cursor;
            }
            const double s0 = cum_s[seg_cursor];
            const double s1 = cum_s[seg_cursor + 1];
            const double alpha = (s1 > s0 + 1e-15) ? std::clamp((s_now - s0) / (s1 - s0), 0.0, 1.0) : 0.0;
            const double* qa = path_mx7 + seg_cursor * kNumArmJoints;
            const double* qb = path_mx7 + (seg_cursor + 1) * kNumArmJoints;
            for (int j = 0; j < kNumArmJoints; ++j) {
                const double val = qa[j] + alpha * (qb[j] - qa[j]);
                q_cur[j] = static_cast<float>(std::clamp(val, kFr3QMin[j], kFr3QMax[j]));
            }
        }

        for (int rep = 0; rep < num_step_repeat; ++rep) {
            float* dst = out.data() + (step * static_cast<size_t>(num_step_repeat) + static_cast<size_t>(rep)) * kNumArmJoints;
            for (int j = 0; j < kNumArmJoints; ++j) {
                dst[j] = q_cur[j];
            }
        }
    }
    return out;
}

std::vector<float> retime_trajectory_cosine_legacy(
    const double* path_mx7,
    size_t num_waypoints,
    double max_step_rad,
    int num_step_repeat,
    size_t max_frames) {
    if (num_waypoints == 0 || path_mx7 == nullptr) {
        throw std::invalid_argument("empty waypoint path");
    }
    if (max_step_rad <= 0.0 || num_step_repeat < 1) {
        throw std::invalid_argument("invalid legacy cosine retiming parameters");
    }

    std::vector<double> cum(num_waypoints, 0.0);
    for (size_t i = 0; i + 1 < num_waypoints; ++i) {
        double seg_inf = 0.0;
        const double* a = path_mx7 + i * kNumArmJoints;
        const double* b = path_mx7 + (i + 1) * kNumArmJoints;
        for (int j = 0; j < kNumArmJoints; ++j) {
            seg_inf = std::max(seg_inf, std::abs(b[j] - a[j]));
        }
        cum[i + 1] = cum[i] + seg_inf;
    }

    const double total_len = cum.back();
    if (total_len < 1e-6 || num_waypoints == 1) {
        const size_t n_out = num_waypoints * static_cast<size_t>(num_step_repeat);
        if (n_out > max_frames) throw std::runtime_error("command stream exceeds max_frames");
        std::vector<float> out(n_out * kNumArmJoints);
        for (size_t i = 0; i < num_waypoints; ++i) {
            for (int rep = 0; rep < num_step_repeat; ++rep) {
                float* dst = out.data() + (i * static_cast<size_t>(num_step_repeat) + static_cast<size_t>(rep)) * kNumArmJoints;
                for (int j = 0; j < kNumArmJoints; ++j) {
                    dst[j] = static_cast<float>(path_mx7[i * kNumArmJoints + j]);
                }
            }
        }
        return out;
    }

    const size_t n_steps = static_cast<size_t>(std::max<int64_t>(2, static_cast<int64_t>(std::ceil(total_len * (0.5 * kPi) / max_step_rad))));
    const size_t n_plan = n_steps + 1;
    const size_t n_out = n_plan * static_cast<size_t>(num_step_repeat);
    if (n_out > max_frames) {
        throw std::runtime_error("command stream exceeds max_frames");
    }

    std::vector<float> out(n_out * kNumArmJoints);
    size_t seg_cursor = 0;
    for (size_t k = 0; k < n_plan; ++k) {
        const double u = static_cast<double>(k) / static_cast<double>(n_steps);
        const double s = total_len * 0.5 * (1.0 - std::cos(kPi * u));
        while (seg_cursor + 2 < num_waypoints && cum[seg_cursor + 1] < s) {
            ++seg_cursor;
        }
        const double s0 = cum[seg_cursor];
        const double s1 = cum[seg_cursor + 1];
        const double alpha = (s1 > s0 + 1e-15) ? std::clamp((s - s0) / (s1 - s0), 0.0, 1.0) : 0.0;
        const double* qa = path_mx7 + seg_cursor * kNumArmJoints;
        const double* qb = path_mx7 + (seg_cursor + 1) * kNumArmJoints;
        for (int rep = 0; rep < num_step_repeat; ++rep) {
            float* dst = out.data() + (k * static_cast<size_t>(num_step_repeat) + static_cast<size_t>(rep)) * kNumArmJoints;
            for (int j = 0; j < kNumArmJoints; ++j) {
                dst[j] = static_cast<float>(qa[j] + alpha * (qb[j] - qa[j]));
            }
        }
    }
    return out;
}

std::vector<double> densify_path_rad(const double* path_mx7, size_t num_waypoints, double step_rad) {
    if (num_waypoints == 0 || path_mx7 == nullptr) return {};
    if (num_waypoints == 1 || step_rad <= 0.0) {
        return std::vector<double>(path_mx7, path_mx7 + num_waypoints * kNumArmJoints);
    }
    std::vector<double> out;
    out.reserve(num_waypoints * 4 * kNumArmJoints);
    out.insert(out.end(), path_mx7, path_mx7 + kNumArmJoints);
    for (size_t i = 0; i + 1 < num_waypoints; ++i) {
        const double* a = path_mx7 + i * kNumArmJoints;
        const double* b = path_mx7 + (i + 1) * kNumArmJoints;
        double d2 = 0.0;
        for (int j = 0; j < kNumArmJoints; ++j) {
            const double d = b[j] - a[j];
            d2 += d * d;
        }
        const int n_sub = std::max(1, static_cast<int>(std::ceil(std::sqrt(d2) / step_rad)));
        for (int k = 1; k <= n_sub; ++k) {
            const double alpha = static_cast<double>(k) / static_cast<double>(n_sub);
            for (int j = 0; j < kNumArmJoints; ++j) {
                out.push_back(a[j] + alpha * (b[j] - a[j]));
            }
        }
    }
    return out;
}

std::string command_sha256_f32(const float* commands_tx7, size_t num_frames) {
    // Assumes little-endian IEEE-754 float32 (standard x86_64/arm64 Linux).
    static_assert(sizeof(float) == 4, "float must be 32-bit");
    return sha256_bytes(commands_tx7, num_frames * kNumArmJoints * sizeof(float));
}

TrajectoryValidation validate_commands_f32(
    const float* commands_tx7,
    size_t num_frames,
    double max_step_rad,
    double limit_tol_rad,
    size_t max_frames) {
    TrajectoryValidation res;
    res.num_frames = num_frames;
    if (num_frames == 0 || num_frames > max_frames || commands_tx7 == nullptr) {
        res.ok = false;
        res.error = "trajectory frame count out of allowed range [1, max_frames]";
        return res;
    }

    const auto lim = fr3_check_limits_f32(commands_tx7, num_frames, limit_tol_rad);
    res.max_limit_violation_rad = lim.max_violation_rad;
    if (!lim.ok) {
        res.ok = false;
        res.error = "FR3 joint limit or finiteness violation at frame " + std::to_string(lim.first_bad_frame) +
                    " joint " + std::to_string(lim.bad_joint);
        return res;
    }

    double worst_step = 0.0;
    for (size_t t = 1; t < num_frames; ++t) {
        const float* prev = commands_tx7 + (t - 1) * kNumArmJoints;
        const float* curr = commands_tx7 + t * kNumArmJoints;
        for (int j = 0; j < kNumArmJoints; ++j) {
            const double d = std::abs(static_cast<double>(curr[j]) - static_cast<double>(prev[j]));
            if (d > worst_step) worst_step = d;
        }
    }
    res.max_step_rad = worst_step;
    if (worst_step > max_step_rad) {
        res.ok = false;
        res.error = "joint step " + std::to_string(worst_step) + " exceeds limit " + std::to_string(max_step_rad);
        return res;
    }

    res.command_sha256 = command_sha256_f32(commands_tx7, num_frames);
    return res;
}

}  // namespace fetchbench
