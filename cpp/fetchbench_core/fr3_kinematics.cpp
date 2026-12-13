#include "fetchbench_core/fr3_kinematics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef FB_HAS_OPENMP
#include <omp.h>
#endif

namespace fetchbench {
namespace {

struct FixedOrigin {
    double xyz[3];
    double rpy[3];
};

// Exact origins from FetchBench franka_r3_cvx.urdf (panda_joint1..7 + panda_hand_joint).
constexpr std::array<FixedOrigin, 8> kUrdfChain = {{
    {{0.0, 0.0, 0.333}, {0.0, 0.0, 0.0}},                  // panda_joint1 -> link1
    {{0.0, 0.0, 0.0}, {-1.57079632679, 0.0, 0.0}},         // panda_joint2 -> link2
    {{0.0, -0.316, 0.0}, {1.57079632679, 0.0, 0.0}},       // panda_joint3 -> link3
    {{0.0825, 0.0, 0.0}, {1.57079632679, 0.0, 0.0}},       // panda_joint4 -> link4
    {{-0.0825, 0.384, 0.0}, {-1.57079632679, 0.0, 0.0}},   // panda_joint5 -> link5
    {{0.0, 0.0, 0.0}, {1.57079632679, 0.0, 0.0}},          // panda_joint6 -> link6
    {{0.088, 0.0, 0.0}, {1.57079632679, 0.0, 0.0}},        // panda_joint7 -> link7
    {{0.0, 0.0, 0.107}, {0.0, 0.0, -0.785398163397}},      // panda_hand_joint -> hand
}};

inline Eigen::Matrix3d rpy_to_matrix(double r, double p, double y) {
    const double cr = std::cos(r), sr = std::sin(r);
    const double cp = std::cos(p), sp = std::sin(p);
    const double cy = std::cos(y), sy = std::sin(y);
    Eigen::Matrix3d R;
    R(0, 0) = cy * cp;
    R(0, 1) = cy * sp * sr - sy * cr;
    R(0, 2) = cy * sp * cr + sy * sr;
    R(1, 0) = sy * cp;
    R(1, 1) = sy * sp * sr + cy * cr;
    R(1, 2) = sy * sp * cr - cy * sr;
    R(2, 0) = -sp;
    R(2, 1) = cp * sr;
    R(2, 2) = cp * cr;
    return R;
}

struct PrecomputedChain {
    std::array<Eigen::Matrix3d, 8> R;
    std::array<Eigen::Vector3d, 8> t;
    Eigen::Matrix3d R_right_finger;

    PrecomputedChain() {
        for (int i = 0; i < 8; ++i) {
            R[i] = rpy_to_matrix(kUrdfChain[i].rpy[0], kUrdfChain[i].rpy[1], kUrdfChain[i].rpy[2]);
            t[i] = Eigen::Vector3d(kUrdfChain[i].xyz[0], kUrdfChain[i].xyz[1], kUrdfChain[i].xyz[2]);
        }
        // panda_rightfinger collision origin rpy="0 0 3.14159265359"
        R_right_finger = Eigen::Matrix3d::Identity();
        R_right_finger(0, 0) = -1.0;
        R_right_finger(1, 1) = -1.0;
    }
};

const PrecomputedChain& chain() {
    static const PrecomputedChain kChain;
    return kChain;
}

inline Eigen::Matrix3d rot_z(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    Eigen::Matrix3d R;
    R << c, -s, 0.0,
         s,  c, 0.0,
         0.0, 0.0, 1.0;
    return R;
}

inline void write_iso_rowmajor(const Eigen::Isometry3d& iso, double* dst16) {
    const Eigen::Matrix4d m = iso.matrix();
    // Eigen is column-major by default; write explicit row-major 4x4.
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            dst16[r * 4 + c] = m(r, c);
        }
    }
}

}  // namespace

Eigen::Matrix3d quat_wxyz_to_matrix(double w, double x, double y, double z) {
    const double n2 = w * w + x * x + y * y + z * z;
    if (!std::isfinite(n2) || n2 < 1e-24) {
        return Eigen::Matrix3d::Identity();
    }
    const double inv_n = 1.0 / std::sqrt(n2);
    w *= inv_n;
    x *= inv_n;
    y *= inv_n;
    z *= inv_n;
    Eigen::Matrix3d R;
    R(0, 0) = 1.0 - 2.0 * (y * y + z * z);
    R(0, 1) = 2.0 * (x * y - z * w);
    R(0, 2) = 2.0 * (x * z + y * w);
    R(1, 0) = 2.0 * (x * y + z * w);
    R(1, 1) = 1.0 - 2.0 * (x * x + z * z);
    R(1, 2) = 2.0 * (y * z - x * w);
    R(2, 0) = 2.0 * (x * z - y * w);
    R(2, 1) = 2.0 * (y * z + x * w);
    R(2, 2) = 1.0 - 2.0 * (x * x + y * y);
    return R;
}

Eigen::Matrix3d quat_xyzw_to_matrix(double x, double y, double z, double w) {
    return quat_wxyz_to_matrix(w, x, y, z);
}

Eigen::Isometry3d pose_pq7_wxyz_to_iso(const double pq7[7]) {
    Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
    iso.linear() = quat_wxyz_to_matrix(pq7[3], pq7[4], pq7[5], pq7[6]);
    iso.translation() = Eigen::Vector3d(pq7[0], pq7[1], pq7[2]);
    return iso;
}

Eigen::Isometry3d fr3_hand_pose(const double q[kNumArmJoints]) {
    const auto& ch = chain();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    for (int i = 0; i < 7; ++i) {
        t += R * ch.t[i];
        R = (R * ch.R[i]) * rot_z(q[i]);
    }
    t += R * ch.t[7];
    R = R * ch.R[7];
    Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
    iso.linear() = R;
    iso.translation() = t;
    return iso;
}

void fr3_collision_poses(
    const double q[kNumArmJoints],
    double left_finger_m,
    double right_finger_m,
    const Eigen::Isometry3d* hand_from_object,
    double carried_z_lift_m,
    std::array<Eigen::Isometry3d, kNumMovingBodies>& out_poses) {
    const auto& ch = chain();

    out_poses[0] = Eigen::Isometry3d::Identity();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();

    for (int i = 0; i < 7; ++i) {
        t += R * ch.t[i];
        R = (R * ch.R[i]) * rot_z(q[i]);
        out_poses[i + 1].setIdentity();
        out_poses[i + 1].linear() = R;
        out_poses[i + 1].translation() = t;
    }

    // panda_hand (index 8)
    t += R * ch.t[7];
    R = R * ch.R[7];
    out_poses[8].setIdentity();
    out_poses[8].linear() = R;
    out_poses[8].translation() = t;

    // panda_leftfinger (index 9)
    const double lf = std::clamp(left_finger_m, kFingerMinM, kFingerMaxM);
    const double rf = std::clamp(right_finger_m, kFingerMinM, kFingerMaxM);

    out_poses[9].setIdentity();
    out_poses[9].linear() = R;
    out_poses[9].translation() = t + R * Eigen::Vector3d(0.0, lf, kFingerMountZM);

    // panda_rightfinger (index 10)
    out_poses[10].setIdentity();
    out_poses[10].linear() = R * ch.R_right_finger;
    out_poses[10].translation() = t + R * Eigen::Vector3d(0.0, -rf, kFingerMountZM);

    // carried_object (index 11)
    if (hand_from_object != nullptr) {
        out_poses[11] = out_poses[8] * (*hand_from_object);
        if (carried_z_lift_m != 0.0) {
            out_poses[11].translation().z() += carried_z_lift_m;
        }
    } else {
        out_poses[11] = Eigen::Isometry3d::Identity();
    }
}

void fr3_fk_batch(
    const double* q_tx7,
    size_t num_frames,
    const double* fingers_tx2,
    const Eigen::Isometry3d* hand_from_object,
    double carried_z_lift_m,
    double* out_txbx4x4) {
    const int n_bodies = (hand_from_object != nullptr) ? kNumMovingBodies : kNumRobotLinks;
    const size_t stride_frame = static_cast<size_t>(n_bodies) * 16;

#ifdef FB_HAS_OPENMP
#pragma omp parallel for schedule(static) if (num_frames >= 128)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(num_frames); ++i) {
        const size_t idx = static_cast<size_t>(i);
        std::array<Eigen::Isometry3d, kNumMovingBodies> poses;
        const double lf = fingers_tx2 ? fingers_tx2[idx * 2 + 0] : kFingerMaxM;
        const double rf = fingers_tx2 ? fingers_tx2[idx * 2 + 1] : kFingerMaxM;
        fr3_collision_poses(q_tx7 + idx * kNumArmJoints, lf, rf, hand_from_object, carried_z_lift_m, poses);
        double* dst = out_txbx4x4 + idx * stride_frame;
        for (int b = 0; b < n_bodies; ++b) {
            write_iso_rowmajor(poses[b], dst + static_cast<size_t>(b) * 16);
        }
    }
}

template <typename Scalar>
static JointLimitResult check_limits_impl(const Scalar* q_tx7, size_t num_frames, double tol_rad) {
    JointLimitResult res;
    for (size_t t = 0; t < num_frames; ++t) {
        const Scalar* row = q_tx7 + t * kNumArmJoints;
        for (int j = 0; j < kNumArmJoints; ++j) {
            const double v = static_cast<double>(row[j]);
            if (!std::isfinite(v)) {
                res.ok = false;
                if (res.first_bad_frame < 0) {
                    res.first_bad_frame = static_cast<int64_t>(t);
                    res.bad_joint = j;
                }
                res.max_violation_rad = std::numeric_limits<double>::infinity();
                return res;
            }
            const double lo_viol = (kFr3QMin[j] - tol_rad) - v;
            const double hi_viol = v - (kFr3QMax[j] + tol_rad);
            const double viol = std::max(lo_viol, hi_viol);
            if (viol > 0.0) {
                res.ok = false;
                if (res.first_bad_frame < 0) {
                    res.first_bad_frame = static_cast<int64_t>(t);
                    res.bad_joint = j;
                }
                if (viol > res.max_violation_rad) {
                    res.max_violation_rad = viol;
                }
            }
        }
    }
    return res;
}

JointLimitResult fr3_check_limits_f64(const double* q_tx7, size_t num_frames, double tol_rad) {
    return check_limits_impl<double>(q_tx7, num_frames, tol_rad);
}

JointLimitResult fr3_check_limits_f32(const float* q_tx7, size_t num_frames, double tol_rad) {
    return check_limits_impl<float>(q_tx7, num_frames, tol_rad);
}

int64_t fr3_match_pose_goal(
    const double q[kNumArmJoints],
    const double* targets_mx7,
    size_t num_targets,
    double pre_offset_m,
    double pos_tol_m,
    double rot_tol_rad) {
    if (num_targets == 0 || targets_mx7 == nullptr) {
        return -1;
    }
    const Eigen::Isometry3d hand = fr3_hand_pose(q);
    const Eigen::Matrix3d Rh = hand.linear();
    const Eigen::Vector3d th = hand.translation();

    for (size_t i = 0; i < num_targets; ++i) {
        const double* row = targets_mx7 + i * 7;
        const double w = row[3], x = row[4], y = row[5], z = row[6];
        const double n = std::sqrt(w * w + x * x + y * y + z * z);
        if (!std::isfinite(n) || std::abs(n - 1.0) > 1e-4) {
            throw std::invalid_argument("invalid grasp quaternion norm");
        }
        const Eigen::Matrix3d Rg = quat_wxyz_to_matrix(w, x, y, z);
        const Eigen::Vector3d tg(row[0], row[1], row[2]);
        const Eigen::Vector3d p_pre = tg - pre_offset_m * Rg.col(2);
        const double pos_err = (th - p_pre).norm();
        if (pos_err > pos_tol_m) {
            continue;
        }
        const double cos_ang = std::clamp(((Rg.transpose() * Rh).trace() - 1.0) * 0.5, -1.0, 1.0);
        const double ang_err = std::acos(cos_ang);
        if (ang_err <= rot_tol_rad) {
            return static_cast<int64_t>(i);
        }
    }
    return -1;
}

int64_t fr3_match_joint_goal(
    const double q[kNumArmJoints],
    const double* targets_mx7,
    size_t num_targets,
    double joint_tol_rad) {
    if (num_targets == 0 || targets_mx7 == nullptr) {
        return -1;
    }
    for (size_t i = 0; i < num_targets; ++i) {
        const double* row = targets_mx7 + i * 7;
        bool match = true;
        for (int j = 0; j < kNumArmJoints; ++j) {
            if (std::abs(row[j] - q[j]) > joint_tol_rad) {
                match = false;
                break;
            }
        }
        if (match) {
            return static_cast<int64_t>(i);
        }
    }
    return -1;
}

So3CheckResult check_so3_batch(const double* mats_mx3x3, size_t num_mats, double tol) {
    So3CheckResult res;
    if (num_mats == 0) {
        return res;
    }
    res.min_det = std::numeric_limits<double>::infinity();
    res.max_det = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < num_mats; ++i) {
        const double* m = mats_mx3x3 + i * 9;
        Eigen::Matrix3d R;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const double v = m[r * 3 + c];
                if (!std::isfinite(v) || std::abs(v) >= 2.0) {
                    res.ok = false;
                    res.max_ortho_err = std::numeric_limits<double>::infinity();
                    return res;
                }
                R(r, c) = v;
            }
        }
        const double err = (R.transpose() * R - Eigen::Matrix3d::Identity()).norm();
        const double det = R.determinant();
        res.max_ortho_err = std::max(res.max_ortho_err, err);
        res.min_det = std::min(res.min_det, det);
        res.max_det = std::max(res.max_det, det);
        if (err >= tol || std::abs(det - 1.0) >= tol) {
            res.ok = false;
        }
    }
    return res;
}

}  // namespace fetchbench
