#include "fetchbench_core/exact_auditor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef FB_HAS_OPENMP
#include <omp.h>
#endif

namespace fetchbench {
namespace {

inline std::string display_body_name(int idx) {
    if (idx == 11) return "carried_goal";
    return kMovingBodyNames[idx];
}

struct FrameVerdict {
    bool hit = false;
    bool self_hit = false;
    bool scene_hit = false;
    bool carried_hit = false;
    double worst_pen_m = -1.0;
    std::string worst_body;
    std::string worst_partner;
};

struct BroadphaseQueryCtx {
    int moving_idx = 0;
    const std::vector<uint16_t>* static_ignore_masks = nullptr;
    const std::vector<std::string>* static_names = nullptr;
    fcl::CollisionRequestd request{8, true};
    bool hit = false;
    double worst_pen_m = -1.0;
    std::string worst_partner;
};

bool static_scene_callback(fcl::CollisionObjectd* o1, fcl::CollisionObjectd* o2, void* cdata) {
    auto* ctx = static_cast<BroadphaseQueryCtx*>(cdata);
    // One object is our moving body (user_data == nullptr), the other is a static body (user_data == idx + 1).
    uintptr_t u1 = reinterpret_cast<uintptr_t>(o1->getUserData());
    uintptr_t u2 = reinterpret_cast<uintptr_t>(o2->getUserData());
    const size_t static_idx = (u1 != 0) ? (u1 - 1) : (u2 - 1);

    if (((*ctx->static_ignore_masks)[static_idx] & static_cast<uint16_t>(1u << ctx->moving_idx)) != 0) {
        return false;  // Exempt pair; keep traversing.
    }

    fcl::CollisionResultd result;
    fcl::collide(o1, o2, ctx->request, result);
    if (result.isCollision()) {
        ctx->hit = true;
        double depth = 0.0;
        const size_t nc = result.numContacts();
        for (size_t k = 0; k < nc; ++k) {
            const double d = std::abs(result.getContact(k).penetration_depth);
            if (!std::isfinite(d)) {
                throw std::runtime_error("non-finite FCL contact penetration depth");
            }
            if (d > depth) depth = d;
        }
        if (depth > ctx->worst_pen_m) {
            ctx->worst_pen_m = depth;
            ctx->worst_partner = (*ctx->static_names)[static_idx];
        }
    }
    // Never terminate early so worst_pen_m & worst_body are deterministic across traversal orders.
    return false;
}

inline bool same_state(
    const double* q_a, double lf_a, double rf_a,
    const double* q_b, double lf_b, double rf_b) {
    if (lf_a != lf_b || rf_a != rf_b) return false;
    for (int j = 0; j < kNumArmJoints; ++j) {
        if (q_a[j] != q_b[j]) return false;
    }
    return true;
}

}  // namespace

int ExactMeshAuditor::moving_body_index(const std::string& name) {
    if (name == "carried_goal") return 11;
    for (int i = 0; i < kNumMovingBodies; ++i) {
        if (name == kMovingBodyNames[i]) return i;
    }
    return -1;
}

ExactMeshAuditor::BvhPtr ExactMeshAuditor::build_bvh(const TriMeshData& mesh) {
    if (mesh.vertices.empty() || mesh.triangles.empty()) {
        throw std::invalid_argument("cannot build FCL BVH from empty triangle mesh");
    }
    auto model = std::make_shared<BvhModel>();
    std::vector<fcl::Vector3d> pts;
    pts.reserve(mesh.vertices.size());
    for (const auto& v : mesh.vertices) {
        pts.emplace_back(v.x(), v.y(), v.z());
    }
    std::vector<fcl::Triangle> tris;
    tris.reserve(mesh.triangles.size());
    for (const auto& t : mesh.triangles) {
        tris.emplace_back(t[0], t[1], t[2]);
    }
    model->beginModel(static_cast<int>(tris.size()), static_cast<int>(pts.size()));
    model->addSubModel(pts, tris);
    model->endModel();
    return model;
}

ExactMeshAuditor::BvhPtr ExactMeshAuditor::get_or_load_bvh(const std::string& path) {
    {
        std::lock_guard<std::mutex> lock(cache_mu_);
        auto it = bvh_cache_.find(path);
        if (it != bvh_cache_.end()) {
            return it->second;
        }
    }
    TriMeshData mesh = load_triangle_mesh(path);
    BvhPtr bvh = build_bvh(mesh);
    {
        std::lock_guard<std::mutex> lock(cache_mu_);
        auto [it, _] = bvh_cache_.emplace(path, bvh);
        return it->second;
    }
}

namespace {

std::mutex g_digest_bvh_mu;
std::unordered_map<std::string, ExactMeshAuditor::BvhPtr> g_digest_bvh_cache;

ExactMeshAuditor::BvhPtr get_or_build_bvh_by_digest(const std::string& path, const std::string& digest) {
    {
        std::lock_guard<std::mutex> lock(g_digest_bvh_mu);
        auto it = g_digest_bvh_cache.find(digest);
        if (it != g_digest_bvh_cache.end()) {
            return it->second;
        }
    }
    TriMeshData mesh = load_triangle_mesh(path);
    auto bvh = ExactMeshAuditor::build_bvh(mesh);
    {
        std::lock_guard<std::mutex> lock(g_digest_bvh_mu);
        auto [it, _] = g_digest_bvh_cache.emplace(digest, std::move(bvh));
        return it->second;
    }
}

}  // namespace

ExactMeshAuditor::ExactMeshAuditor(
    const std::unordered_map<std::string, std::string>& robot_link_meshes,
    const std::unordered_map<std::string, std::string>& expected_sha256,
    bool verify_hashes) {
    for (int i = 0; i < kNumRobotLinks; ++i) {
        const std::string link_name = kMovingBodyNames[i];
        auto it = robot_link_meshes.find(link_name);
        if (it == robot_link_meshes.end()) {
            throw std::invalid_argument("missing required robot link collision mesh: " + link_name);
        }
        const std::string& path = it->second;
        const std::string digest = sha256_file(path);
        if (verify_hashes) {
            auto hit = expected_sha256.find(link_name);
            if (hit == expected_sha256.end()) {
                throw std::invalid_argument("missing pinned SHA-256 entry for robot link: " + link_name);
            }
            if (digest != hit->second) {
                throw std::runtime_error(link_name + ": mesh SHA-256 differs from pinned FetchBench robot collision mesh (" +
                                         digest + " != " + hit->second + ")");
            }
        }
        robot_digests_[i] = digest;
        robot_bvhs_[i] = get_or_build_bvh_by_digest(path, digest);
    }
}

AuditReport ExactMeshAuditor::audit_trajectory(
    const double* q_tx7,
    size_t num_frames,
    const double* fingers_tx2,
    const std::vector<StaticMeshInstance>& static_scene,
    const ContactPolicy& policy,
    const AuditOptions& options,
    const std::string& carried_mesh_path,
    const TriMeshData* carried_inline_mesh,
    const Eigen::Isometry3d* hand_from_object) {
    AuditReport report;
    if (num_frames == 0 || q_tx7 == nullptr) {
        return report;
    }

    // Optional densification (if densify_step_rad > 0, linearly interpolate q and fingers).
    std::vector<double> q_owned;
    std::vector<double> f_owned;
    const double* q_use = q_tx7;
    const double* f_use = fingers_tx2;
    size_t T = num_frames;

    if (options.densify_step_rad > 0.0 && num_frames >= 2) {
        q_owned.reserve(num_frames * 2 * kNumArmJoints);
        if (fingers_tx2) f_owned.reserve(num_frames * 4);
        q_owned.insert(q_owned.end(), q_tx7, q_tx7 + kNumArmJoints);
        if (fingers_tx2) f_owned.insert(f_owned.end(), fingers_tx2, fingers_tx2 + 2);
        for (size_t i = 0; i + 1 < num_frames; ++i) {
            const double* a = q_tx7 + i * kNumArmJoints;
            const double* b = q_tx7 + (i + 1) * kNumArmJoints;
            double d2 = 0.0;
            for (int j = 0; j < kNumArmJoints; ++j) {
                const double d = b[j] - a[j];
                d2 += d * d;
            }
            const int n_sub = std::max(1, static_cast<int>(std::ceil(std::sqrt(d2) / options.densify_step_rad)));
            for (int k = 1; k <= n_sub; ++k) {
                const double alpha = static_cast<double>(k) / static_cast<double>(n_sub);
                for (int j = 0; j < kNumArmJoints; ++j) {
                    q_owned.push_back(a[j] + alpha * (b[j] - a[j]));
                }
                if (fingers_tx2) {
                    const double* fa = fingers_tx2 + i * 2;
                    const double* fb = fingers_tx2 + (i + 1) * 2;
                    f_owned.push_back(fa[0] + alpha * (fb[0] - fa[0]));
                    f_owned.push_back(fa[1] + alpha * (fb[1] - fa[1]));
                }
            }
        }
        q_use = q_owned.data();
        f_use = fingers_tx2 ? f_owned.data() : nullptr;
        T = q_owned.size() / kNumArmJoints;
    }

    report.audited_pts = static_cast<int64_t>(T);

    // Check joint limits and maximum adjacent joint step.
    const auto lim = fr3_check_limits_f64(q_use, T, options.joint_limit_tol_rad);
    report.limit_violated = !lim.ok;
    double max_step = 0.0;
    for (size_t t = 1; t < T; ++t) {
        const double* p = q_use + (t - 1) * kNumArmJoints;
        const double* c = q_use + t * kNumArmJoints;
        for (int j = 0; j < kNumArmJoints; ++j) {
            max_step = std::max(max_step, std::abs(c[j] - p[j]));
        }
    }
    report.max_step_rad = max_step;

    const bool has_carried = options.is_retrieval && (hand_from_object != nullptr) &&
                             (!carried_mesh_path.empty() || carried_inline_mesh != nullptr);
    BvhPtr carried_bvh;
    if (has_carried) {
        carried_bvh = !carried_mesh_path.empty() ? get_or_load_bvh(carried_mesh_path)
                                                 : build_bvh(*carried_inline_mesh);
    }
    const int n_moving = has_carried ? kNumMovingBodies : kNumRobotLinks;
    const int first_moving = options.check_link0 ? 0 : 1;

    // Preload static BVHs & compact bitmask ignore table.
    const size_t n_static = static_scene.size();
    std::vector<BvhPtr> static_bvhs(n_static);
    std::vector<std::string> static_names(n_static);
    std::vector<Eigen::Isometry3d> static_tfs(n_static);
    std::vector<uint16_t> static_ignore_masks(n_static, 0);

    std::unordered_map<std::string, size_t> static_name_to_idx;
    static_name_to_idx.reserve(n_static * 2 + 1);
    for (size_t s = 0; s < n_static; ++s) {
        static_names[s] = static_scene[s].name;
        static_tfs[s] = static_scene[s].world_from_mesh;
        static_bvhs[s] = !static_scene[s].mesh_path.empty()
                             ? get_or_load_bvh(static_scene[s].mesh_path)
                             : build_bvh(static_scene[s].inline_mesh);
        static_name_to_idx[static_names[s]] = s;
    }
    for (const auto& [m_idx, s_name] : policy.scene_ignore_pairs) {
        if (m_idx < 0 || m_idx >= kNumMovingBodies) continue;
        auto it = static_name_to_idx.find(s_name);
        if (it != static_name_to_idx.end()) {
            static_ignore_masks[it->second] |= static_cast<uint16_t>(1u << m_idx);
        }
    }

    // Build list of active non-exempt self-collision pairs (a < b).
    std::vector<std::pair<int, int>> self_pairs;
    if (options.check_self_collision) {
        for (int a = first_moving; a < n_moving; ++a) {
            for (int b = a + 1; b < n_moving; ++b) {
                const bool exempt = ((policy.self_ignore_mask[a] & static_cast<uint16_t>(1u << b)) != 0) ||
                                    ((policy.self_ignore_mask[b] & static_cast<uint16_t>(1u << a)) != 0);
                if (!exempt) {
                    self_pairs.emplace_back(a, b);
                }
            }
        }
    }

    // Determine start frame (k_start = 1 for retrieval if skip_first_frame && T > 1).
    const size_t k_start = (options.skip_first_frame && T > 1) ? 1 : 0;
    report.audited_pts = static_cast<int64_t>(T - k_start);

    // Exact consecutive-frame deduplication (halves work for num_step_repeat=2 and hold frames!).
    std::vector<size_t> unique_frame_indices;
    unique_frame_indices.reserve(T);
    std::vector<size_t> frame_to_unique(T, static_cast<size_t>(-1));
    int64_t dedup_skipped = 0;

    for (size_t t = k_start; t < T; ++t) {
        const double lf = f_use ? f_use[t * 2 + 0] : kFingerMaxM;
        const double rf = f_use ? f_use[t * 2 + 1] : kFingerMaxM;
        if (!unique_frame_indices.empty()) {
            const size_t prev_t = unique_frame_indices.back();
            const double plf = f_use ? f_use[prev_t * 2 + 0] : kFingerMaxM;
            const double prf = f_use ? f_use[prev_t * 2 + 1] : kFingerMaxM;
            if (same_state(q_use + t * kNumArmJoints, lf, rf,
                           q_use + prev_t * kNumArmJoints, plf, prf)) {
                frame_to_unique[t] = unique_frame_indices.size() - 1;
                ++dedup_skipped;
                continue;
            }
        }
        frame_to_unique[t] = unique_frame_indices.size();
        unique_frame_indices.push_back(t);
    }
    report.dedup_frames_skipped = dedup_skipped;

    const size_t U = unique_frame_indices.size();
    std::vector<FrameVerdict> verdicts(U);
    std::exception_ptr thread_err = nullptr;

    const int requested_threads = options.num_threads;
#ifdef FB_HAS_OPENMP
    const int n_threads = (requested_threads > 0)
                              ? requested_threads
                              : ((U >= 32) ? omp_get_max_threads() : 1);
#else
    (void)requested_threads;
    const int n_threads = 1;
#endif

#ifdef FB_HAS_OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1 && U >= 32)
#endif
    {
        // Per-thread FCL objects + DynamicAABBTree manager sharing immutable BVH models (zero race conditions!).
        std::vector<std::unique_ptr<fcl::CollisionObjectd>> local_static_objs;
        local_static_objs.reserve(n_static);
        std::vector<fcl::CollisionObjectd*> local_static_ptrs;
        local_static_ptrs.reserve(n_static);
        for (size_t s = 0; s < n_static; ++s) {
            auto obj = std::make_unique<fcl::CollisionObjectd>(static_bvhs[s], static_tfs[s]);
            obj->setUserData(reinterpret_cast<void*>(static_cast<uintptr_t>(s + 1)));
            local_static_ptrs.push_back(obj.get());
            local_static_objs.push_back(std::move(obj));
        }
        fcl::DynamicAABBTreeCollisionManagerd mgr;
        if (!local_static_ptrs.empty()) {
            mgr.registerObjects(local_static_ptrs);
            mgr.setup();
        }

        std::array<std::unique_ptr<fcl::CollisionObjectd>, kNumMovingBodies> local_moving;
        for (int b = 0; b < kNumRobotLinks; ++b) {
            local_moving[b] = std::make_unique<fcl::CollisionObjectd>(robot_bvhs_[b]);
            local_moving[b]->setUserData(nullptr);
        }
        if (has_carried) {
            local_moving[11] = std::make_unique<fcl::CollisionObjectd>(carried_bvh);
            local_moving[11]->setUserData(nullptr);
        }

        const fcl::CollisionRequestd detail_req(8, true);
        std::array<Eigen::Isometry3d, kNumMovingBodies> poses;

#ifdef FB_HAS_OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (int64_t ui = 0; ui < static_cast<int64_t>(U); ++ui) {
            try {
                const size_t t = unique_frame_indices[static_cast<size_t>(ui)];
                const double lf = f_use ? f_use[t * 2 + 0] : kFingerMaxM;
                const double rf = f_use ? f_use[t * 2 + 1] : kFingerMaxM;
                fr3_collision_poses(
                    q_use + t * kNumArmJoints,
                    lf, rf,
                    has_carried ? hand_from_object : nullptr,
                    has_carried ? options.carried_z_lift_m : 0.0,
                    poses);

                for (int b = first_moving; b < n_moving; ++b) {
                    local_moving[b]->setTransform(poses[b]);
                    local_moving[b]->computeAABB();
                }

                FrameVerdict v;

                // 1. Self-collision checks (fast AABB reject + exact FCL BVH).
                for (const auto& [a, b] : self_pairs) {
                    if (!local_moving[a]->getAABB().overlap(local_moving[b]->getAABB())) {
                        continue;
                    }
                    fcl::CollisionResultd res;
                    fcl::collide(local_moving[a].get(), local_moving[b].get(), detail_req, res);
                    if (res.isCollision()) {
                        v.hit = true;
                        v.self_hit = true;
                        if (a == 11 || b == 11) v.carried_hit = true;
                        double depth = 0.0;
                        for (size_t k = 0; k < res.numContacts(); ++k) {
                            const double d = std::abs(res.getContact(k).penetration_depth);
                            if (!std::isfinite(d)) {
                                throw std::runtime_error("non-finite FCL self-collision penetration depth");
                            }
                            if (d > depth) depth = d;
                        }
                        if (depth > v.worst_pen_m) {
                            v.worst_pen_m = depth;
                            v.worst_body = display_body_name(a) + "/" + display_body_name(b);
                            v.worst_partner = display_body_name(b);
                        }
                    }
                }

                // 2. Moving-vs-static scene checks via DynamicAABBTree broadphase.
                if (n_static > 0) {
                    for (int b = first_moving; b < n_moving; ++b) {
                        BroadphaseQueryCtx ctx;
                        ctx.moving_idx = b;
                        ctx.static_ignore_masks = &static_ignore_masks;
                        ctx.static_names = &static_names;
                        ctx.request = detail_req;
                        mgr.collide(local_moving[b].get(), &ctx, static_scene_callback);
                        if (ctx.hit) {
                            v.hit = true;
                            v.scene_hit = true;
                            if (b == 11) v.carried_hit = true;
                            if (ctx.worst_pen_m > v.worst_pen_m) {
                                v.worst_pen_m = ctx.worst_pen_m;
                                v.worst_body = display_body_name(b);
                                v.worst_partner = ctx.worst_partner;
                            }
                        }
                    }
                }

                verdicts[static_cast<size_t>(ui)] = std::move(v);
            } catch (...) {
#ifdef FB_HAS_OPENMP
#pragma omp critical
#endif
                {
                    if (!thread_err) thread_err = std::current_exception();
                }
            }
        }
    }

    if (thread_err) {
        std::rethrow_exception(thread_err);
    }

    // Deterministic ordered reduction across frames [k_start, T).
    double worst_pen_m = -1.0;
    for (size_t t = k_start; t < T; ++t) {
        const auto& v = verdicts[frame_to_unique[t]];
        if (!v.hit) continue;
        if (report.col_steps == 0) {
            report.col_step = static_cast<int64_t>(t);
        }
        ++report.col_steps;
        if (v.self_hit) ++report.self_col_steps;
        if (v.scene_hit) ++report.scene_col_steps;
        if (v.carried_hit) ++report.carried_col_steps;
        if (v.worst_pen_m > worst_pen_m || report.col_body.empty()) {
            worst_pen_m = v.worst_pen_m;
            report.col_body = v.worst_body;
            report.col_partner = v.worst_partner;
        }
    }
    report.max_pen_mm = std::round(std::max(0.0, worst_pen_m) * 1e6) / 1e3;
    return report;
}

}  // namespace fetchbench
