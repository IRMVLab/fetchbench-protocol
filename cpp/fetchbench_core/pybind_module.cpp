#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "fetchbench_core/exact_auditor.hpp"
#include "fetchbench_core/fr3_kinematics.hpp"
#include "fetchbench_core/geometry_ops.hpp"
#include "fetchbench_core/mesh_loader.hpp"
#include "fetchbench_core/trajectory.hpp"

namespace py = pybind11;
using namespace fetchbench;

namespace {

Eigen::Isometry3d array_to_isometry(const py::array_t<double, py::array::c_style | py::array::forcecast>& arr) {
    auto buf = arr.request();
    if (buf.ndim != 2 || buf.shape[0] != 4 || buf.shape[1] != 4) {
        throw std::invalid_argument("expected (4, 4) rigid transform matrix");
    }
    const double* p = static_cast<const double*>(buf.ptr);
    Eigen::Matrix4d m;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const double v = p[r * 4 + c];
            if (!std::isfinite(v)) throw std::invalid_argument("non-finite rigid transform");
            m(r, c) = v;
        }
    }
    const Eigen::Matrix3d R = m.block<3, 3>(0, 0);
    if ((R.transpose() * R - Eigen::Matrix3d::Identity()).norm() > 1e-4 || std::abs(R.determinant() - 1.0) > 1e-4) {
        throw std::invalid_argument("transform rotation is not in SO(3)");
    }
    Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
    iso.linear() = R;
    iso.translation() = m.block<3, 1>(0, 3);
    return iso;
}

TriMeshData arrays_to_trimesh(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& verts,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& faces) {
    auto vb = verts.request();
    auto fb = faces.request();
    if (vb.ndim != 2 || vb.shape[1] != 3 || fb.ndim != 2 || fb.shape[1] != 3) {
        throw std::invalid_argument("expected verts (V, 3) and faces (F, 3)");
    }
    TriMeshData out;
    const size_t nv = static_cast<size_t>(vb.shape[0]);
    const size_t nf = static_cast<size_t>(fb.shape[0]);
    out.vertices.resize(nv);
    out.triangles.resize(nf);
    const double* vp = static_cast<const double*>(vb.ptr);
    const int32_t* fp = static_cast<const int32_t*>(fb.ptr);
    for (size_t i = 0; i < nv; ++i) {
        out.vertices[i] = Eigen::Vector3d(vp[i * 3 + 0], vp[i * 3 + 1], vp[i * 3 + 2]);
    }
    for (size_t i = 0; i < nf; ++i) {
        out.triangles[i] = Eigen::Vector3i(fp[i * 3 + 0], fp[i * 3 + 1], fp[i * 3 + 2]);
    }
    return out;
}

ContactPolicy parse_contact_policy(const py::dict& d) {
    ContactPolicy pol;
    if (d.contains("ignore_self_pairs")) {
        for (auto item : d["ignore_self_pairs"].cast<py::sequence>()) {
            auto pair = item.cast<std::pair<std::string, std::string>>();
            const int a = ExactMeshAuditor::moving_body_index(pair.first);
            const int b = ExactMeshAuditor::moving_body_index(pair.second);
            if (a < 0 || b < 0) {
                throw std::invalid_argument("unknown moving body in ignore_self_pairs: " + pair.first + ", " + pair.second);
            }
            pol.self_ignore_mask[a] |= static_cast<uint16_t>(1u << b);
            pol.self_ignore_mask[b] |= static_cast<uint16_t>(1u << a);
        }
    }
    if (d.contains("ignore_scene_pairs")) {
        for (auto item : d["ignore_scene_pairs"].cast<py::sequence>()) {
            auto pair = item.cast<std::pair<std::string, std::string>>();
            const int a = ExactMeshAuditor::moving_body_index(pair.first);
            if (a < 0) {
                throw std::invalid_argument("unknown moving body in ignore_scene_pairs: " + pair.first);
            }
            pol.scene_ignore_pairs.emplace_back(a, pair.second);
        }
    }
    return pol;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++17 FetchBench core: FR3 kinematics, FCL exact-mesh auditor, geometry ops, and trajectory retimer.";

    // Constants
    m.attr("FR3_Q_MIN") = py::array_t<double>(kNumArmJoints, kFr3QMin.data());
    m.attr("FR3_Q_MAX") = py::array_t<double>(kNumArmJoints, kFr3QMax.data());
    m.attr("FR3_V_MAX") = py::array_t<double>(kNumArmJoints, kFr3VMax.data());
    m.attr("FR3_A_MAX") = py::array_t<double>(kNumArmJoints, kFr3AMax.data());
    m.attr("MOVING_BODY_NAMES") = std::vector<std::string>(kMovingBodyNames.begin(), kMovingBodyNames.end());
    m.attr("URDF_EXPECTED_SHA256") = std::string(kUrdfExpectedSha256);

    // Kinematics
    m.def("hand_pose", [](py::array_t<double, py::array::c_style | py::array::forcecast> q_arr) {
        auto b = q_arr.request();
        if (b.size != kNumArmJoints) throw std::invalid_argument("expected 7 joint angles");
        Eigen::Isometry3d iso = fr3_hand_pose(static_cast<const double*>(b.ptr));
        py::array_t<double> out({4, 4});
        double* dst = static_cast<double*>(out.request().ptr);
        const Eigen::Matrix4d mat = iso.matrix();
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                dst[r * 4 + c] = mat(r, c);
        return out;
    }, py::arg("q"), "Exact FetchBench FR3 panda_hand 4x4 transform in robot base frame.");

    m.def("fk_batch", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> q_arr,
        py::object fingers_obj,
        py::object attachment_obj,
        double carried_z_lift_m) {
        auto qb = q_arr.request();
        if (qb.ndim != 2 || qb.shape[1] != kNumArmJoints) {
            throw std::invalid_argument("expected q of shape (T, 7)");
        }
        const size_t T = static_cast<size_t>(qb.shape[0]);
        py::array_t<double, py::array::c_style | py::array::forcecast> f_arr;
        const double* f_ptr = nullptr;
        if (!fingers_obj.is_none()) {
            f_arr = fingers_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            auto fb = f_arr.request();
            if (fb.ndim != 2 || fb.shape[0] != static_cast<py::ssize_t>(T) || fb.shape[1] != 2) {
                throw std::invalid_argument("expected fingers of shape (T, 2)");
            }
            f_ptr = static_cast<const double*>(fb.ptr);
        }
        Eigen::Isometry3d att;
        const Eigen::Isometry3d* att_ptr = nullptr;
        if (!attachment_obj.is_none()) {
            att = array_to_isometry(attachment_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
            att_ptr = &att;
        }
        const int n_bodies = att_ptr ? kNumMovingBodies : kNumRobotLinks;
        py::array_t<double> out({static_cast<py::ssize_t>(T), static_cast<py::ssize_t>(n_bodies),
                                 static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(4)});
        double* out_ptr = static_cast<double*>(out.request().ptr);
        const double* q_ptr = static_cast<const double*>(qb.ptr);
        {
            py::gil_scoped_release release;
            fr3_fk_batch(q_ptr, T, f_ptr, att_ptr, carried_z_lift_m, out_ptr);
        }
        return out;
    }, py::arg("q"), py::arg("fingers") = py::none(), py::arg("attachment") = py::none(),
       py::arg("carried_z_lift_m") = 0.0,
       "Vectorized OpenMP FR3 collision-link FK returning (T, 11|12, 4, 4) float64.");

    m.def("check_limits", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> q_arr,
        double tol) -> bool {
        auto b = q_arr.request();
        if (b.ndim == 1) {
            if (b.shape[0] != 7) throw std::invalid_argument("expected q of length 7");
            return fr3_check_limits_f64(static_cast<const double*>(b.ptr), 1, tol).ok;
        }
        if (b.ndim != 2 || b.shape[1] != 7) throw std::invalid_argument("expected q of shape (T, 7)");
        return fr3_check_limits_f64(static_cast<const double*>(b.ptr), static_cast<size_t>(b.shape[0]), tol).ok;
    }, py::arg("q"), py::arg("tol") = 1e-4, "Check FR3 joint limits and finiteness.");

    m.def("match_pose_goal", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> q_arr,
        py::array_t<double, py::array::c_style | py::array::forcecast> targets_arr,
        double pre_offset_m, double pos_tol_m, double rot_tol_rad) -> py::object {
        auto qb = q_arr.request();
        auto tb = targets_arr.request();
        if (qb.size != 7) throw std::invalid_argument("expected q of length 7");
        if (tb.size == 0) return py::none();
        if (tb.ndim != 2 || tb.shape[1] != 7) throw std::invalid_argument("expected targets of shape (M, 7)");
        const int64_t idx = fr3_match_pose_goal(
            static_cast<const double*>(qb.ptr),
            static_cast<const double*>(tb.ptr),
            static_cast<size_t>(tb.shape[0]),
            pre_offset_m, pos_tol_m, rot_tol_rad);
        if (idx < 0) return py::none();
        return py::int_(idx);
    }, py::arg("q"), py::arg("targets_pq7"), py::arg("pre_offset_m") = 0.04,
       py::arg("pos_tol_m") = 0.005, py::arg("rot_tol_rad") = 0.05);

    m.def("match_joint_goal", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> q_arr,
        py::array_t<double, py::array::c_style | py::array::forcecast> targets_arr,
        double joint_tol_rad) -> py::object {
        auto qb = q_arr.request();
        auto tb = targets_arr.request();
        if (qb.size != 7) throw std::invalid_argument("expected q of length 7");
        if (tb.size == 0) return py::none();
        if (tb.ndim != 2 || tb.shape[1] != 7) throw std::invalid_argument("expected targets of shape (M, 7)");
        const int64_t idx = fr3_match_joint_goal(
            static_cast<const double*>(qb.ptr),
            static_cast<const double*>(tb.ptr),
            static_cast<size_t>(tb.shape[0]),
            joint_tol_rad);
        if (idx < 0) return py::none();
        return py::int_(idx);
    }, py::arg("q"), py::arg("targets_q7"), py::arg("joint_tol_rad") = 0.001);

    m.def("check_so3_batch", [](py::array_t<double, py::array::c_style | py::array::forcecast> mats, double tol) {
        auto b = mats.request();
        if (b.size == 0) {
            py::dict d;
            d["ok"] = true; d["max_ortho_err"] = 0.0; d["min_det"] = 1.0; d["max_det"] = 1.0;
            return d;
        }
        if (b.ndim != 3 || b.shape[1] != 3 || b.shape[2] != 3) {
            throw std::invalid_argument("expected rotations of shape (M, 3, 3)");
        }
        const auto res = check_so3_batch(static_cast<const double*>(b.ptr), static_cast<size_t>(b.shape[0]), tol);
        py::dict d;
        d["ok"] = res.ok;
        d["max_ortho_err"] = res.max_ortho_err;
        d["min_det"] = res.min_det;
        d["max_det"] = res.max_det;
        return d;
    }, py::arg("rotations"), py::arg("tol") = 1e-4);

    // Trajectory retiming & validation
    m.def("retime_official", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> path_arr,
        double velocity_scale, double acceleration_scale, double dt,
        int hold_steps, int num_step_repeat, size_t max_frames) {
        auto pb = path_arr.request();
        if (pb.ndim != 2 || pb.shape[1] != 7) throw std::invalid_argument("expected path of shape (M, 7)");
        std::vector<float> vec;
        const double* ptr = static_cast<const double*>(pb.ptr);
        const size_t M = static_cast<size_t>(pb.shape[0]);
        {
            py::gil_scoped_release release;
            vec = retime_trajectory_official(ptr, M, velocity_scale, acceleration_scale, dt, hold_steps, num_step_repeat, max_frames);
        }
        const size_t T = vec.size() / 7;
        py::array_t<float> out({static_cast<py::ssize_t>(T), static_cast<py::ssize_t>(7)});
        std::memcpy(out.request().ptr, vec.data(), vec.size() * sizeof(float));
        return out;
    }, py::arg("path"), py::arg("velocity_scale") = 0.1, py::arg("acceleration_scale") = 0.1,
       py::arg("dt") = 0.01, py::arg("hold_steps") = 10, py::arg("num_step_repeat") = 2,
       py::arg("max_frames") = 20000);

    m.def("retime_cosine_legacy", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> path_arr,
        double max_step_rad, int num_step_repeat, size_t max_frames) {
        auto pb = path_arr.request();
        if (pb.ndim != 2 || pb.shape[1] != 7) throw std::invalid_argument("expected path of shape (M, 7)");
        std::vector<float> vec;
        const double* ptr = static_cast<const double*>(pb.ptr);
        const size_t M = static_cast<size_t>(pb.shape[0]);
        {
            py::gil_scoped_release release;
            vec = retime_trajectory_cosine_legacy(ptr, M, max_step_rad, num_step_repeat, max_frames);
        }
        const size_t T = vec.size() / 7;
        py::array_t<float> out({static_cast<py::ssize_t>(T), static_cast<py::ssize_t>(7)});
        std::memcpy(out.request().ptr, vec.data(), vec.size() * sizeof(float));
        return out;
    }, py::arg("path"), py::arg("max_step_rad") = 0.00262, py::arg("num_step_repeat") = 2,
       py::arg("max_frames") = 20000);

    m.def("validate_commands", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> cmd_arr,
        double max_step_rad, double limit_tol_rad, size_t max_frames) {
        auto b = cmd_arr.request();
        if (b.ndim != 2 || b.shape[1] != 7) throw std::invalid_argument("expected commands of shape (T, 7)");
        TrajectoryValidation res;
        {
            py::gil_scoped_release release;
            res = validate_commands_f32(static_cast<const float*>(b.ptr), static_cast<size_t>(b.shape[0]),
                                        max_step_rad, limit_tol_rad, max_frames);
        }
        py::dict d;
        d["ok"] = res.ok;
        d["error"] = res.error;
        d["num_frames"] = res.num_frames;
        d["max_step_rad"] = res.max_step_rad;
        d["max_limit_violation_rad"] = res.max_limit_violation_rad;
        d["command_sha256"] = res.command_sha256;
        return d;
    }, py::arg("commands"), py::arg("max_step_rad") = 0.02, py::arg("limit_tol_rad") = 1e-4,
       py::arg("max_frames") = 20000);

    m.def("command_sha256", [](py::array_t<float, py::array::c_style | py::array::forcecast> cmd_arr) {
        auto b = cmd_arr.request();
        if (b.ndim != 2 || b.shape[1] != 7) throw std::invalid_argument("expected commands of shape (T, 7)");
        return command_sha256_f32(static_cast<const float*>(b.ptr), static_cast<size_t>(b.shape[0]));
    }, py::arg("commands"));

    m.def("sha256_file", &sha256_file, py::arg("path"));
    m.def("sha256_bytes", [](py::bytes data) {
        std::string_view sv = data;
        return sha256_bytes(sv.data(), sv.size());
    }, py::arg("data"));

    // Mesh loader + geometry sampling
    m.def("load_mesh", [](const std::string& path) {
        TriMeshData mesh = load_triangle_mesh(path);
        const size_t nv = mesh.vertices.size();
        const size_t nf = mesh.triangles.size();
        py::array_t<double> v_out({static_cast<py::ssize_t>(nv), static_cast<py::ssize_t>(3)});
        py::array_t<int32_t> f_out({static_cast<py::ssize_t>(nf), static_cast<py::ssize_t>(3)});
        double* vp = static_cast<double*>(v_out.request().ptr);
        int32_t* fp = static_cast<int32_t*>(f_out.request().ptr);
        for (size_t i = 0; i < nv; ++i) {
            vp[i * 3 + 0] = mesh.vertices[i].x();
            vp[i * 3 + 1] = mesh.vertices[i].y();
            vp[i * 3 + 2] = mesh.vertices[i].z();
        }
        for (size_t i = 0; i < nf; ++i) {
            fp[i * 3 + 0] = mesh.triangles[i][0];
            fp[i * 3 + 1] = mesh.triangles[i][1];
            fp[i * 3 + 2] = mesh.triangles[i][2];
        }
        return py::make_tuple(v_out, f_out);
    }, py::arg("path"));

    m.def("sample_surface_points", [](
        const std::string& mesh_path,
        py::array_t<double, py::array::c_style | py::array::forcecast> world_from_mesh,
        size_t num_points, uint64_t seed) {
        const Eigen::Isometry3d tf = array_to_isometry(world_from_mesh);
        std::vector<float> pts;
        {
            py::gil_scoped_release release;
            TriMeshData mesh = load_triangle_mesh(mesh_path);
            pts = sample_surface_points(mesh, tf, num_points, seed);
        }
        const size_t N = pts.size() / 3;
        py::array_t<float> out({static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(3)});
        if (N > 0) std::memcpy(out.request().ptr, pts.data(), pts.size() * sizeof(float));
        return out;
    }, py::arg("mesh_path"), py::arg("world_from_mesh"), py::arg("num_points"), py::arg("seed") = 42);

    m.def("sample_mesh_edge_points", [](
        const std::string& mesh_path,
        py::array_t<double, py::array::c_style | py::array::forcecast> world_from_mesh,
        double step_m, double voxel_dedup_m) {
        const Eigen::Isometry3d tf = array_to_isometry(world_from_mesh);
        std::vector<float> pts;
        {
            py::gil_scoped_release release;
            TriMeshData mesh = load_triangle_mesh(mesh_path);
            pts = sample_mesh_edge_points(mesh, tf, step_m, voxel_dedup_m);
        }
        const size_t N = pts.size() / 3;
        py::array_t<float> out({static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(3)});
        if (N > 0) std::memcpy(out.request().ptr, pts.data(), pts.size() * sizeof(float));
        return out;
    }, py::arg("mesh_path"), py::arg("world_from_mesh"),
       py::arg("step_m") = 0.005, py::arg("voxel_dedup_m") = 0.003);

    m.def("fit_spheres_from_cloud", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> pts_arr,
        size_t max_spheres, double voxel_m) {
        auto b = pts_arr.request();
        if (b.size == 0) return py::array_t<double>(py::array::ShapeContainer{0, 4});
        if (b.ndim != 2 || b.shape[1] != 3) throw std::invalid_argument("expected pts of shape (N, 3)");
        std::vector<double> vec;
        {
            py::gil_scoped_release release;
            vec = fit_spheres_from_cloud(static_cast<const double*>(b.ptr), static_cast<size_t>(b.shape[0]),
                                         max_spheres, voxel_m);
        }
        const size_t K = vec.size() / 4;
        py::array_t<double> out({static_cast<py::ssize_t>(K), static_cast<py::ssize_t>(4)});
        if (K > 0) std::memcpy(out.request().ptr, vec.data(), vec.size() * sizeof(double));
        return out;
    }, py::arg("pts"), py::arg("max_spheres") = 200, py::arg("voxel_m") = 0.005);

    // C++ FCL ExactMeshAuditor class
    py::class_<ExactMeshAuditor>(m, "ExactMeshAuditor")
        .def(py::init<
                 const std::unordered_map<std::string, std::string>&,
                 const std::unordered_map<std::string, std::string>&,
                 bool>(),
             py::arg("robot_link_meshes"),
             py::arg("expected_sha256") = std::unordered_map<std::string, std::string>{},
             py::arg("verify_hashes") = true)
        .def("audit_trajectory", [](
            ExactMeshAuditor& self,
            py::array_t<double, py::array::c_style | py::array::forcecast> q_arr,
            py::list static_scene_list,
            py::dict contact_policy_dict,
            py::object fingers_obj,
            bool is_retrieval,
            bool skip_first_frame,
            double carried_z_lift_m,
            bool check_self_collision,
            bool check_link0,
            double densify_step_rad,
            double joint_limit_tol_rad,
            int num_threads,
            const std::string& carried_mesh_path,
            py::object carried_box_extents,
            py::object hand_from_object_obj) {
            auto qb = q_arr.request();
            if (qb.ndim != 2 || qb.shape[1] != kNumArmJoints) {
                throw std::invalid_argument("expected q of shape (T, 7)");
            }
            const size_t T = static_cast<size_t>(qb.shape[0]);

            py::array_t<double, py::array::c_style | py::array::forcecast> f_arr;
            const double* f_ptr = nullptr;
            if (!fingers_obj.is_none()) {
                f_arr = fingers_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                auto fb = f_arr.request();
                if (fb.ndim != 2 || fb.shape[0] != static_cast<py::ssize_t>(T) || fb.shape[1] != 2) {
                    throw std::invalid_argument("expected fingers of shape (T, 2)");
                }
                f_ptr = static_cast<const double*>(fb.ptr);
            }

            std::vector<StaticMeshInstance> scene;
            scene.reserve(static_scene_list.size());
            for (auto item : static_scene_list) {
                py::dict sd = item.cast<py::dict>();
                StaticMeshInstance inst;
                inst.name = sd["name"].cast<std::string>();
                inst.world_from_mesh = array_to_isometry(
                    sd["world_from_mesh"].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
                if (sd.contains("mesh_path") && !sd["mesh_path"].is_none()) {
                    inst.mesh_path = sd["mesh_path"].cast<std::string>();
                } else if (sd.contains("box_extents") && !sd["box_extents"].is_none()) {
                    auto ext = sd["box_extents"].cast<std::array<double, 3>>();
                    inst.inline_mesh = make_box_mesh(ext[0], ext[1], ext[2]);
                } else if (sd.contains("vertices") && sd.contains("faces")) {
                    inst.inline_mesh = arrays_to_trimesh(
                        sd["vertices"].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(),
                        sd["faces"].cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>());
                } else {
                    throw std::invalid_argument("static object must supply mesh_path, box_extents, or (vertices, faces)");
                }
                scene.push_back(std::move(inst));
            }

            ContactPolicy policy = parse_contact_policy(contact_policy_dict);

            AuditOptions opts;
            opts.is_retrieval = is_retrieval;
            opts.skip_first_frame = skip_first_frame;
            opts.carried_z_lift_m = carried_z_lift_m;
            opts.check_self_collision = check_self_collision;
            opts.check_link0 = check_link0;
            opts.densify_step_rad = densify_step_rad;
            opts.joint_limit_tol_rad = joint_limit_tol_rad;
            opts.num_threads = num_threads;

            TriMeshData carried_inline;
            const TriMeshData* carried_inline_ptr = nullptr;
            if (!carried_box_extents.is_none()) {
                auto ext = carried_box_extents.cast<std::array<double, 3>>();
                carried_inline = make_box_mesh(ext[0], ext[1], ext[2]);
                carried_inline_ptr = &carried_inline;
            }

            Eigen::Isometry3d hfo;
            const Eigen::Isometry3d* hfo_ptr = nullptr;
            if (!hand_from_object_obj.is_none()) {
                hfo = array_to_isometry(
                    hand_from_object_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
                hfo_ptr = &hfo;
            }

            AuditReport rep;
            const double* q_ptr = static_cast<const double*>(qb.ptr);
            {
                py::gil_scoped_release release;
                rep = self.audit_trajectory(
                    q_ptr, T, f_ptr, scene, policy, opts,
                    carried_mesh_path, carried_inline_ptr, hfo_ptr);
            }

            py::dict out;
            out["audited_pts"] = rep.audited_pts;
            out["col_steps"] = rep.col_steps;
            out["col_step"] = rep.col_step;
            out["col_body"] = rep.col_body;
            out["col_partner"] = rep.col_partner;
            out["max_pen_mm"] = rep.max_pen_mm;
            out["self_col_steps"] = rep.self_col_steps;
            out["scene_col_steps"] = rep.scene_col_steps;
            out["carried_col_steps"] = rep.carried_col_steps;
            out["limit_violated"] = rep.limit_violated;
            out["max_step_rad"] = rep.max_step_rad;
            out["dedup_frames_skipped"] = rep.dedup_frames_skipped;
            return out;
        },
        py::arg("q"),
        py::arg("static_scene"),
        py::arg("contact_policy"),
        py::arg("fingers") = py::none(),
        py::arg("is_retrieval") = false,
        py::arg("skip_first_frame") = false,
        py::arg("carried_z_lift_m") = 0.0,
        py::arg("check_self_collision") = true,
        py::arg("check_link0") = true,
        py::arg("densify_step_rad") = 0.0,
        py::arg("joint_limit_tol_rad") = 1e-4,
        py::arg("num_threads") = 0,
        py::arg("carried_mesh_path") = std::string(),
        py::arg("carried_box_extents") = py::none(),
        py::arg("hand_from_object") = py::none());
}
