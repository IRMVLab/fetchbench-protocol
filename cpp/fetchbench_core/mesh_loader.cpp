#include "fetchbench_core/mesh_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <openssl/evp.h>

namespace fetchbench {
namespace {

std::string to_lower_ext(const std::string& path) {
    const auto dot = path.find_last_of('.');
    if (dot == std::string::npos) return "";
    std::string ext = path.substr(dot);
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

int parse_obj_vertex_index(const char* tok, int n_verts) {
    // Handles "v", "v/vt", "v//vn", "v/vt/vn" and negative OBJ indices.
    char* endptr = nullptr;
    long idx = std::strtol(tok, &endptr, 10);
    if (endptr == tok || idx == 0) {
        throw std::runtime_error("invalid OBJ face vertex index");
    }
    int zero_based = (idx > 0) ? static_cast<int>(idx - 1) : (n_verts + static_cast<int>(idx));
    if (zero_based < 0 || zero_based >= n_verts) {
        throw std::runtime_error("OBJ face vertex index out of range");
    }
    return zero_based;
}

TriMeshData load_obj(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("failed to open OBJ file: " + path);
    }
    TriMeshData out;
    std::string line;
    std::vector<int> face_verts;
    face_verts.reserve(8);

    while (std::getline(ifs, line)) {
        const char* p = line.c_str();
        while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
        if (*p == '\0' || *p == '#') continue;

        if (p[0] == 'v' && (p[1] == ' ' || p[1] == '\t')) {
            char* e1 = nullptr;
            char* e2 = nullptr;
            char* e3 = nullptr;
            const double x = std::strtod(p + 2, &e1);
            const double y = std::strtod(e1, &e2);
            const double z = std::strtod(e2, &e3);
            if (e3 == e2 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                throw std::runtime_error("invalid non-finite vertex in OBJ: " + path);
            }
            out.vertices.emplace_back(x, y, z);
        } else if (p[0] == 'f' && (p[1] == ' ' || p[1] == '\t')) {
            face_verts.clear();
            const int n_verts = static_cast<int>(out.vertices.size());
            const char* q = p + 2;
            while (*q) {
                while (*q == ' ' || *q == '\t' || *q == '\r') ++q;
                if (*q == '\0' || *q == '#') break;
                const char* start = q;
                while (*q && *q != ' ' && *q != '\t' && *q != '\r' && *q != '#') ++q;
                face_verts.push_back(parse_obj_vertex_index(start, n_verts));
            }
            if (face_verts.size() < 3) continue;
            // Fan triangulation for quads/n-gons matching trimesh/OBJ convention.
            for (size_t k = 1; k + 1 < face_verts.size(); ++k) {
                out.triangles.emplace_back(face_verts[0], face_verts[k], face_verts[k + 1]);
            }
        }
    }

    if (out.vertices.empty() || out.triangles.empty()) {
        throw std::runtime_error("empty OBJ mesh: " + path);
    }
    return out;
}

TriMeshData load_stl(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("failed to open STL file: " + path);
    }
    const std::streamsize file_size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (file_size < 15) {
        throw std::runtime_error("truncated STL file: " + path);
    }

    // Check binary STL exact length invariant: 80-byte header + 4-byte count + 50 * count.
    bool is_binary = false;
    uint32_t tri_count = 0;
    if (file_size >= 84) {
        char header[80];
        ifs.read(header, 80);
        ifs.read(reinterpret_cast<char*>(&tri_count), 4);
        const std::streamsize expected_bin = 84 + static_cast<std::streamsize>(tri_count) * 50;
        if (expected_bin == file_size && tri_count > 0) {
            is_binary = true;
        }
    }

    TriMeshData out;
    if (is_binary) {
        out.vertices.reserve(static_cast<size_t>(tri_count) * 3);
        out.triangles.reserve(static_cast<size_t>(tri_count));
        std::vector<uint8_t> buf(static_cast<size_t>(tri_count) * 50);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!ifs) {
            throw std::runtime_error("failed reading binary STL body: " + path);
        }
        for (uint32_t i = 0; i < tri_count; ++i) {
            const uint8_t* rec = buf.data() + static_cast<size_t>(i) * 50;
            const int base = static_cast<int>(out.vertices.size());
            for (int k = 0; k < 3; ++k) {
                float v[3];
                std::memcpy(v, rec + 12 + k * 12, 12);
                if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
                    throw std::runtime_error("non-finite vertex in binary STL: " + path);
                }
                out.vertices.emplace_back(static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2]));
            }
            out.triangles.emplace_back(base, base + 1, base + 2);
        }
    } else {
        ifs.clear();
        ifs.seekg(0, std::ios::beg);
        std::string line;
        std::array<Eigen::Vector3d, 3> tri;
        int v_in_facet = 0;
        while (std::getline(ifs, line)) {
            const char* p = line.c_str();
            while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
            if (std::strncmp(p, "vertex", 6) == 0 && (p[6] == ' ' || p[6] == '\t')) {
                char* e1 = nullptr;
                char* e2 = nullptr;
                char* e3 = nullptr;
                const double x = std::strtod(p + 7, &e1);
                const double y = std::strtod(e1, &e2);
                const double z = std::strtod(e2, &e3);
                if (e3 == e2 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    throw std::runtime_error("non-finite vertex in ASCII STL: " + path);
                }
                tri[v_in_facet++] = Eigen::Vector3d(x, y, z);
                if (v_in_facet == 3) {
                    const int base = static_cast<int>(out.vertices.size());
                    out.vertices.push_back(tri[0]);
                    out.vertices.push_back(tri[1]);
                    out.vertices.push_back(tri[2]);
                    out.triangles.emplace_back(base, base + 1, base + 2);
                    v_in_facet = 0;
                }
            }
        }
    }

    if (out.vertices.empty() || out.triangles.empty()) {
        throw std::runtime_error("empty STL mesh: " + path);
    }
    return out;
}

}  // namespace

TriMeshData load_triangle_mesh(const std::string& path) {
    const std::string ext = to_lower_ext(path);
    if (ext == ".obj") {
        return load_obj(path);
    }
    if (ext == ".stl") {
        return load_stl(path);
    }
    throw std::runtime_error("unsupported mesh extension (expected .obj or .stl): " + path);
}

TriMeshData make_box_mesh(double dx, double dy, double dz) {
    if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) || dx <= 0 || dy <= 0 || dz <= 0) {
        throw std::invalid_argument("box extents must be positive finite numbers");
    }
    const double hx = 0.5 * dx;
    const double hy = 0.5 * dy;
    const double hz = 0.5 * dz;
    TriMeshData out;
    out.vertices = {
        {-hx, -hy, -hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, {-hx,  hy, -hz},
        {-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz},
    };
    out.triangles = {
        {0, 2, 1}, {0, 3, 2},  // -Z
        {4, 5, 6}, {4, 6, 7},  // +Z
        {0, 1, 5}, {0, 5, 4},  // -Y
        {2, 3, 7}, {2, 7, 6},  // +Y
        {0, 4, 7}, {0, 7, 3},  // -X
        {1, 2, 6}, {1, 6, 5},  // +X
    };
    return out;
}

std::string sha256_bytes(const void* data, size_t size) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hash_len = 0;
    const bool ok =
        EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
        EVP_DigestUpdate(ctx, data, size) == 1 &&
        EVP_DigestFinal_ex(ctx, hash, &hash_len) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok || hash_len != 32) {
        throw std::runtime_error("SHA-256 computation failed");
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(64, '0');
    for (int i = 0; i < 32; ++i) {
        hex[i * 2 + 0] = kHex[(hash[i] >> 4) & 0x0F];
        hex[i * 2 + 1] = kHex[hash[i] & 0x0F];
    }
    return hex;
}

std::string sha256_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("failed to open file for SHA-256: " + path);
    }
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("EVP_DigestInit_ex failed");
    }
    std::array<char, 65536> buf;
    while (ifs) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = ifs.gcount();
        if (n > 0 && EVP_DigestUpdate(ctx, buf.data(), static_cast<size_t>(n)) != 1) {
            EVP_MD_CTX_free(ctx);
            throw std::runtime_error("EVP_DigestUpdate failed");
        }
    }
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hash_len = 0;
    const bool ok = EVP_DigestFinal_ex(ctx, hash, &hash_len) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok || hash_len != 32) {
        throw std::runtime_error("SHA-256 finalization failed");
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(64, '0');
    for (int i = 0; i < 32; ++i) {
        hex[i * 2 + 0] = kHex[(hash[i] >> 4) & 0x0F];
        hex[i * 2 + 1] = kHex[hash[i] & 0x0F];
    }
    return hex;
}

}  // namespace fetchbench
