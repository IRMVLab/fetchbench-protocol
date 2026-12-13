#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace fetchbench {

struct TriMeshData {
    std::vector<Eigen::Vector3d> vertices;
    std::vector<Eigen::Vector3i> triangles;
};

// Loads an OBJ or STL (binary or ASCII) triangle mesh with zero material/texture dependencies.
// Validates finite vertices and non-empty triangles. Throws std::runtime_error on failure.
TriMeshData load_triangle_mesh(const std::string& path);

// Creates a centered axis-aligned box mesh with extents (dx, dy, dz).
TriMeshData make_box_mesh(double dx, double dy, double dz);

// Cryptographic SHA-256 (lowercase 64-char hex) via OpenSSL EVP.
std::string sha256_bytes(const void* data, size_t size);
std::string sha256_file(const std::string& path);

}  // namespace fetchbench
