// C interface of the mesher (tangle, MIT licence, see tangle/LICENSE) for TorqueForge's own field solver.
#include "tangle/tangle_mesh.h"
#include <cstring>
#define API extern "C" __declspec(dllexport)

API void* tf_mesh(const char* fem_utf8, int* status) {
    Mesh* m = new Mesh();
    try { *status = tangle_mesh_fem(fem_utf8, *m); } catch (...) { *status = 99; }
    if (*status) { delete m; return nullptr; }
    return m;
}
API void tf_mesh_free(void* h) { delete (Mesh*)h; }
// n: nodes, triangles, periodic node pairs, air-gap elements, nodes on their rings (inner + outer)
API void tf_mesh_size(void* h, int* n) {
    Mesh& m = *(Mesh*)h;
    n[0] = (int)m.vertices.size(); n[1] = (int)m.triangles.size(); n[2] = (int)m.pbc_pairs.size();
    n[3] = (int)m.age_defs.size(); n[4] = 0; n[5] = (int)m.segments.size();
    for (auto& a : m.age_defs) n[4] += (int)(a.innerNodes.size() + a.outerNodes.size());
}
API void tf_mesh_get(void* h, double* xy, int* node_marker, int* tri, double* attrib, int* pbc, int* seg) {
    Mesh& m = *(Mesh*)h;
    for (size_t i = 0; i < m.vertices.size(); i++) {
        xy[2*i] = m.vertices[i].x; xy[2*i+1] = m.vertices[i].y; node_marker[i] = m.vertices[i].marker;
    }
    for (size_t i = 0; i < m.triangles.size(); i++) {
        for (int k = 0; k < 3; k++) tri[3*i+k] = m.triangles[i].v[k];
        attrib[i] = m.triangles[i].region_attrib;
    }
    for (size_t i = 0; i < m.pbc_pairs.size(); i++) {
        pbc[3*i] = m.pbc_pairs[i].node_a; pbc[3*i+1] = m.pbc_pairs[i].node_b; pbc[3*i+2] = m.pbc_pairs[i].type;
    }
    for (size_t i = 0; i < m.segments.size(); i++) {
        seg[3*i] = m.segments[i].v0; seg[3*i+1] = m.segments[i].v1; seg[3*i+2] = m.segments[i].marker;
    }
}
// per air-gap element: name (64 bytes), par = format, inner angle, outer angle, ri, ro, arc length, cx, cy, n;
// cnt = number of inner, outer nodes; ring: all of them one after the other
API void tf_mesh_ages(void* h, char* names, double* par, int* cnt, int* ring) {
    Mesh& m = *(Mesh*)h; int p = 0, i = 0;
    for (auto& a : m.age_defs) {
        std::strncpy(names + 64*i, a.name.c_str(), 63); names[64*i+63] = 0;
        double v[9] = {(double)a.format, a.innerAngle, a.outerAngle, a.ri, a.ro, a.totalArcLength, a.cx, a.cy, (double)a.n};
        std::memcpy(par + 9*i, v, sizeof v);
        cnt[2*i] = (int)a.innerNodes.size(); cnt[2*i+1] = (int)a.outerNodes.size();
        for (int k : a.innerNodes) ring[p++] = k;
        for (int k : a.outerNodes) ring[p++] = k;
        i++;
    }
}
