// TorqueForge's own 2D field solver: linear triangles, nonlinear isotropic materials, sliding-band air-gap elements.
//
//   curl(nu(|B|) curl A) = J + curl H_c      (magnetostatics, A in Wb/m, lengths in mm)
//
// Newton's method with a line search; every linear system is solved directly by a multifrontal Cholesky factorisation
// on a nested-dissection order. The nodes on the air-gap rings are eliminated last: turning the rotor changes only their
// (dense) part of the matrix, so the order and the symbolic factorisation are made once per mesh.
//
// Written from the published theory (finite elements, multifrontal method, Meeker's sliding-band model); no code of
// FEMM's (GPL) solvers was used. All data of a System is constant after tf_create, every tf_solve has its own workspace:
// several threads may solve on one System at the same time.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#define API extern "C" __declspec(dllexport)
typedef std::vector<int> VI;
#ifdef __wasm_simd128__
static const int VB = 16;  // bytes of a register (browser version)
#else
static const int VB = 32;  // AVX
#endif
template <class R> struct Vec;  // one register: aligned, unaligned
template <> struct Vec<double> {
    typedef double a __attribute__((vector_size(VB), aligned(VB))); typedef double u __attribute__((vector_size(VB), aligned(8)));
};
template <> struct Vec<float> {
    typedef float a __attribute__((vector_size(VB), aligned(VB))); typedef float u __attribute__((vector_size(VB), aligned(4)));
};

static const double PI = 3.14159265358979323846, MU0 = 4e-7 * PI;

// ------------------------------------------------------------------------------------------------ dense kernels
// (column-major, lower triangle; the strictly upper part is scratch)
static const int NB = 48;  // block width

struct Buf {  // 64-byte aligned scratch memory
    char* p = nullptr; size_t n = 0;
    ~Buf() { release(); }
    void release() { if (p) ::operator delete[](p, std::align_val_t(64)); p = nullptr; n = 0; }
    void* get(size_t bytes) {
        if (bytes > n) { release(); p = (char*)::operator new[](bytes, std::align_val_t(64)); n = bytes; }
        return p;
    }
};

// C(MR x 4) -= sum_p a[p](MR) * b[p](4), MR: two registers
template <class R> static inline void kernel(int nb, const R* a, const R* b, R* c, int ldc) {
    typedef typename Vec<R>::a V; typedef typename Vec<R>::u U;
    const int W = VB / sizeof(R);
    V c00{}, c01{}, c10{}, c11{}, c20{}, c21{}, c30{}, c31{};
    for (int p = 0; p < nb; p++, a += 2 * W, b += 4) {
        V x = *(const V*)a, y = *(const V*)(a + W);
        V b0 = b[0] - V{}, b1 = b[1] - V{};
        c00 += x * b0; c01 += y * b0; c10 += x * b1; c11 += y * b1;
        V b2 = b[2] - V{}, b3 = b[3] - V{};
        c20 += x * b2; c21 += y * b2; c30 += x * b3; c31 += y * b3;
    }
    *(U*)c -= c00; *(U*)(c + W) -= c01; c += ldc;
    *(U*)c -= c10; *(U*)(c + W) -= c11; c += ldc;
    *(U*)c -= c20; *(U*)(c + W) -= c21; c += ldc;
    *(U*)c -= c30; *(U*)(c + W) -= c31;
}

// C(m x nc, rows >= columns) -= L * L(0:nc)^T  with L (m x nb)
template <class R> static void trapezoid_update(int m, int nc, int nb, const R* L, int ldl, R* C, int ldc, Buf& buf) {
    if (m <= 0 || nc <= 0 || nb <= 0) return;
    const int MR = 2 * VB / sizeof(R);
    int sm = (m + MR - 1) / MR, s4 = (nc + 3) / 4;
    R* P = (R*)buf.get(sizeof(R) * (size_t)nb * (MR * sm + 4 * s4) + 64);
    R* Q = P + (size_t)nb * MR * sm;
    for (int s = 0; s < sm; s++) {
        R* q = P + (size_t)s * MR * nb; int r = std::min(MR, m - MR * s);
        for (int p = 0; p < nb; p++, q += MR) {
            const R* l = L + MR * s + (size_t)p * ldl;
            if (r == MR) std::memcpy(q, l, 2 * VB);
            else { for (int i = 0; i < r; i++) q[i] = l[i]; for (int i = r; i < MR; i++) q[i] = 0; }
        }
    }
    for (int t = 0; t < s4; t++) {
        R* q = Q + (size_t)t * 4 * nb; int r = std::min(4, nc - 4 * t);
        for (int p = 0; p < nb; p++, q += 4) {
            const R* l = L + 4 * t + (size_t)p * ldl;
            for (int i = 0; i < r; i++) q[i] = l[i];
            for (int i = r; i < 4; i++) q[i] = 0;
        }
    }
    alignas(32) R tmp[4 * 16];
    for (int t = 0; t < s4; t++) {
        int cols = std::min(4, nc - 4 * t);
        const R* b = Q + (size_t)t * 4 * nb;
        R* Cj = C + (size_t)4 * t * ldc;
        for (int s = (4 * t) / MR; s < sm; s++) {
            const R* a = P + (size_t)s * MR * nb;
            int rows = std::min(MR, m - MR * s);
            if (rows == MR && cols == 4) kernel<R>(nb, a, b, Cj + MR * s, ldc);
            else {
                std::memset(tmp, 0, sizeof tmp);
                kernel<R>(nb, a, b, tmp, MR);
                for (int j = 0; j < cols; j++)
                    for (int i = 0; i < rows; i++) Cj[MR * s + i + (size_t)j * ldc] += tmp[i + MR * j];
            }
        }
    }
}

// Cholesky of the first k columns of the panel P (m x k); false if not positive definite
template <class R> static bool panel_factor(int m, int k, R* P, int ld, Buf& buf) {
    for (int j0 = 0; j0 < k; j0 += NB) {
        int nb = std::min(NB, k - j0);
        R* D = P + j0 + (size_t)j0 * ld;
        int rows = m - j0;
        for (int j = 0; j < nb; j++) {
            R* cj = D + (size_t)j * ld;
            int p = 0;
            for (; p + 4 <= j; p += 4) {
                const R *a = D + (size_t)p * ld, *b = a + ld, *c = b + ld, *d = c + ld;
                R w0 = a[j], w1 = b[j], w2 = c[j], w3 = d[j];
                for (int i = j; i < rows; i++) cj[i] -= a[i] * w0 + b[i] * w1 + c[i] * w2 + d[i] * w3;
            }
            for (; p < j; p++) {
                const R* a = D + (size_t)p * ld; R w = a[j];
                for (int i = j; i < rows; i++) cj[i] -= a[i] * w;
            }
            R piv = cj[j];
            if (!(piv > 0)) return false;
            piv = std::sqrt(piv); R inv = 1 / piv;
            cj[j] = piv;
            for (int i = j + 1; i < rows; i++) cj[i] *= inv;
        }
        int next = j0 + nb;
        if (next < k)
            trapezoid_update<R>(m - next, k - next, nb, P + next + (size_t)j0 * ld, ld, P + next + (size_t)next * ld, ld, buf);
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ data
struct Node {  // supernode (front) of the elimination tree
    int first = 0, k = 0, u = 0, parent = -1;
    size_t panel = 0;  // offset of its (k+u) x k panel
    VI rows;           // global numbers of the u rows below the diagonal block
    VI to_parent;      // positions of these rows in the parent's front
};
struct Material { double nu; int start, n; };  // linear: nu; nonlinear: points start .. start+n of the curve tables
struct Age { int n, anti; double k; VI inner, outer; double p_in, p_out; };

struct Element {  // what every evaluation reads, sorted by the elimination order (56 bytes)
    int u[3];            // unknown * 2 + 1 if its sign is negative; -1: fixed node
    int mat;
    double b0, b1, c0, c1;  // gradient coefficients (the third: minus the sum of the others)
    double da;           // twice the area
};
struct Work;
struct System {
    ~System();
    int nn, ne, nd, nl;
    VI tri, mat, lab, dof, perm;  // dof -> elimination number: perm
    std::vector<double> sgn, b, c, da, hcx, hcy;
    std::vector<Material> mats;
    std::vector<double> cb, ch, cs;
    std::vector<Age> ages;
    std::vector<Node> tree;
    std::vector<VI> kids;       // children of every supernode
    VI sn_of;                   // elimination number -> supernode
    std::vector<Element> el;
    std::vector<uint32_t> slot;  // 6 per element of el: position in the panel storage (NONE: fixed node)
    std::vector<uint8_t> table;  // per material TAB entries: curve segment at the start of an interval of B
    std::vector<double> scale;   // per material: intervals per tesla
    size_t panel_size = 0;
    double flops = 0;
    mutable std::mutex lock;     // of the idle workspaces
    mutable std::vector<Work*> works;
};

// ------------------------------------------------------------------------------------------------ ordering
struct Order {
    const std::vector<VI>& adj;
    const std::vector<double>& xy;
    std::vector<VI> groups;  // supernodes in elimination order
    VI where; std::vector<double> key;
    static const int LEAF = 24;

    void cut(VI v) {
        if ((int)v.size() <= LEAF) { if (!v.empty()) groups.push_back(v); return; }
        VI bestL, bestR, bestS; double best = 1e300;
        VI w = v; size_t h = v.size() / 2;
        for (int mode = 0; mode < 4; mode++) {
            for (int i : v) {
                double x = xy[2 * i], y = xy[2 * i + 1];
                key[i] = mode == 0 ? x : mode == 1 ? y : mode == 2 ? x * x + y * y : std::atan2(y, x);
            }
            std::nth_element(w.begin(), w.begin() + h, w.end(), [&](int a, int b) { return key[a] < key[b] || (key[a] == key[b] && a < b); });
            for (size_t i = 0; i < w.size(); i++) where[w[i]] = i < h ? 1 : 2;
            for (int side = 1; side <= 2; side++) {
                size_t lo = side == 1 ? 0 : h, hi = side == 1 ? h : w.size();
                int cnt = 0;
                for (size_t i = lo; i < hi; i++)
                    for (int q : adj[w[i]]) if (where[q] == 3 - side) { cnt++; break; }
                if (cnt < best) {
                    best = cnt; bestL.clear(); bestR.clear(); bestS.clear();
                    for (size_t i = 0; i < w.size(); i++) {
                        bool own = i >= lo && i < hi, s = false;
                        if (own) for (int q : adj[w[i]]) if (where[q] == 3 - side) { s = true; break; }
                        (s ? bestS : i < h ? bestL : bestR).push_back(w[i]);
                    }
                }
            }
            for (int i : v) where[i] = 0;
        }
        cut(bestL); cut(bestR);
        if (!bestS.empty()) groups.push_back(bestS);
    }
};

static void symbolic(System& S, const std::vector<double>& dxy) {
    int nd = S.nd;
    std::vector<VI> adj(nd);
    for (int e = 0; e < S.ne; e++)
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
            int a = S.dof[S.tri[3 * e + i]], b = S.dof[S.tri[3 * e + j]];
            if (a >= 0 && b >= 0 && a != b) adj[a].push_back(b);
        }
    for (auto& v : adj) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
    std::vector<char> ring(nd, 0);
    std::vector<VI> rings;  // in elimination order: the rings of one gap follow each other
    for (size_t g = S.ages.size(); g-- > 0;)
        for (const VI* r : {&S.ages[g].outer, &S.ages[g].inner}) {
            VI q;
            for (int n : *r) { int d = S.dof[n]; if (d >= 0 && !ring[d]) { ring[d] = 1; q.push_back(d); } }
            rings.push_back(q);
        }
    Order o{adj, dxy, {}, VI(nd, 0), std::vector<double>(nd, 0.0)};
    VI in;
    for (int d = 0; d < nd; d++) if (!ring[d]) in.push_back(d);
    o.cut(in);
    for (auto& r : rings) if (!r.empty()) o.groups.push_back(r);

    S.perm.assign(nd, -1); S.sn_of.assign(nd, -1); S.tree.assign(o.groups.size(), Node());
    int p = 0;
    for (size_t s = 0; s < o.groups.size(); s++) {
        S.tree[s].first = p; S.tree[s].k = (int)o.groups[s].size();
        for (int d : o.groups[s]) { S.sn_of[p] = (int)s; S.perm[d] = p++; }
    }
    std::vector<VI> extra(S.tree.size());  // the two rings of a gap are fully coupled (any rotor position)
    for (auto& a : S.ages) {
        VI all;
        for (const VI* r : {&a.outer, &a.inner}) for (int n : *r) if (S.dof[n] >= 0) all.push_back(S.perm[S.dof[n]]);
        std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
        for (size_t i = 0; i < all.size();) {
            int s = S.sn_of[all[i]], end = S.tree[s].first + S.tree[s].k;
            while (i < all.size() && all[i] < end) i++;
            extra[s].insert(extra[s].end(), all.begin() + i, all.end());
        }
    }
    S.kids.assign(S.tree.size(), VI());
    size_t panel = 0;
    for (size_t s = 0; s < S.tree.size(); s++) {
        Node& t = S.tree[s]; int end = t.first + t.k; VI r = extra[s];
        for (int d : o.groups[s]) for (int q : adj[d]) if (S.perm[q] >= end) r.push_back(S.perm[q]);
        for (int c : S.kids[s]) for (int q : S.tree[c].rows) if (q >= end) r.push_back(q);
        std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end());
        t.rows = r; t.u = (int)r.size(); t.panel = panel; panel += (size_t)(t.k + t.u + 15) / 16 * 16 * t.k;
        if (t.u) { t.parent = S.sn_of[r[0]]; S.kids[t.parent].push_back((int)s); }
        double k = t.k, u = t.u; S.flops += k * k * k / 3 + k * k * u + k * u * u;
    }
    S.panel_size = panel;
    for (auto& t : S.tree) if (t.parent >= 0) {
        const Node& q = S.tree[t.parent]; t.to_parent.resize(t.u);
        for (int i = 0; i < t.u; i++)
            t.to_parent[i] = t.rows[i] < q.first + q.k ? t.rows[i] - q.first
                : q.k + int(std::lower_bound(q.rows.begin(), q.rows.end(), t.rows[i]) - q.rows.begin());
    }
}

static const uint32_t NONE = 0xffffffffu;
static const int TAB = 1024;

static int64_t locate(const System& S, int p, int q) {  // storage of the entry (p, q), elimination numbers
    if (p < q) std::swap(p, q);  // row p >= column q
    const Node& t = S.tree[S.sn_of[q]]; int ld = (t.k + t.u + 15) / 16 * 16;
    int r = p < t.first + t.k ? p - t.first : t.k + int(std::lower_bound(t.rows.begin(), t.rows.end(), p) - t.rows.begin());
    return (int64_t)t.panel + r + (int64_t)(q - t.first) * ld;
}

// ------------------------------------------------------------------------------------------------ factorisation
struct Work {  // memory of one solution: kept by the System for the next one
    Buf L, pack;
    std::vector<double> x, r, d, y, r2, f, tmp;
    std::vector<std::unique_ptr<Buf>> pool;  // memory of the update matrices, used again and again
    std::vector<int> up;                     // supernode -> its buffer
    std::vector<int> idle;
    int take(size_t n) {  // n bytes: the buffer released last that is large enough (its memory is still in the cache)
        for (size_t i = idle.size(); i-- > 0;)
            if (pool[idle[i]]->n >= n) { int b = idle[i]; idle.erase(idle.begin() + i); return b; }
        int b;
        if (idle.empty()) { b = (int)pool.size(); pool.emplace_back(new Buf()); }
        else { b = idle.back(); idle.pop_back(); }
        pool[b]->get(std::max(n + n / 4, (size_t)32768));
        return b;
    }
};

template <class R> static bool factorise(const System& S, Work& w) {
    w.up.assign(S.tree.size(), -1);
    w.idle.resize(w.pool.size());
    for (size_t i = 0; i < w.pool.size(); i++) w.idle[i] = (int)i;
    for (size_t s = 0; s < S.tree.size(); s++) {
        const Node& t = S.tree[s]; int m = t.k + t.u, ld = (m + 15) / 16 * 16, lu = (t.u + 15) / 16 * 16;
        R* P = (R*)w.L.p + t.panel;
        R* F = nullptr;
        if (t.u) {
            w.up[s] = w.take(sizeof(R) * (size_t)lu * t.u); F = (R*)w.pool[w.up[s]]->p;
            for (int j = 0; j < t.u; j++) std::memset(F + (size_t)j * lu + j / 8 * 8, 0, sizeof(R) * (lu - j / 8 * 8));
        }
        for (int c : S.kids[s]) {
            const Node& q = S.tree[c]; const R* G = (R*)w.pool[w.up[c]]->p; int lg = (q.u + 15) / 16 * 16;
            const int* to = q.to_parent.data();
            for (int j = 0; j < q.u; j++) {
                const R* g = G + (size_t)j * lg; int cj = to[j];
                if (cj < t.k) { R* d = P + (size_t)cj * ld; for (int i = j; i < q.u; i++) d[to[i]] += g[i]; }
                else { R* d = F + (size_t)(cj - t.k) * lu - t.k; for (int i = j; i < q.u; i++) d[to[i]] += g[i]; }
            }
            w.idle.push_back(w.up[c]);
        }
        if (!panel_factor<R>(m, t.k, P, ld, w.pack)) return false;
        for (int j0 = 0; j0 < t.k; j0 += NB)
            trapezoid_update<R>(t.u, t.u, std::min(NB, t.k - j0), P + t.k + (size_t)j0 * ld, ld, F, lu, w.pack);
    }
    return true;
}

template <class R> static void back_solve(const System& S, Work& w, double* x) {  // x: elimination order
    int ns = (int)S.tree.size();
    for (int s = 0; s < ns; s++) {
        const Node& t = S.tree[s]; int ld = (t.k + t.u + 15) / 16 * 16; const R* P = (R*)w.L.p + t.panel; double* y = x + t.first;
        w.tmp.assign(t.u, 0.0);
        for (int j = 0; j < t.k; j++) {
            const R* l = P + (size_t)j * ld; double v = y[j] /= l[j];
            for (int i = j + 1; i < t.k; i++) y[i] -= l[i] * v;
            const R* q = l + t.k; double* z = w.tmp.data();
            for (int i = 0; i < t.u; i++) z[i] += q[i] * v;
        }
        for (int i = 0; i < t.u; i++) x[t.rows[i]] -= w.tmp[i];
    }
    for (int s = ns; s-- > 0;) {
        const Node& t = S.tree[s]; int ld = (t.k + t.u + 15) / 16 * 16; const R* P = (R*)w.L.p + t.panel; double* y = x + t.first;
        w.tmp.resize(t.u);
        for (int i = 0; i < t.u; i++) w.tmp[i] = x[t.rows[i]];
        for (int j = t.k; j-- > 0;) {
            const R* l = P + (size_t)j * ld; double v = y[j];
            for (int i = j + 1; i < t.k; i++) v -= l[i] * y[i];
            const R* q = l + t.k; const double* z = w.tmp.data(); double a = 0;
            for (int i = 0; i < t.u; i++) a += q[i] * z[i];
            y[j] = (v - a) / l[j];
        }
    }
}

System::~System() { for (Work* w : works) delete w; }

struct Lease {  // a workspace of the System for the time of one solution
    const System& S; Work* w;
    explicit Lease(const System& s) : S(s), w(nullptr) {
        { std::lock_guard<std::mutex> g(S.lock); if (!S.works.empty()) { w = S.works.back(); S.works.pop_back(); } }
        if (!w) w = new Work();
    }
    ~Lease() { std::lock_guard<std::mutex> g(S.lock); S.works.push_back(w); }
};

// ------------------------------------------------------------------------------------------------ physics
static inline void curve(const System& S, int im, double B, double& h, double& dh) {  // H and dH/dB
    const Material& m = S.mats[im];
    const double *b = &S.cb[m.start], *H = &S.ch[m.start], *s = &S.cs[m.start]; int n = m.n;
    if (B > b[n - 1]) { dh = s[n - 1]; h = H[n - 1] + dh * (B - b[n - 1]); return; }
    int lo = S.table[(size_t)im * TAB + std::min(TAB - 1, (int)(B * S.scale[im]))];
    while (lo < n - 2 && b[lo + 1] <= B) lo++;
    double l = b[lo + 1] - b[lo], z = (B - b[lo]) / l, z2 = z * z;
    h = (1 - 3 * z2 + 2 * z2 * z) * H[lo] + z * (1 - 2 * z + z2) * l * s[lo] + z2 * (3 - 2 * z) * H[lo + 1] + z2 * (z - 1) * l * s[lo + 1];
    dh = 6 * (z2 - z) / l * (H[lo] - H[lo + 1]) + (1 - 4 * z + 3 * z2) * s[lo] + (3 * z2 - 2 * z) * s[lo + 1];
}

static void band_weights(double c, double* w) {  // C2 interpolation between ring nodes (sliding band)
    w[0] = c * c * c * (c * (2.5 - c) - 1.5);
    w[1] = c * (c * (c * (c * (3 * c - 7.5) + 4.5) + 0.5) + 0.5);
    w[2] = c * c * (c * (c * (7.5 - 3 * c) - 4.5) - 1) + 1;
    w[3] = c * (c * (c * (c * (c - 2.5) + 1.5) + 0.5) - 0.5);
}

struct Band {  // one air gap at one rotor position
    const Age* a; int ki, ko; double ci, co, M[10][10];
    void node(bool outer, int j, int& n, double& s) const {
        const VI& r = outer ? a->outer : a->inner; j -= outer ? ko : ki;
        int f = j >= 0 ? j / a->n : -((-j + a->n - 1) / a->n);
        n = r[j - f * a->n]; s = (a->anti && (f & 1)) ? -1.0 : 1.0;
    }
    void stencil(int k, int* n, double* s) const {
        for (int i = 0; i < 5; i++) { node(false, k - 1 + i, n[i], s[i]); node(true, k - 1 + i, n[5 + i], s[5 + i]); }
    }
    Band(const Age& age, double rin, double rout) : a(&age) {  // angles in units of the element pitch
        auto split = [](double p, int& k, double& c) { k = (int)std::floor(p + 1e-9); c = std::max(0.0, p - k); };
        split(age.p_in + rin, ki, ci); split(age.p_out + rout, ko, co);
        double i = ci - co, o = 0; if (i < 0) { i += 1; o = 1; }
        double T[4][10] = {}, w[4];
        band_weights(i, w); for (int q = 0; q < 4; q++) { T[0][q] = w[q]; T[1][q + 1] = w[q]; }
        band_weights(o, w); for (int q = 0; q < 4; q++) { T[2][5 + q] = w[q]; T[3][6 + q] = w[q]; }
        double k = age.k, Q[4][4] = {};  // corners: inner left, inner right, outer left, outer right
        auto edge = [&](int p, int q, double v) { Q[p][p] += v; Q[q][q] += v; Q[p][q] -= v; Q[q][p] -= v; };
        edge(0, 1, k / 3); edge(2, 3, k / 3); edge(0, 2, 1 / (3 * k)); edge(1, 3, 1 / (3 * k));
        const double r[4] = {-1, 1, -1, 1}, t[4] = {1, 1, -1, -1};
        for (int p = 0; p < 4; p++) for (int q = 0; q < 4; q++) Q[p][q] += (k * r[p] * r[q] + t[p] * t[q] / k) / 12;
        for (int p = 0; p < 10; p++) for (int q = 0; q < 10; q++) {
            double v = 0;
            for (int x = 0; x < 4; x++) for (int y = 0; y < 4; y++) v += T[x][p] * Q[x][y] * T[y][q];
            M[p][q] = v / MU0;
        }
    }
};

// load vector: currents and magnets (constant during a solution)
static void load(const System& S, const double* J, double* f) {
    std::memset(f, 0, sizeof(double) * S.nd);
    for (int e = 0; e < S.ne; e++) {
        double src = J[S.lab[e]] * S.da[e] / 6 * 1e-6, hx = S.hcx[e] * 5e-4, hy = S.hcy[e] * 5e-4;
        if (src == 0 && hx == 0 && hy == 0) continue;
        for (int i = 0; i < 3; i++) {
            int n = S.tri[3 * e + i], d = S.dof[n];
            if (d >= 0) f[d] += S.sgn[n] * (src + hx * S.c[3 * e + i] - hy * S.b[3 * e + i]);
        }
    }
}

// residual r = K(x) x - f (dof order) and, if L is given, the Newton matrix
template <class R> static void assemble(const System& S, const std::vector<Band>& bands, const double* f, const double* x, double* r, R* L) {
    for (int i = 0; i < S.nd; i++) r[i] = -f[i];
    for (int e = 0; e < S.ne; e++) {
        const Element& t = S.el[e];
        const double b[3] = {t.b0, t.b1, -t.b0 - t.b1}, c[3] = {t.c0, t.c1, -t.c0 - t.c1};
        double a[3], sg[3], g[3];
        for (int i = 0; i < 3; i++) { sg[i] = (t.u[i] & 1) ? -1.0 : 1.0; a[i] = t.u[i] >= 0 ? sg[i] * x[t.u[i] >> 1] : 0.0; }
        double gx = (a[0] * c[0] + a[1] * c[1] + a[2] * c[2]) / t.da, gy = -(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / t.da;
        const Material& m = S.mats[t.mat]; double nu = m.nu, extra = 0;
        if (m.n) {
            double B = std::sqrt(gx * gx + gy * gy) * 1e3, h, dh;
            if (B < 1e-9) nu = S.cs[m.start];
            else { curve(S, t.mat, B, h, dh); nu = h / B; extra = (dh - nu) / (B * B) * 1e6; }
        }
        for (int i = 0; i < 3; i++) { g[i] = gx * c[i] - gy * b[i]; if (t.u[i] >= 0) r[t.u[i] >> 1] += sg[i] * 0.5 * nu * g[i]; }
        if (!L) continue;
        double q = 0.5 / t.da; const uint32_t* at = &S.slot[6 * (size_t)e];
        static const int I[6] = {0, 1, 1, 2, 2, 2}, K[6] = {0, 0, 1, 0, 1, 2};
        for (int z = 0; z < 6; z++) {
            if (at[z] == NONE) continue;
            int i = I[z], j = K[z];
            double v = q * (nu * (b[i] * b[j] + c[i] * c[j]) + extra * g[i] * g[j]) * sg[i] * sg[j];
            if (i != j && (t.u[i] >> 1) == (t.u[j] >> 1)) v *= 2;  // two corners on one unknown (periodic sides meeting)
            L[at[z]] += (R)v;
        }
    }
    for (const Band& B : bands)
        for (int k = 0; k < B.a->n; k++) {
            int n[10], d[10]; double s[10], y[10];
            B.stencil(k, n, s);
            for (int i = 0; i < 10; i++) { d[i] = S.dof[n[i]]; s[i] *= S.sgn[n[i]]; y[i] = d[i] >= 0 ? s[i] * x[d[i]] : 0.0; }
            for (int i = 0; i < 10; i++) {
                if (d[i] < 0) continue;
                double v = 0; for (int j = 0; j < 10; j++) v += B.M[i][j] * y[j];
                r[d[i]] += s[i] * v;
                if (L) for (int j = 0; j < 10; j++) {
                    if (d[j] < 0) continue;
                    int p = S.perm[d[i]], q = S.perm[d[j]];
                    if (p >= q) L[locate(S, p, q)] += (R)(s[i] * s[j] * B.M[i][j]);
                }
            }
        }
}

// ------------------------------------------------------------------------------------------------ interface
// ages: per gap n, periodic (0) / antiperiodic (1), ri, ro, pitch [rad], position of the first ring node (inner, outer) in
// pitches; rings: inner then outer nodes of every gap. mats: nu [m/H], first curve point, number of points (0: linear).
API void* tf_create(int nn, const double* xy, int ne, const int* tri, const int* mat, const int* lab, const double* hc,
                    int nmat, const double* mats, int npt, const double* cb, const double* ch, const double* cs,
                    int nd, const int* dof, const double* sgn, int nage, const double* ages, const int* rings, double* info) {
    System* S = new System();
    S->nn = nn; S->ne = ne; S->nd = nd;
    S->tri.assign(tri, tri + 3 * ne); S->mat.assign(mat, mat + ne); S->lab.assign(lab, lab + ne);
    S->dof.assign(dof, dof + nn); S->sgn.assign(sgn, sgn + nn);
    S->b.resize(3 * ne); S->c.resize(3 * ne); S->da.resize(ne); S->hcx.resize(ne); S->hcy.resize(ne);
    for (int e = 0; e < ne; e++) {
        const double *p = xy + 2 * tri[3 * e], *q = xy + 2 * tri[3 * e + 1], *r = xy + 2 * tri[3 * e + 2];
        double *b = &S->b[3 * e], *c = &S->c[3 * e];
        b[0] = q[1] - r[1]; b[1] = r[1] - p[1]; b[2] = p[1] - q[1];
        c[0] = r[0] - q[0]; c[1] = p[0] - r[0]; c[2] = q[0] - p[0];
        S->da[e] = b[0] * c[1] - b[1] * c[0]; S->hcx[e] = hc[2 * e]; S->hcy[e] = hc[2 * e + 1];
    }
    for (int i = 0; i < nmat; i++) S->mats.push_back({mats[3 * i], (int)mats[3 * i + 1], (int)mats[3 * i + 2]});
    S->cb.assign(cb, cb + npt); S->ch.assign(ch, ch + npt); S->cs.assign(cs, cs + npt);
    for (int g = 0; g < nage; g++) {
        const double* a = ages + 7 * g; Age q; q.n = (int)a[0]; q.anti = (int)a[1];
        q.k = (a[3] - a[2]) / ((a[2] + a[3]) / 2 * a[4]); q.p_in = a[5]; q.p_out = a[6];
        q.inner.assign(rings, rings + q.n); rings += q.n; q.outer.assign(rings, rings + q.n); rings += q.n;
        S->ages.push_back(q);
    }
    std::vector<double> dxy(2 * (size_t)nd);
    for (int i = nn; i-- > 0;) if (dof[i] >= 0) { dxy[2 * dof[i]] = xy[2 * i]; dxy[2 * dof[i] + 1] = xy[2 * i + 1]; }
    symbolic(*S, dxy);
    if (S->panel_size >= NONE) { delete S; return nullptr; }
    VI order(ne), rank(ne);
    for (int e = 0; e < ne; e++) {
        order[e] = e; rank[e] = nd;
        for (int i = 0; i < 3; i++) if (dof[tri[3 * e + i]] >= 0) rank[e] = std::min(rank[e], S->perm[dof[tri[3 * e + i]]]);
    }
    std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return rank[p] < rank[q]; });
    S->slot.resize(6 * (size_t)ne); S->el.resize(ne);
    static const int I[6] = {0, 1, 1, 2, 2, 2}, K[6] = {0, 0, 1, 0, 1, 2};
    for (int k = 0; k < ne; k++) {
        int e = order[k]; const int* t = tri + 3 * e; Element& q = S->el[k];
        for (int i = 0; i < 3; i++) q.u[i] = dof[t[i]] >= 0 ? dof[t[i]] * 2 + (sgn[t[i]] < 0) : -1;
        q.mat = mat[e]; q.b0 = S->b[3 * e]; q.b1 = S->b[3 * e + 1]; q.c0 = S->c[3 * e]; q.c1 = S->c[3 * e + 1]; q.da = S->da[e];
        for (int z = 0; z < 6; z++) {
            int u = dof[t[I[z]]], v = dof[t[K[z]]];
            S->slot[6 * (size_t)k + z] = u < 0 || v < 0 ? NONE : (uint32_t)locate(*S, S->perm[u], S->perm[v]);
        }
    }
    S->table.assign((size_t)nmat * TAB, 0); S->scale.assign(nmat, 0.0);
    for (int m = 0; m < nmat; m++) {
        const Material& q = S->mats[m];
        if (!q.n) continue;
        const double* bb = &S->cb[q.start]; S->scale[m] = TAB / bb[q.n - 1];
        for (int i = 0, k = 0; i < TAB; i++) {  // (a segment that surely starts at or before the interval)
            while (k < q.n - 2 && k < 255 && bb[k + 1] <= (i - 0.01) / S->scale[m]) k++;
            S->table[(size_t)m * TAB + i] = (uint8_t)k;
        }
    }
    if (info) { info[0] = (double)S->panel_size; info[1] = S->flops; info[2] = (double)S->tree.size(); info[3] = S->tree.back().k; }
    return S;
}
API void tf_free(void* h) { delete (System*)h; }

// Newton direction d = -K(x)^-1 r(x); the residual r is always computed in double precision
template <class R> static bool direction(const System& S, const std::vector<Band>& bands, Work& w) {
    R* L = (R*)w.L.get(sizeof(R) * S.panel_size);
    std::memset(L, 0, sizeof(R) * S.panel_size);
    assemble<R>(S, bands, w.f.data(), w.x.data(), w.r.data(), L);
    return factorise<R>(S, w);
}
template <class R> static void apply(const System& S, Work& w) {
    for (int i = 0; i < S.nd; i++) w.y[S.perm[i]] = -w.r[i];
    back_solve<R>(S, w, w.y.data());
    for (int i = 0; i < S.nd; i++) w.d[i] = w.y[S.perm[i]];
}
static double norm(const std::vector<double>& v) { double s = 0; for (double q : v) s += q * q; return std::sqrt(s); }

// J: current density [A/m²] per label; turn: rotation of (inner, outer) ring per gap in pitches; A: nodal potential, start
// value in, solution out. out: iterations, relative residual, relative last step, factorisations. Returns 0, 1: not
// converged, 2: matrix not positive definite.
//
// The factorisation is made in single precision (half the memory, twice the speed): it only gives the direction of a
// step. What is solved – residual, line search, convergence – is in double precision, so the result does not depend on it.
// If a step fails or gets nowhere, the factorisation goes on in double precision.
static const double REUSE = 3e-5;  // relative size of a step below which the factorisation is used again
API int tf_solve(void* h, const double* J, const double* turn, double* A, double tol, int max_it, double* out) {
    const System& S = *(System*)h; int nd = S.nd;
    std::vector<Band> bands;
    for (size_t g = 0; g < S.ages.size(); g++) bands.emplace_back(S.ages[g], turn[2 * g], turn[2 * g + 1]);
    Lease lease(S); Work& w = *lease.w;
    std::vector<double> &x = w.x, &r = w.r, &d = w.d, &y = w.y, &r2 = w.r2;
    x.assign(nd, 0.0); r.resize(nd); d.resize(nd); y.resize(nd); r2.resize(nd);
    for (int i = 0; i < S.nn; i++) if (S.dof[i] >= 0) x[S.dof[i]] = S.sgn[i] * A[i];
    bool linear = true; for (auto& m : S.mats) linear = linear && !m.n;
    bool fine = false;  // factorisation in double precision
    w.f.resize(nd); load(S, J, w.f.data());
    double bn = norm(w.f), step = 1, rn = 0, before = 1e300; int it = 0, status = 1, factors = 0; bool keep = false;
    if (bn == 0) {  // no current, no magnet: no field (every relative limit below would fail on it)
        std::fill(A, A + S.nn, 0.0);
        if (out) out[0] = out[1] = out[2] = out[3] = 0;
        return 0;
    }
    for (; it < max_it; it++) {
        // the matrix hardly changes any more (or not at all: linear): the factor of the step before still gives a
        // good direction; if it does not bring the residual down quickly, the next step has a new one
        if (keep) std::swap(r, r2);
        else {
            bool ok = fine ? direction<double>(S, bands, w) : direction<float>(S, bands, w);
            factors++;
            if (!ok) { if (fine) { status = 2; break; } fine = true; continue; }
        }
        if (fine) apply<double>(S, w); else apply<float>(S, w);
        double g0 = 0, xn = 0, dn = 0;
        for (int i = 0; i < nd; i++) g0 += r[i] * d[i];
        if (!(g0 <= 0)) { if (keep) { keep = false; continue; } if (fine) { status = 2; break; } fine = true; continue; }
        // line search on the convex energy: its slope along d has to come down to a tenth of the first one
        double al = 1, lo = 0, glo = g0, hi = -1, ghi = 0;
        for (int ls = 0; ls < 15; ls++) {
            for (int i = 0; i < nd; i++) y[i] = x[i] + al * d[i];
            assemble<double>(S, bands, w.f.data(), y.data(), r2.data(), nullptr);
            if (linear) break;
            double g = 0; for (int i = 0; i < nd; i++) g += r2[i] * d[i];
            if (std::fabs(g) <= 0.1 * std::fabs(g0) || std::fabs(g0) < 1e-26) break;
            if (g < 0) { lo = al; glo = g; } else { hi = al; ghi = g; }
            if (hi < 0) { if (al >= 4) break; al *= 2; continue; }
            double s = lo - glo * (hi - lo) / (ghi - glo);
            al = std::min(std::max(s, lo + 0.1 * (hi - lo)), hi - 0.1 * (hi - lo));
        }
        for (int i = 0; i < nd; i++) { double s = y[i] - x[i]; dn += s * s; xn += y[i] * y[i]; }
        std::swap(x, y); step = xn > 0 ? std::sqrt(dn / xn) : 0;
        // converged: the step is small and no single (tiny) element is still off – the step norm alone would hide it
        rn = norm(r2);
        if ((step < tol && al > 0.5 && rn <= (linear ? 1e-11 : 1e-9) * bn) || step < 1e-12) { it++; status = 0; break; }
        if (it > 25 && rn > 0.5 * before) fine = true;
        keep = linear || (step < REUSE && al > 0.5 && (!keep || rn < 0.1 * before));
        before = rn;
    }
    if (out) { out[0] = it; out[1] = bn > 0 ? rn / bn : 0; out[2] = step; out[3] = factors; }
    for (int i = 0; i < S.nn; i++) A[i] = S.dof[i] >= 0 ? S.sgn[i] * x[S.dof[i]] : 0.0;
    return status;
}

// flux density (B_r, B_t) [T] at the centre of every element of the air gap g; Rm: mean radius [mm]
API void tf_gap(void* h, int g, double rin, double rout, const double* A, double ri, double ro, double dt, double* br, double* bt) {
    const System& S = *(System*)h; Band B(S.ages[g], rin, rout);
    double wi[4], wo[4], R = (ri + ro) / 2 * 1e-3, dr = (ro - ri) * 1e-3;
    band_weights(B.ci, wi); band_weights(B.co, wo);
    for (int k = 0; k < B.a->n; k++) {
        int n[10]; double s[10], a[10];
        B.stencil(k, n, s);
        for (int i = 0; i < 10; i++) a[i] = s[i] * A[n[i]];
        double il = 0, ir = 0, ol = 0, or_ = 0;
        for (int q = 0; q < 4; q++) { il += wi[q] * a[q]; ir += wi[q] * a[q + 1]; ol += wo[q] * a[5 + q]; or_ += wo[q] * a[6 + q]; }
        br[k] = (ir - il + or_ - ol) / (2 * dt * R); bt[k] = (il + ir - ol - or_) / (2 * dr);
    }
}
