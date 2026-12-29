// TorqueForge: the iron (nonlinear) part of the 3D magnetostatic problems, for the Newton iteration in
// torqueforge3d/fem/newton.py. Written for TorqueForge.
//
// The discrete problem is the one NGSolve sets up: the caller extracts, once per mesh, curl of the nine shape functions
// at NGSolve's integration points of every iron prism. Here the energy, its gradient and its Hessian are evaluated from
// them for a B-H curve that is linear between its points, together with the constant matrix of the linear regions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#define API extern "C" __declspec(dllexport)

static const int ND = 9, NP = ND * (ND + 1) / 2;

struct Curve { std::vector<double> b, h, w; };  // w: energy density at the points

struct Iron3 {
    int n, ne, nq, threads;
    std::vector<int64_t> fp; std::vector<int> fc; std::vector<double> fv;  // matrix of the linear regions, free unknowns
    std::vector<int> ia, ja; std::vector<double> base;                     // upper triangle of the sum, base: linear part
    std::vector<int> dof;       // ne x 9: free unknown or -1
    std::vector<int> slot;      // ne x 45: position in ja or -1
    std::vector<double> g, w;   // g: ne x nq x 9 x (x, y, z, 0), w: ne x nq
    std::vector<int> curve; std::vector<Curve> curves;
    std::vector<double> er, ek;      // per element: gradient, Hessian

    template <class F> void parallel(int64_t m, F f) const {
        int t = (int)std::min<int64_t>(threads, std::max<int64_t>(1, m / 1024));
        std::vector<std::thread> pool;
        for (int i = 1; i < t; i++) pool.emplace_back([=] { f(m * i / t, m * (i + 1) / t, i); });
        f(0, m / t, 0);
        for (auto& p : pool) p.join();
    }

    void scatter(double* values) const {  // linear part + element matrices
        std::copy(base.begin(), base.end(), values);
        for (int64_t e = 0; e < ne; e++) {
            const int* d = &dof[e * ND]; const int* sl = &slot[e * NP]; const double* k = &ek[e * NP];
            for (int i = 0, m = 0; i < ND; i++) for (int j = 0; j <= i; j++, m++)
                if (sl[m] >= 0) values[sl[m]] += (i != j && d[i] == d[j]) ? 2 * k[m] : k[m];  // (two edges on one unknown)
        }
    }
};

typedef double v4 __attribute__((vector_size(32), aligned(8)));

API void* ti_create(int nfull, const int64_t* ptr, const int64_t* cols, const double* vals, const int* fresh, int n, int ne, int nq,
                    const double* g, const double* w, const int* dof, const int* curve, int nc, const int* cstart, const double* cb,
                    const double* ch, int threads) {
    Iron3* s = new Iron3(); s->n = n; s->ne = ne; s->nq = nq; s->threads = std::max(1, threads);
    s->dof.resize((size_t)ne * ND); s->curve.assign(curve, curve + ne); s->w.assign(w, w + (size_t)ne * nq);
    for (size_t i = 0; i < s->dof.size(); i++) s->dof[i] = dof[i] < 0 ? -1 : fresh[dof[i]];
    s->g.assign((size_t)ne * nq * ND * 4, 0.0);
    for (size_t p = 0; p < (size_t)ne * nq; p++)
        for (int k = 0; k < 3; k++) for (int j = 0; j < ND; j++) s->g[(p * ND + j) * 4 + k] = g[(p * 3 + k) * ND + j];
    for (int c = 0; c < nc; c++) {
        Curve q; q.b.assign(cb + cstart[c], cb + cstart[c + 1]); q.h.assign(ch + cstart[c], ch + cstart[c + 1]); q.w.assign(q.b.size(), 0.0);
        for (size_t i = 1; i < q.b.size(); i++) q.w[i] = q.w[i - 1] + (q.b[i] - q.b[i - 1]) * (q.h[i] + q.h[i - 1]) / 2;
        s->curves.push_back(std::move(q));
    }
    // linear matrix on the free unknowns (their numbers rise with the full ones: the columns stay sorted)
    s->fp.assign(n + 1, 0);
    for (int i = 0; i < nfull; i++) if (fresh[i] >= 0) { int64_t c = 0; for (int64_t k = ptr[i]; k < ptr[i + 1]; k++) c += fresh[cols[k]] >= 0; s->fp[fresh[i] + 1] = c; }
    for (int i = 0; i < n; i++) s->fp[i + 1] += s->fp[i];
    s->fc.resize(s->fp[n]); s->fv.resize(s->fp[n]);
    for (int i = 0; i < nfull; i++) if (fresh[i] >= 0) {
        int64_t z = s->fp[fresh[i]];
        for (int64_t k = ptr[i]; k < ptr[i + 1]; k++) { int c = fresh[cols[k]]; if (c >= 0) { s->fc[z] = c; s->fv[z++] = vals[k]; } }
    }
    // couplings of the iron elements by row
    std::vector<int64_t> cp(n + 1, 0);
    auto pairs = [&](auto f) {
        for (int e = 0; e < ne; e++) { const int* d = &s->dof[(size_t)e * ND];
            for (int i = 0; i < ND; i++) for (int j = 0; j <= i; j++) if (d[i] >= 0 && d[j] >= 0) f(e, i * (i + 1) / 2 + j, std::min(d[i], d[j]), std::max(d[i], d[j])); }
    };
    pairs([&](int, int, int r, int) { cp[r + 1]++; });
    for (int i = 0; i < n; i++) cp[i + 1] += cp[i];
    std::vector<int> cc(cp[n]); std::vector<int64_t> at(cp.begin(), cp.end() - 1);
    pairs([&](int, int, int r, int c) { cc[at[r]++] = c; });
    s->ia.assign(n + 1, 0); s->ja.reserve(s->fc.size() / 2 + n); s->base.reserve(s->fc.size() / 2 + n);
    for (int r = 0; r < n; r++) {
        auto a = cc.begin() + cp[r], z = cc.begin() + cp[r + 1]; std::sort(a, z); z = std::unique(a, z);
        int64_t k = std::lower_bound(s->fc.begin() + s->fp[r], s->fc.begin() + s->fp[r + 1], r) - s->fc.begin(), ke = s->fp[r + 1];
        while (k < ke || a < z) {
            int c = k < ke ? s->fc[k] : INT32_MAX, d = a < z ? *a : INT32_MAX, m = std::min(c, d);
            s->ja.push_back(m); s->base.push_back(c == m ? s->fv[k] : 0.0);
            if (c == m) k++;
            if (d == m) ++a;
        }
        s->ia[r + 1] = (int)s->ja.size();
    }
    s->slot.assign((size_t)ne * NP, -1);
    pairs([&](int e, int q, int r, int c) { s->slot[(size_t)e * NP + q] = (int)(std::lower_bound(s->ja.begin() + s->ia[r], s->ja.begin() + s->ia[r + 1], c) - s->ja.begin()); });
    s->er.resize((size_t)ne * ND); s->ek.resize((size_t)ne * NP);
    return s;
}
API void ti_free(void* h) { delete (Iron3*)h; }
API int64_t ti_nnz(void* h) { return (int64_t)((Iron3*)h)->ja.size(); }
API void ti_pattern(void* h, int* ia, int* ja) {
    const Iron3& s = *(Iron3*)h; std::copy(s.ia.begin(), s.ia.end(), ia); std::copy(s.ja.begin(), s.ja.end(), ja);
}

API void ti_linear(void* h, const double* x, double* y) {  // y = K x, K: matrix of the linear regions
    const Iron3& s = *(Iron3*)h;
    s.parallel(s.n, [&s, x, y](int64_t a, int64_t b, int) {
        for (int64_t i = a; i < b; i++) { double v = 0; for (int64_t k = s.fp[i]; k < s.fp[i + 1]; k++) v += s.fv[k] * x[s.fc[k]]; y[i] = v; }
    });
}

// energy of the iron at x (returned); its gradient is added to r; values: the upper triangle linear part + Hessian (or null)
API double ti_iron(void* h, const double* x, double* r, double* values) {
    Iron3& s = *(Iron3*)h; std::vector<double> en(s.threads * 8, 0.0);
    s.parallel(s.ne, [&s, &en, x, values](int64_t a, int64_t z, int t) {
        double sum = 0;
        for (int64_t e = a; e < z; e++) {
            const int* d = &s.dof[e * ND]; const Curve& q = s.curves[s.curve[e]]; int last = (int)q.b.size() - 2;
            double u[ND]; for (int i = 0; i < ND; i++) u[i] = d[i] >= 0 ? x[d[i]] : 0.0;
            double* er = &s.er[e * ND]; double* ek = &s.ek[e * NP]; std::memset(er, 0, ND * sizeof(double));
            if (values) std::memset(ek, 0, NP * sizeof(double));
            for (int p = 0; p < s.nq; p++) {
                size_t at = e * s.nq + p; const v4* g = (const v4*)&s.g[at * ND * 4];
                v4 b{}; for (int i = 0; i < ND; i++) b += g[i] * u[i];
                double bm = std::sqrt(1e-14 + b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
                int k = std::min(last, (int)(std::upper_bound(q.b.begin(), q.b.end(), bm) - q.b.begin()) - 1);
                double dh = (q.h[k + 1] - q.h[k]) / (q.b[k + 1] - q.b[k]), hv = q.h[k] + dh * (bm - q.b[k]), w = s.w[at];
                sum += w * (q.w[k] + (q.h[k] + hv) / 2 * (bm - q.b[k]));
                double c1 = w * hv / bm, c2 = w * (dh - hv / bm) / (bm * bm), gb[ND];
                for (int i = 0; i < ND; i++) { v4 v = g[i] * b; gb[i] = v[0] + v[1] + v[2]; er[i] += c1 * gb[i]; }
                if (!values) continue;
                for (int i = 0, m = 0; i < ND; i++) {
                    v4 gi = g[i] * c1; double ci = c2 * gb[i];
                    for (int j = 0; j <= i; j++, m++) { v4 v = gi * g[j]; ek[m] += v[0] + v[1] + v[2] + ci * gb[j]; }
                }
            }
        }
        en[t * 8] = sum;
    });
    for (size_t i = 0; i < s.dof.size(); i++) if (s.dof[i] >= 0) r[s.dof[i]] += s.er[i];
    if (values) s.scatter(values);
    double sum = 0; for (int t = 0; t < s.threads; t++) sum += en[t * 8];
    return sum;
}
