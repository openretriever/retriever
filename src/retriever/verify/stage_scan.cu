// SPDX-License-Identifier: Apache-2.0
// The host build exercises the same lane function with no CUDA dependencies.
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define DEVICE __device__ __forceinline__
#define KERNEL __global__
#define INF_VALUE __longlong_as_double(0x7ff0000000000000LL)
#else
extern "C++" {
#include <limits>
}
#define DEVICE inline
#define KERNEL
#define INF_VALUE std::numeric_limits<double>::infinity()
#endif

using Index = long long;
using Code = signed char;

DEVICE double smaller(double x, double y) { return x < y ? x : y; }

KERNEL void stage_scan(
    const Sample *input, const Index *ids, const double *params, const bool *binary,
    const Index *dest, const Code *guards, const bool *safe, const bool *invariant,
    const bool *accept,
    const bool *reject, const Index *failure, Code *verdict, double *low,
    double *high, Index *first, Index *rule, Index *stage, Index *gaps,
    Index *blame_stage, int B, int T, int K, int Q, int C, int completion
) {
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
    const Index b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
#else
    for (Index b = 0; b < B; ++b) {
#endif
    const Index k = ids[b];
    const double inf = INF_VALUE;
    Index q = 0, tick = -1, blame = -1, missing = 0, failed_in = -1;
    double lo = inf, hi = inf;
    bool pending = false;
    if (k < 0 || k >= K) {
        // Never index a table with a malformed task ID.
        q = -1;
        lo = -inf;
        missing = T;
    } else {
        for (int t = 0; t < T; ++t) {
            const Index entry = q;
            Index state = k * Q + q;
            Code truth[ATOMS];
            for (int j = 0; j < ATOMS; ++j) {
                const Index p = k * ATOMS + j;
                const double value = input[(b * T + t) * ATOMS + j];
                const bool flag = binary[p];
                const bool known = value > -inf && value < inf &&
                                   (!flag || value == 0 || value == 1);
                const double margin = flag ? (value == 1 ? inf : -inf)
                    : smaller(value - params[2 * p], params[2 * p + 1] - value);
                truth[j] = known ? (margin >= 0 ? 1 : -1) : 0;
                // Once an earlier guard is unresolved, the monitor's stage
                // cannot prove a local violation. Global limits still apply.
                if (!(pending ? invariant[p] : safe[state * ATOMS + j])) continue;
                lo = smaller(lo, known ? margin : -inf);
                hi = smaller(hi, known ? margin : inf);
                if (!known) ++missing;
                if (truth[j] < 0 && tick < 0) {
                    tick = t;
                    blame = j;
                    failed_in = entry;
                }
            }
            for (int c = 0; c < C; ++c) {
                const Index edge = state * C + c;
                if (dest[edge] < 0) break;
                if (dest[edge] >= Q) {
                    pending = true;
                    ++missing;
                    break;
                }
                bool possible = true, uncertain = false;
                for (int j = 0; j < ATOMS; ++j) {
                    const Code literal = guards[edge * ATOMS + j];
                    if (!literal) continue;
                    if (truth[j] == -literal) possible = false;
                    if (!truth[j]) uncertain = true;
                }
                if (!possible) continue;
                if (uncertain) {
                    ++missing;
                    pending = true;
                } else {
                    q = dest[edge];
                }
                break;
            }
            state = k * Q + q;
            if (!pending && reject[state] && tick < 0) {
                tick = t;
                blame = failure[state];
                failed_in = entry;
            }
        }
        const Index last = k * Q + q;
        const bool incomplete = !accept[last] && !reject[last] && !pending;
        if (incomplete && tick < 0) {
            tick = T - 1;
            blame = completion;
            failed_in = q;
        }
        if (!accept[last] || pending) lo = -inf;
        if ((!pending && reject[last]) || incomplete) hi = -inf;
    }
    verdict[b] = tick >= 0 ? 0 : (lo >= 0 ? 1 : -1);
    low[b] = lo;
    high[b] = hi;
    first[b] = tick;
    rule[b] = blame;
    stage[b] = q;
    gaps[b] = missing;
    blame_stage[b] = failed_in;
#if !defined(__CUDACC_RTC__) && !defined(__CUDACC__)
    }
#endif
}
