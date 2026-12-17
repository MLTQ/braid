#include "kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>

namespace braid {

namespace {

__device__ __forceinline__ float warpReduceSumBwd(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warpAllReduceSumBwd(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float blockReduceSum256Bwd(float val, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warpReduceSumBwd(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem[lane] : 0.0f;
    if (wid == 0) val = warpReduceSumBwd(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

// Generic warp-multiple block sum for any blockDim.x in {32, 64, 96, 128, 160, 192, 224, 256}
__device__ __forceinline__ float blockReduceSumVar(float val, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nWarps = (blockDim.x + 31) >> 5;
    val = warpReduceSumBwd(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warpReduceSumBwd(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

struct CommittedPtrsBwd {
    const __nv_bfloat16 *p[8];
};

struct CommittedGradPtrsBwd {
    float *g[8];
};

} // namespace

// ── FP32 Gradient Accumulator Helpers ─────────────────────────────────────────

__global__ void addBF16ToF32Kernel(float *__restrict__ dst,
                                   const __nv_bfloat16 *__restrict__ src,
                                   int N, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += scale * __bfloat162float(src[i]);
}

void kAddBF16ToF32(void *stream, float *dstF32, const uint16_t *srcBF16, int N, float scale) {
    if (N <= 0) return;
    addBF16ToF32Kernel<<<(N + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dstF32, reinterpret_cast<const __nv_bfloat16 *>(srcBF16), N, scale);
}

__global__ void addF32InplaceKernel(float *__restrict__ dst,
                                    const float *__restrict__ src,
                                    int N, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += scale * src[i];
}

void kAddF32Inplace(void *stream, float *dstF32, const float *srcF32, int N, float scale) {
    if (N <= 0) return;
    addF32InplaceKernel<<<(N + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dstF32, srcF32, N, scale);
}

// ── Exact Block AttnRes + 2-Step Simplex Energy Routing Backward ──────────────

__global__ void energyRouteBwdKernel(CommittedPtrsBwd committed, int nCommitted,
                                     const __nv_bfloat16 *__restrict__ partial,
                                     const __nv_bfloat16 *__restrict__ qw,
                                     const __nv_bfloat16 *__restrict__ wU,
                                     const __nv_bfloat16 *__restrict__ sigma,
                                     const __nv_bfloat16 *__restrict__ dOut,
                                     CommittedGradPtrsBwd dCommitted,
                                     float *__restrict__ dPartial,
                                     int N_rows, int D, int rank, int steps, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int nSources = nCommitted + 1;
    const __nv_bfloat16 *dyRow = dOut + size_t(row) * D;
    if (nSources == 1) {
        if (dPartial) {
            float *dpRow = dPartial + size_t(row) * D;
            for (int d = tid; d < D; d += blockDim.x) dpRow[d] += __bfloat162float(dyRow[d]);
        }
        return;
    }
    if (steps > 6) steps = 6;
    const bool useEnergy = (steps > 0 && rank > 0 && wU != nullptr && sigma != nullptr);

    __shared__ float sWarpSq[8];
    __shared__ float sWarpDot[8];
    __shared__ float sWarpGa[8];
    __shared__ float sWarpP[8][32];
    __shared__ float sRs[9];
    __shared__ float sLogits[9];
    __shared__ float sP[9][32];
    __shared__ float sGAlphaInit[9];
    __shared__ float sAlphaHist[7][9];
    __shared__ float sC[6][32];
    __shared__ float sGLogit[9];
    __shared__ float sGP[9][32];
    __shared__ float sDot[9];
    __shared__ float sAlphaFinal[9];

    // 1. Recompute per-source rs, logits, P[s, r], and upstream gAlphaInit[s] = dot(dOut, x_s)
    for (int s = 0; s < nSources; ++s) {
        const __nv_bfloat16 *src = (s < nCommitted)
            ? (committed.p[s] + size_t(row) * D)
            : (partial + size_t(row) * D);

        float locSq = 0.0f;
        float locDot = 0.0f;
        float locGa = 0.0f;
        float locP[32];
        if (useEnergy) {
            for (int r = 0; r < rank; ++r) locP[r] = 0.0f;
        }

        for (int d = tid; d < D; d += blockDim.x) {
            float v = __bfloat162float(src[d]);
            float dy = __bfloat162float(dyRow[d]);
            locSq += v * v;
            locDot += v * __bfloat162float(qw[d]);
            locGa += v * dy;
            if (useEnergy) {
                const __nv_bfloat16 *wUr = wU + size_t(d) * rank;
                for (int r = 0; r < rank; ++r) {
                    locP[r] += v * __bfloat162float(wUr[r]);
                }
            }
        }

        locSq = warpReduceSumBwd(locSq);
        locDot = warpReduceSumBwd(locDot);
        locGa = warpReduceSumBwd(locGa);
        if (lane == 0) {
            sWarpSq[wid] = locSq;
            sWarpDot[wid] = locDot;
            sWarpGa[wid] = locGa;
        }
        if (useEnergy) {
            for (int r = 0; r < rank; ++r) {
                float pr = warpReduceSumBwd(locP[r]);
                if (lane == 0) sWarpP[wid][r] = pr;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float totSq = 0.0f, totDot = 0.0f, totGa = 0.0f;
            for (int w = 0; w < 8; ++w) {
                totSq += sWarpSq[w];
                totDot += sWarpDot[w];
                totGa += sWarpGa[w];
            }
            float rs = rsqrtf(totSq / float(D) + eps);
            sRs[s] = rs;
            sLogits[s] = totDot * rs;
            sGAlphaInit[s] = totGa;
            if (useEnergy) {
                for (int r = 0; r < rank; ++r) {
                    float tp = 0.0f;
                    for (int w = 0; w < 8; ++w) tp += sWarpP[w][r];
                    sP[s][r] = tp * rs;
                }
            }
        }
        __syncthreads();
    }

    // 2. Exact forward & reverse-mode AD through simplex mirror descent on thread 0
    if (tid == 0) {
        float m = sLogits[0];
        for (int s = 1; s < nSources; ++s) m = fmaxf(m, sLogits[s]);
        float sumE = 0.0f;
        for (int s = 0; s < nSources; ++s) {
            sAlphaHist[0][s] = expf(sLogits[s] - m);
            sumE += sAlphaHist[0][s];
        }
        for (int s = 0; s < nSources; ++s) sAlphaHist[0][s] /= sumE;

        float sig[32];
        if (useEnergy) {
            for (int r = 0; r < rank; ++r) sig[r] = __bfloat162float(sigma[r]);
            for (int st = 0; st < steps; ++st) {
                for (int r = 0; r < rank; ++r) {
                    float cr = 0.0f;
                    for (int s = 0; s < nSources; ++s) cr += sAlphaHist[st][s] * sP[s][r];
                    sC[st][r] = cr * sig[r];
                }
                float shifted[9];
                float sm = -1e30f;
                for (int s = 0; s < nSources; ++s) {
                    float sh = 0.0f;
                    for (int r = 0; r < rank; ++r) sh += sP[s][r] * sC[st][r];
                    shifted[s] = sLogits[s] + sh;
                    sm = fmaxf(sm, shifted[s]);
                }
                float se = 0.0f;
                for (int s = 0; s < nSources; ++s) {
                    sAlphaHist[st + 1][s] = expf(shifted[s] - sm);
                    se += sAlphaHist[st + 1][s];
                }
                for (int s = 0; s < nSources; ++s) sAlphaHist[st + 1][s] /= se;
            }
        }

        int finalIdx = useEnergy ? steps : 0;
        float gAlpha[9];
        for (int s = 0; s < nSources; ++s) {
            sAlphaFinal[s] = sAlphaHist[finalIdx][s];
            gAlpha[s] = sGAlphaInit[s];
            sGLogit[s] = 0.0f;
            if (useEnergy) {
                for (int r = 0; r < rank; ++r) sGP[s][r] = 0.0f;
            }
        }

        if (useEnergy) {
            for (int st = steps - 1; st >= 0; --st) {
                float dotA = 0.0f;
                for (int s = 0; s < nSources; ++s) dotA += sAlphaHist[st + 1][s] * gAlpha[s];
                float gZ[9];
                for (int s = 0; s < nSources; ++s) {
                    gZ[s] = sAlphaHist[st + 1][s] * (gAlpha[s] - dotA);
                    sGLogit[s] += gZ[s];
                }
                float gC[32];
                for (int r = 0; r < rank; ++r) {
                    float gc = 0.0f;
                    for (int s = 0; s < nSources; ++s) gc += gZ[s] * sP[s][r];
                    gC[r] = gc;
                    for (int s = 0; s < nSources; ++s) {
                        sGP[s][r] += gZ[s] * sC[st][r] + sAlphaHist[st][s] * sig[r] * gc;
                    }
                }
                for (int s = 0; s < nSources; ++s) {
                    float gaNext = 0.0f;
                    for (int r = 0; r < rank; ++r) gaNext += sig[r] * sP[s][r] * gC[r];
                    gAlpha[s] = gaNext;
                }
            }
        }

        // Reverse through initial softmax alpha[0] = softmax(sLogits)
        float dotA0 = 0.0f;
        for (int s = 0; s < nSources; ++s) dotA0 += sAlphaHist[0][s] * gAlpha[s];
        for (int s = 0; s < nSources; ++s) {
            sGLogit[s] += sAlphaHist[0][s] * (gAlpha[s] - dotA0);
        }

        // Exact RMSNorm inner-product coefficient dot_s = gLogit[s]*l_s + sum_r gP[s,r]*P[s,r]
        for (int s = 0; s < nSources; ++s) {
            float dt = sGLogit[s] * sLogits[s];
            if (useEnergy) {
                for (int r = 0; r < rank; ++r) dt += sGP[s][r] * sP[s][r];
            }
            sDot[s] = dt;
        }
    }
    __syncthreads();

    // 3. Accumulate exact input gradients into dCommitted[0..nCommitted-1] and dPartial
    float invD = 1.0f / float(D);
    for (int s = 0; s < nSources; ++s) {
        float *dstGrad = (s < nCommitted)
            ? (dCommitted.g[s] ? (dCommitted.g[s] + size_t(row) * D) : nullptr)
            : (dPartial ? (dPartial + size_t(row) * D) : nullptr);
        if (!dstGrad) continue;

        const __nv_bfloat16 *src = (s < nCommitted)
            ? (committed.p[s] + size_t(row) * D)
            : (partial + size_t(row) * D);

        float alphaS = sAlphaFinal[s];
        float rs = sRs[s];
        float gL = sGLogit[s];
        float coeff = rs * rs * sDot[s] * invD;

        for (int d = tid; d < D; d += blockDim.x) {
            float x = __bfloat162float(src[d]);
            float dy = __bfloat162float(dyRow[d]);
            float u = gL * __bfloat162float(qw[d]);
            if (useEnergy) {
                const __nv_bfloat16 *wUr = wU + size_t(d) * rank;
                for (int r = 0; r < rank; ++r) {
                    u += sGP[s][r] * __bfloat162float(wUr[r]);
                }
            }
            dstGrad[d] += alphaS * dy + rs * u - coeff * x;
        }
    }
}

void kEnergyRouteBwdBF16(void *stream,
                         const uint16_t *const *committedHostPtrs, int nCommitted,
                         const uint16_t *partial,
                         const uint16_t *qw, const uint16_t *wU, const uint16_t *sigma,
                         const uint16_t *dOut,
                         float *const *dCommittedF32HostPtrs, float *dPartialF32,
                         int N_rows, int D, int rank, int steps, float eps) {
    if (N_rows <= 0) return;
    CommittedPtrsBwd cp{};
    CommittedGradPtrsBwd gp{};
    for (int c = 0; c < nCommitted && c < 8; ++c) {
        cp.p[c] = reinterpret_cast<const __nv_bfloat16 *>(committedHostPtrs[c]);
        gp.g[c] = dCommittedF32HostPtrs ? dCommittedF32HostPtrs[c] : nullptr;
    }
    energyRouteBwdKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        cp, nCommitted,
        reinterpret_cast<const __nv_bfloat16 *>(partial),
        reinterpret_cast<const __nv_bfloat16 *>(qw),
        reinterpret_cast<const __nv_bfloat16 *>(wU),
        reinterpret_cast<const __nv_bfloat16 *>(sigma),
        reinterpret_cast<const __nv_bfloat16 *>(dOut),
        gp, dPartialF32,
        N_rows, D, rank, steps, eps);
}

// ── Exact Flash-Style Causal GQA Attention Backward (Zero O(S^2) VRAM) ────────

__global__ void gqaBwdDQKernel(const __nv_bfloat16 *__restrict__ q,
                               const __nv_bfloat16 *__restrict__ k,
                               const __nv_bfloat16 *__restrict__ v,
                               const __nv_bfloat16 *__restrict__ out,
                               const __nv_bfloat16 *__restrict__ dOut,
                               __nv_bfloat16 *__restrict__ dQ,
                               float *__restrict__ tmpLse,
                               float *__restrict__ tmpD,
                               int B, int S, int Hq, int Hkv, int Dh) {
    // Grid: (B * S, Hq), Block: Dh
    int bs = blockIdx.x;
    int hq = blockIdx.y;
    int d = threadIdx.x;
    if (bs >= B * S || hq >= Hq || d >= Dh) return;

    int b = bs / S;
    int s = bs % S;
    int kvGroup = Hq / Hkv;
    int hkv = hq / kvGroup;
    float scale = rsqrtf(float(Dh));

    size_t qOff = (size_t(bs) * Hq + hq) * Dh + d;
    float qv = __bfloat162float(q[qOff]) * scale;
    float ov = __bfloat162float(out[qOff]);
    float dov = __bfloat162float(dOut[qOff]);

    __shared__ float smem[8];
    float D_row = blockReduceSumVar(dov * ov, smem);

    // Pass 1: online LSE over causal keys t = 0..s
    float mMax = -1e30f;
    float lSum = 0.0f;
    for (int t = 0; t <= s; ++t) {
        size_t kvOff = ((size_t(b) * S + t) * Hkv + hkv) * Dh + d;
        float kv = __bfloat162float(k[kvOff]);
        float score = blockReduceSumVar(qv * kv, smem);
        float mNew = fmaxf(mMax, score);
        lSum = lSum * expf(mMax - mNew) + expf(score - mNew);
        mMax = mNew;
    }
    float lse = mMax + logf(fmaxf(lSum, 1e-30f));
    if (d == 0) {
        size_t idx = size_t(bs) * Hq + hq;
        tmpLse[idx] = lse;
        tmpD[idx] = D_row;
    }

    // Pass 2: accumulate exact dQ
    float accDQ = 0.0f;
    for (int t = 0; t <= s; ++t) {
        size_t kvOff = ((size_t(b) * S + t) * Hkv + hkv) * Dh + d;
        float kv = __bfloat162float(k[kvOff]);
        float vv = __bfloat162float(v[kvOff]);
        float score = blockReduceSumVar(qv * kv, smem);
        float p = expf(score - lse);
        float dP = blockReduceSumVar(dov * vv, smem);
        float dS = p * (dP - D_row);
        accDQ += scale * dS * kv;
    }
    dQ[qOff] = __float2bfloat16(accDQ);
}

__global__ void gqaBwdKVKernel(const __nv_bfloat16 *__restrict__ q,
                               const __nv_bfloat16 *__restrict__ k,
                               const __nv_bfloat16 *__restrict__ v,
                               const __nv_bfloat16 *__restrict__ dOut,
                               const float *__restrict__ tmpLse,
                               const float *__restrict__ tmpD,
                               __nv_bfloat16 *__restrict__ dK,
                               __nv_bfloat16 *__restrict__ dV,
                               int B, int S, int Hq, int Hkv, int Dh) {
    // Grid: (B * S, Hkv), Block: Dh — zero atomics!
    int bt = blockIdx.x;
    int hkv = blockIdx.y;
    int d = threadIdx.x;
    if (bt >= B * S || hkv >= Hkv || d >= Dh) return;

    int b = bt / S;
    int t = bt % S;
    int kvGroup = Hq / Hkv;
    float scale = rsqrtf(float(Dh));

    size_t kvOff = (size_t(bt) * Hkv + hkv) * Dh + d;
    float kv = __bfloat162float(k[kvOff]);
    float vv = __bfloat162float(v[kvOff]);

    __shared__ float smem[8];
    float accDK = 0.0f;
    float accDV = 0.0f;

    for (int g = 0; g < kvGroup; ++g) {
        int hq = hkv * kvGroup + g;
        for (int s = t; s < S; ++s) {
            size_t bs = size_t(b) * S + s;
            size_t qOff = (bs * Hq + hq) * Dh + d;
            float qv = __bfloat162float(q[qOff]);
            float dov = __bfloat162float(dOut[qOff]);
            float lse = tmpLse[bs * Hq + hq];
            float D_row = tmpD[bs * Hq + hq];

            float score = blockReduceSumVar(qv * kv, smem) * scale;
            float p = expf(score - lse);
            float dP = blockReduceSumVar(dov * vv, smem);
            float dS = p * (dP - D_row);
            accDK += scale * dS * qv;
            accDV += p * dov;
        }
    }
    dK[kvOff] = __float2bfloat16(accDK);
    dV[kvOff] = __float2bfloat16(accDV);
}

void kGqaAttentionBwdBF16(void *stream,
                          const uint16_t *q, const uint16_t *k, const uint16_t *v,
                          const uint16_t *out, const uint16_t *dOut,
                          uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                          float *tmpLse, float *tmpD,
                          int B, int S, int Hq, int Hkv, int Dh) {
    if (B * S <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 gridQ(B * S, Hq);
    gqaBwdDQKernel<<<gridQ, Dh, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(k),
        reinterpret_cast<const __nv_bfloat16 *>(v),
        reinterpret_cast<const __nv_bfloat16 *>(out),
        reinterpret_cast<const __nv_bfloat16 *>(dOut),
        reinterpret_cast<__nv_bfloat16 *>(dQ),
        tmpLse, tmpD, B, S, Hq, Hkv, Dh);

    dim3 gridKV(B * S, Hkv);
    gqaBwdKVKernel<<<gridKV, Dh, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(k),
        reinterpret_cast<const __nv_bfloat16 *>(v),
        reinterpret_cast<const __nv_bfloat16 *>(dOut),
        tmpLse, tmpD,
        reinterpret_cast<__nv_bfloat16 *>(dK),
        reinterpret_cast<__nv_bfloat16 *>(dV),
        B, S, Hq, Hkv, Dh);
}

// ── Exact Fused QK-Norm + Half-Split FP32 RoPE Backward ───────────────────────

__global__ void qkNormRopeBwdKernel(const __nv_bfloat16 *__restrict__ qPre,
                                    const __nv_bfloat16 *__restrict__ kPre,
                                    const __nv_bfloat16 *__restrict__ qNormW,
                                    const __nv_bfloat16 *__restrict__ kNormW,
                                    __nv_bfloat16 *__restrict__ dQ,
                                    __nv_bfloat16 *__restrict__ dK,
                                    const int32_t *__restrict__ posIds,
                                    int posOffset,
                                    int B, int S, int Hq, int Hkv, int Dh,
                                    float eps, float ropeTheta) {
    // Grid: (B * S, Hq + Hkv), Block: Dh
    int bs = blockIdx.x;
    int hIdx = blockIdx.y;
    int tid = threadIdx.x;
    if (bs >= B * S || tid >= Dh) return;

    int s = bs % S;
    int pos = posIds ? posIds[bs] : (posOffset + s);

    bool isQ = (hIdx < Hq);
    int h = isQ ? hIdx : (hIdx - Hq);
    int nH = isQ ? Hq : Hkv;
    size_t off = (size_t(bs) * nH + h) * Dh;
    const __nv_bfloat16 *xVec = (isQ ? qPre : kPre) + off;
    __nv_bfloat16 *dVec = (isQ ? dQ : dK) + off;
    const __nv_bfloat16 *nw = isQ ? qNormW : kNormW;

    // 1. Inverse half-split RoPE: R(theta)^T = R(-theta)
    __shared__ float dyBuf[256];
    __shared__ float duBuf[256];
    dyBuf[tid] = __bfloat162float(dVec[tid]);
    __syncthreads();

    int half = Dh >> 1;
    if (tid < half) {
        float invFreq = 1.0f / powf(ropeTheta, (2.0f * float(tid)) / float(Dh));
        float ang = float(pos) * invFreq;
        float c = cosf(ang);
        float sn = sinf(ang);
        float dy1 = dyBuf[tid];
        float dy2 = dyBuf[tid + half];
        duBuf[tid]        = dy1 * c + dy2 * sn;
        duBuf[tid + half] = dy2 * c - dy1 * sn;
    }
    __syncthreads();

    // 2. RMSNorm backward over Dh
    float xv = __bfloat162float(xVec[tid]);
    float wv = nw ? __bfloat162float(nw[tid]) : 1.0f;
    float du = duBuf[tid];

    __shared__ float sm1[8], sm2[8];
    float sumSq = blockReduceSumVar(xv * xv, sm1);
    float sumDot = blockReduceSumVar(du * wv * xv, sm2);
    float inv = rsqrtf(sumSq / float(Dh) + eps);
    float coeff = (sumDot * inv * inv) / float(Dh);

    dVec[tid] = __float2bfloat16(inv * (du * wv - xv * coeff));
}

void kQkNormRopeBwdBF16(void *stream,
                        const uint16_t *qPre, const uint16_t *kPre,
                        const uint16_t *qNormW, const uint16_t *kNormW,
                        uint16_t *dQ, uint16_t *dK,
                        const int32_t *posIds, int posOffset,
                        int B, int S, int Hq, int Hkv, int Dh,
                        float eps, float ropeTheta) {
    if (B * S <= 0) return;
    dim3 grid(B * S, Hq + Hkv);
    qkNormRopeBwdKernel<<<grid, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qPre),
        reinterpret_cast<const __nv_bfloat16 *>(kPre),
        reinterpret_cast<const __nv_bfloat16 *>(qNormW),
        reinterpret_cast<const __nv_bfloat16 *>(kNormW),
        reinterpret_cast<__nv_bfloat16 *>(dQ),
        reinterpret_cast<__nv_bfloat16 *>(dK),
        posIds, posOffset, B, S, Hq, Hkv, Dh, eps, ropeTheta);
}

// ── Exact Inverse Tick-RoPE ───────────────────────────────────────────────────

__global__ void tickRopeBwdKernel(__nv_bfloat16 *__restrict__ dx,
                                  const int32_t *__restrict__ ticks,
                                  int BK, int S, int H, int Dh, float theta) {
    int rowTok = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x;
    int half = Dh >> 1;
    if (rowTok >= BK * S || h >= H || j >= half) return;

    int tk = ticks[rowTok];
    float pos = float((tk < -1 ? -1 : tk) + 1);
    float invFreq = 1.0f / powf(theta, (2.0f * float(j)) / float(Dh));
    float ang = pos * invFreq;
    float c = cosf(ang);
    float sn = sinf(ang);

    __nv_bfloat16 *vec = dx + (size_t(rowTok) * H + h) * Dh;
    float dy1 = __bfloat162float(vec[j]);
    float dy2 = __bfloat162float(vec[j + half]);
    vec[j]        = __float2bfloat16(dy1 * c + dy2 * sn);
    vec[j + half] = __float2bfloat16(dy2 * c - dy1 * sn);
}

void kTickRopeBwdBF16(void *stream, uint16_t *dX, const int32_t *ticks,
                      int BK, int S, int H, int Dh, float theta) {
    if (BK * S <= 0) return;
    dim3 grid(BK * S, H);
    tickRopeBwdKernel<<<grid, Dh / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(dX), ticks, BK, S, H, Dh, theta);
}

// ── Exact Flash-Style Joint StrandLink Cross-Attention Backward ───────────────

__global__ void strandLinkBwdDQKernel(const __nv_bfloat16 *__restrict__ q,
                                      const __nv_bfloat16 *__restrict__ k,
                                      const __nv_bfloat16 *__restrict__ v,
                                      const __nv_bfloat16 *__restrict__ nullK,
                                      const __nv_bfloat16 *__restrict__ out,
                                      const __nv_bfloat16 *__restrict__ dOut,
                                      const int32_t *__restrict__ ticks,
                                      const int32_t *__restrict__ valid,
                                      const float *__restrict__ hearMat,
                                      const float *__restrict__ valScaleMat,
                                      __nv_bfloat16 *__restrict__ dQ,
                                      float *__restrict__ tmpLse,
                                      float *__restrict__ tmpD,
                                      int B_ep, int K, int S, int H, int Dh) {
    // Grid: (B_ep * K * S, H), Block: Dh
    int rowTok = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int BK = B_ep * K;
    if (rowTok >= BK * S || h >= H || d >= Dh) return;

    int r = rowTok / S;
    int s = rowTok % S;
    int ep = r / K;
    int reader = r % K;
    int tq = ticks[rowTok];
    float scale = rsqrtf(float(Dh));

    size_t qOff = (size_t(rowTok) * H + h) * Dh + d;
    float qv = __bfloat162float(q[qOff]) * scale;
    float ov = __bfloat162float(out[qOff]);
    float dov = __bfloat162float(dOut[qOff]);

    __shared__ float smem[8];
    float D_row = blockReduceSumVar(dov * ov, smem);

    // Pass 1: online LSE starting with null slot
    float nk = __bfloat162float(nullK[size_t(h) * Dh + d]);
    float scoreNull = blockReduceSumVar(qv * nk, smem);
    float mMax = scoreNull;
    float lSum = 1.0f;

    for (int off = 1; off < K; ++off) {
        int src = (reader + off) % K;
        if (hearMat && hearMat[reader * K + src] <= 0.0f) continue;
        int srcRow = ep * K + src;
        for (int kp = 0; kp < S; ++kp) {
            size_t kTok = size_t(srcRow) * S + kp;
            if (valid[kTok] == 0) continue;
            int tk = ticks[kTok];
            if (!(tk < tq || (tk == tq && kp <= s))) continue;
            float kv = __bfloat162float(k[(kTok * H + h) * Dh + d]);
            float score = blockReduceSumVar(qv * kv, smem);
            float mNew = fmaxf(mMax, score);
            lSum = lSum * expf(mMax - mNew) + expf(score - mNew);
            mMax = mNew;
        }
    }
    float lse = mMax + logf(fmaxf(lSum, 1e-30f));
    if (d == 0) {
        size_t idx = size_t(rowTok) * H + h;
        tmpLse[idx] = lse;
        tmpD[idx] = D_row;
    }

    // Pass 2: exact dQ (including null-slot score gradient: v_null = 0 -> dS_null = -P_null * D_row!)
    float pNull = expf(scoreNull - lse);
    float accDQ = scale * (-pNull * D_row) * nk;

    for (int off = 1; off < K; ++off) {
        int src = (reader + off) % K;
        if (hearMat && hearMat[reader * K + src] <= 0.0f) continue;
        float vScale = valScaleMat ? valScaleMat[reader * K + src] : 1.0f;
        int srcRow = ep * K + src;
        for (int kp = 0; kp < S; ++kp) {
            size_t kTok = size_t(srcRow) * S + kp;
            if (valid[kTok] == 0) continue;
            int tk = ticks[kTok];
            if (!(tk < tq || (tk == tq && kp <= s))) continue;
            size_t kvOff = (kTok * H + h) * Dh + d;
            float kv = __bfloat162float(k[kvOff]);
            float vv = __bfloat162float(v[kvOff]) * vScale;
            float score = blockReduceSumVar(qv * kv, smem);
            float p = expf(score - lse);
            float dP = blockReduceSumVar(dov * vv, smem);
            float dS = p * (dP - D_row);
            accDQ += scale * dS * kv;
        }
    }
    dQ[qOff] = __float2bfloat16(accDQ);
}

__global__ void strandLinkBwdKVKernel(const __nv_bfloat16 *__restrict__ q,
                                      const __nv_bfloat16 *__restrict__ k,
                                      const __nv_bfloat16 *__restrict__ v,
                                      const __nv_bfloat16 *__restrict__ dOut,
                                      const int32_t *__restrict__ ticks,
                                      const int32_t *__restrict__ valid,
                                      const float *__restrict__ hearMat,
                                      const float *__restrict__ valScaleMat,
                                      const float *__restrict__ tmpLse,
                                      const float *__restrict__ tmpD,
                                      __nv_bfloat16 *__restrict__ dK,
                                      __nv_bfloat16 *__restrict__ dV,
                                      int B_ep, int K, int S, int H, int Dh) {
    // Grid: (B_ep * K * S, H), Block: Dh — zero atomics!
    int kTok = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int BK = B_ep * K;
    if (kTok >= BK * S || h >= H || d >= Dh) return;

    size_t kvOff = (size_t(kTok) * H + h) * Dh + d;
    if (valid[kTok] == 0) {
        dK[kvOff] = __float2bfloat16(0.0f);
        dV[kvOff] = __float2bfloat16(0.0f);
        return;
    }

    int srcRow = kTok / S;
    int kp = kTok % S;
    int ep = srcRow / K;
    int src = srcRow % K;
    int tk = ticks[kTok];
    float scale = rsqrtf(float(Dh));

    float kv = __bfloat162float(k[kvOff]);
    float vv = __bfloat162float(v[kvOff]);

    __shared__ float smem[8];
    float accDK = 0.0f;
    float accDV = 0.0f;

    for (int reader = 0; reader < K; ++reader) {
        if (reader == src) continue;
        if (hearMat && hearMat[reader * K + src] <= 0.0f) continue;
        float vScale = valScaleMat ? valScaleMat[reader * K + src] : 1.0f;
        int readerRow = ep * K + reader;
        float vvScaled = vv * vScale;

        for (int qs = 0; qs < S; ++qs) {
            size_t qTok = size_t(readerRow) * S + qs;
            int tq = ticks[qTok];
            if (!(tk < tq || (tk == tq && kp <= qs))) continue;

            size_t qOff = (qTok * H + h) * Dh + d;
            float qv = __bfloat162float(q[qOff]);
            float dov = __bfloat162float(dOut[qOff]);
            float lse = tmpLse[qTok * H + h];
            float D_row = tmpD[qTok * H + h];

            float score = blockReduceSumVar(qv * kv, smem) * scale;
            float p = expf(score - lse);
            float dP = blockReduceSumVar(dov * vvScaled, smem);
            float dS = p * (dP - D_row);
            accDK += scale * dS * qv;
            accDV += p * vScale * dov;
        }
    }
    dK[kvOff] = __float2bfloat16(accDK);
    dV[kvOff] = __float2bfloat16(accDV);
}

void kStrandLinkAttendBwdBF16(void *stream,
                              const uint16_t *q, const uint16_t *k, const uint16_t *v,
                              const uint16_t *nullK,
                              const uint16_t *out, const uint16_t *dOut,
                              const int32_t *ticks, const int32_t *valid,
                              const float *hearMat, const float *valScaleMat,
                              uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                              float *tmpLse, float *tmpD,
                              int B_ep, int K, int S, int H, int Dh) {
    int BK = B_ep * K;
    if (BK * S <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid(BK * S, H);
    strandLinkBwdDQKernel<<<grid, Dh, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(k),
        reinterpret_cast<const __nv_bfloat16 *>(v),
        reinterpret_cast<const __nv_bfloat16 *>(nullK),
        reinterpret_cast<const __nv_bfloat16 *>(out),
        reinterpret_cast<const __nv_bfloat16 *>(dOut),
        ticks, valid, hearMat, valScaleMat,
        reinterpret_cast<__nv_bfloat16 *>(dQ),
        tmpLse, tmpD, B_ep, K, S, H, Dh);

    strandLinkBwdKVKernel<<<grid, Dh, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(k),
        reinterpret_cast<const __nv_bfloat16 *>(v),
        reinterpret_cast<const __nv_bfloat16 *>(dOut),
        ticks, valid, hearMat, valScaleMat,
        tmpLse, tmpD,
        reinterpret_cast<__nv_bfloat16 *>(dK),
        reinterpret_cast<__nv_bfloat16 *>(dV),
        B_ep, K, S, H, Dh);
}

// ── Exact StrandLink Per-Token Value Gate Backward ────────────────────────────

__global__ void linkGateValuesBwdKernel(const __nv_bfloat16 *__restrict__ x,
                                        const __nv_bfloat16 *__restrict__ gateW,
                                        const __nv_bfloat16 *__restrict__ gateB,
                                        const __nv_bfloat16 *__restrict__ vPre,
                                        const __nv_bfloat16 *__restrict__ dV,
                                        __nv_bfloat16 *__restrict__ dVPre,
                                        float *__restrict__ dStateF32,
                                        int N_rows, int D, int innerDim, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16 *xr = x + size_t(row) * D;
    const __nv_bfloat16 *vr = vPre + size_t(row) * innerDim;
    const __nv_bfloat16 *dvr = dV + size_t(row) * innerDim;
    __nv_bfloat16 *dvpr = dVPre + size_t(row) * innerDim;

    float sq = 0.0f, dotW = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = __bfloat162float(xr[d]);
        sq += xv * xv;
        dotW += xv * __bfloat162float(gateW[d]);
    }
    __shared__ float sm1[8], sm2[8], sm3[8];
    float sumSq = blockReduceSum256Bwd(sq, sm1);
    float sumDot = blockReduceSum256Bwd(dotW, sm2);
    float inv = rsqrtf(sumSq / float(D) + eps);
    float logit = sumDot * inv + __bfloat162float(gateB[0]);
    float g = 1.0f / (1.0f + expf(-logit));

    float locDG = 0.0f;
    for (int j = threadIdx.x; j < innerDim; j += blockDim.x) {
        float dv = __bfloat162float(dvr[j]);
        float vp = __bfloat162float(vr[j]);
        dvpr[j] = __float2bfloat16(dv * g);
        locDG += dv * vp;
    }
    float dG = blockReduceSum256Bwd(locDG, sm3);
    float dLogit = dG * g * (1.0f - g);

    if (dStateF32) {
        float *dsr = dStateF32 + size_t(row) * D;
        float coeff = (sumDot * inv * inv) / float(D);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float xv = __bfloat162float(xr[d]);
            float wv = __bfloat162float(gateW[d]);
            dsr[d] += dLogit * inv * (wv - xv * coeff);
        }
    }
}

void kLinkGateValuesBwdBF16(void *stream,
                            const uint16_t *state, const uint16_t *gateW, const uint16_t *gateB,
                            const uint16_t *vPre, const uint16_t *dV,
                            uint16_t *dVPre, float *dStateF32,
                            int BK, int S, int D, int innerDim, float eps) {
    int N_rows = BK * S;
    if (N_rows <= 0) return;
    linkGateValuesBwdKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(state),
        reinterpret_cast<const __nv_bfloat16 *>(gateW),
        reinterpret_cast<const __nv_bfloat16 *>(gateB),
        reinterpret_cast<const __nv_bfloat16 *>(vPre),
        reinterpret_cast<const __nv_bfloat16 *>(dV),
        reinterpret_cast<__nv_bfloat16 *>(dVPre),
        dStateF32, N_rows, D, innerDim, eps);
}

// ── Exact StrandMerge Pack + Unweighted RMSNorm Backward ──────────────────────

__global__ void mergePackNormBwdKernel(const __nv_bfloat16 *__restrict__ hSum,
                                       const __nv_bfloat16 *__restrict__ dZ,
                                       float *__restrict__ dHSumF32,
                                       int B_ep, int K, int S, int D, float eps) {
    int bs = blockIdx.x;
    if (bs >= B_ep * S) return;
    int b = bs / S;
    int s = bs % S;
    int totalD = K * D;
    const __nv_bfloat16 *dzRow = dZ + size_t(bs) * totalD;

    float sq = 0.0f, dot = 0.0f;
    for (int idx = threadIdx.x; idx < totalD; idx += blockDim.x) {
        int k = idx / D;
        int d = idx % D;
        float x = __bfloat162float(hSum[((size_t(b) * K + k) * S + s) * D + d]);
        float dz = __bfloat162float(dzRow[idx]);
        sq += x * x;
        dot += dz * x;
    }
    __shared__ float sm1[8], sm2[8];
    float sumSq = blockReduceSum256Bwd(sq, sm1);
    float sumDot = blockReduceSum256Bwd(dot, sm2);
    float inv = rsqrtf(sumSq / float(totalD) + eps);
    float coeff = (sumDot * inv * inv) / float(totalD);

    for (int idx = threadIdx.x; idx < totalD; idx += blockDim.x) {
        int k = idx / D;
        int d = idx % D;
        size_t hOff = ((size_t(b) * K + k) * S + s) * D + d;
        float x = __bfloat162float(hSum[hOff]);
        float dz = __bfloat162float(dzRow[idx]);
        dHSumF32[hOff] += inv * (dz - x * coeff);
    }
}

void kMergePackNormBwdBF16(void *stream, const uint16_t *hSum, const uint16_t *dZ,
                           float *dHSumF32, int B_ep, int K, int S, int D, float eps) {
    if (B_ep * S <= 0) return;
    mergePackNormBwdKernel<<<B_ep * S, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hSum),
        reinterpret_cast<const __nv_bfloat16 *>(dZ),
        dHSumF32, B_ep, K, S, D, eps);
}

// ── Exact Toroid v2 RMS-Scale-Match Re-Entry Backward ─────────────────────────

__global__ void rmsScaleMatchV2BwdKernel(const __nv_bfloat16 *__restrict__ src,
                                         const __nv_bfloat16 *__restrict__ ref,
                                         const __nv_bfloat16 *__restrict__ bridgeW,
                                         const float *__restrict__ dOutF32,
                                         float *__restrict__ dSrcF32,
                                         float *__restrict__ dBridgeWF32,
                                         float *__restrict__ dPassEmbedKF32,
                                         float *__restrict__ dPhaseVecF32,
                                         int B_ep, int K, int S, int D, float eps) {
    int row = blockIdx.x;
    int totalRows = B_ep * K * S;
    if (row >= totalRows) return;
    int r = row / S;
    int k = r % K;

    const __nv_bfloat16 *sr = src + size_t(row) * D;
    const __nv_bfloat16 *rr = ref ? (ref + size_t(row) * D) : nullptr;
    const float *dr = dOutF32 + size_t(row) * D;

    float sqS = 0.0f, sqR = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vs = __bfloat162float(sr[d]);
        float wv = bridgeW ? __bfloat162float(bridgeW[d]) : 1.0f;
        float dv = dr[d];
        sqS += vs * vs;
        dot += dv * wv * vs;
        if (rr) {
            float vr = __bfloat162float(rr[d]);
            sqR += vr * vr;
        }
    }
    __shared__ float sm1[8], sm2[8], sm3[8];
    float sumS = blockReduceSum256Bwd(sqS, sm1);
    float sumDot = blockReduceSum256Bwd(dot, sm2);
    float invS = rsqrtf(sumS / float(D) + eps);
    float rmsR = 1.0f;
    if (rr) {
        float sumR = blockReduceSum256Bwd(sqR, sm3);
        rmsR = sqrtf(sumR / float(D) + eps);
    }
    float gain = invS * rmsR;
    float coeff = (sumDot * invS * invS) / float(D);

    float *dsr = dSrcF32 ? (dSrcF32 + size_t(row) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vs = __bfloat162float(sr[d]);
        float wv = bridgeW ? __bfloat162float(bridgeW[d]) : 1.0f;
        float dv = dr[d];
        if (dsr) {
            dsr[d] += gain * (dv * wv - vs * coeff);
        }
        if (dBridgeWF32) {
            atomicAdd(&dBridgeWF32[d], dv * vs * gain);
        }
        if (dPassEmbedKF32) {
            atomicAdd(&dPassEmbedKF32[size_t(k) * D + d], dv * rmsR);
        }
        if (dPhaseVecF32) {
            atomicAdd(&dPhaseVecF32[d], dv * rmsR);
        }
    }
}

void kRmsScaleMatchV2BwdBF16(void *stream,
                             const uint16_t *src, const uint16_t *ref,
                             const uint16_t *bridgeW, const float *dOutF32,
                             float *dSrcF32, float *dBridgeWF32,
                             float *dPassEmbedKF32, float *dPhaseVecF32,
                             int B_ep, int K, int S, int D, float eps) {
    int totalRows = B_ep * K * S;
    if (totalRows <= 0) return;
    rmsScaleMatchV2BwdKernel<<<totalRows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src),
        reinterpret_cast<const __nv_bfloat16 *>(ref),
        reinterpret_cast<const __nv_bfloat16 *>(bridgeW),
        dOutF32, dSrcF32, dBridgeWF32, dPassEmbedKF32, dPhaseVecF32,
        B_ep, K, S, D, eps);
}

// ── Exact Contractive Leaky-Integrator Blend Backward ─────────────────────────

__global__ void leakyBlendBwdKernel(const __nv_bfloat16 *__restrict__ hPrev,
                                    const __nv_bfloat16 *__restrict__ target,
                                    const float *__restrict__ dHOutF32,
                                    const float *__restrict__ alphaK,
                                    float *__restrict__ dHPrevF32,
                                    __nv_bfloat16 *__restrict__ dTargetBF16,
                                    float *__restrict__ dAlphaKF32,
                                    int B_ep, int K, int S, int D) {
    int row = blockIdx.x;
    int totalRows = B_ep * K * S;
    if (row >= totalRows) return;
    int r = row / S;
    int k = r % K;
    float a = alphaK[k];
    float oneMinusA = 1.0f - a;

    const __nv_bfloat16 *hpR = hPrev + size_t(row) * D;
    const __nv_bfloat16 *tgR = target + size_t(row) * D;
    const float *dyR = dHOutF32 + size_t(row) * D;
    float *dhpR = dHPrevF32 ? (dHPrevF32 + size_t(row) * D) : nullptr;
    __nv_bfloat16 *dtgR = dTargetBF16 ? (dTargetBF16 + size_t(row) * D) : nullptr;

    float locDA = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dy = dyR[d];
        float hp = __bfloat162float(hpR[d]);
        float tg = __bfloat162float(tgR[d]);
        if (dhpR) dhpR[d] += oneMinusA * dy;
        if (dtgR) dtgR[d] = __float2bfloat16(a * dy);
        locDA += dy * (tg - hp);
    }
    __shared__ float sm[8];
    float sumDA = blockReduceSum256Bwd(locDA, sm);
    if (threadIdx.x == 0 && dAlphaKF32) {
        atomicAdd(&dAlphaKF32[k], sumDA);
    }
}

void kLeakyBlendBwdBF16(void *stream,
                        const uint16_t *hPrev, const uint16_t *target,
                        const float *dHOutF32, const float *alphaK_F32,
                        float *dHPrevF32, uint16_t *dTargetBF16, float *dAlphaKF32,
                        int B_ep, int K, int S, int D) {
    int totalRows = B_ep * K * S;
    if (totalRows <= 0) return;
    leakyBlendBwdKernel<<<totalRows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hPrev),
        reinterpret_cast<const __nv_bfloat16 *>(target),
        dHOutF32, alphaK_F32, dHPrevF32,
        reinterpret_cast<__nv_bfloat16 *>(dTargetBF16),
        dAlphaKF32, B_ep, K, S, D);
}

// ── StrandCombine FP32 Backward Helpers ───────────────────────────────────────

__global__ void strandCombineBwdInputF32Kernel(const float *__restrict__ w,
                                               const float *__restrict__ dMergedF32,
                                               float *__restrict__ dStrandsF32,
                                               int B_ep, int K, int S, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B_ep) * K * S * D;
    if (idx >= total) return;
    int d = int(idx % D);
    size_t tok = idx / D;
    int s = int(tok % S);
    int r = int(tok / S);
    int b = r / K;
    int k = r % K;
    float wk = w[(size_t(b) * S + s) * K + k];
    dStrandsF32[idx] += wk * dMergedF32[(size_t(b) * S + s) * D + d];
}

void kStrandCombineBwdInputF32(void *stream, const float *w, const float *dMergedF32,
                               float *dStrandsF32, int B_ep, int K, int S, int D) {
    size_t total = size_t(B_ep) * K * S * D;
    if (total == 0) return;
    strandCombineBwdInputF32Kernel<<<int((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w, dMergedF32, dStrandsF32, B_ep, K, S, D);
}

__global__ void strandCombineBwdWF32Kernel(const float *__restrict__ dOutF32,
                                           const __nv_bfloat16 *__restrict__ t,
                                           float *__restrict__ dW,
                                           int B_ep, int K, int S, int D) {
    int bsk = blockIdx.x;
    if (bsk >= B_ep * S * K) return;
    int k = bsk % K;
    int bs = bsk / K;
    int b = bs / S;
    int s = bs % S;
    const float *doRow = dOutF32 + size_t(bs) * D;
    const __nv_bfloat16 *tRow = t + ((size_t(b) * K + k) * S + s) * D;
    float loc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        loc += doRow[d] * __bfloat162float(tRow[d]);
    }
    __shared__ float smem[8];
    float sum = blockReduceSum256Bwd(loc, smem);
    if (threadIdx.x == 0) dW[bsk] += sum;
}

void kStrandCombineBwdWF32(void *stream, const float *dOutF32, const uint16_t *t,
                           float *dW, int B_ep, int K, int S, int D) {
    if (B_ep * S * K <= 0) return;
    strandCombineBwdWF32Kernel<<<B_ep * S * K, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dOutF32, reinterpret_cast<const __nv_bfloat16 *>(t), dW, B_ep, K, S, D);
}

// ── From-Scratch Native Toroid Pretraining Backward Kernels ───────────────────

template <int TILE_K, int E>
__global__ void flashGqaBwdDQKernel(const __nv_bfloat16 *__restrict__ q,
                                    const __nv_bfloat16 *__restrict__ k,
                                    const __nv_bfloat16 *__restrict__ v,
                                    const __nv_bfloat16 *__restrict__ out,
                                    const __nv_bfloat16 *__restrict__ dOut,
                                    const float *__restrict__ lseIn,
                                    __nv_bfloat16 *__restrict__ dQ,
                                    float *__restrict__ tmpD,
                                    int B, int S, int Hq, int Hkv) {
    constexpr int Dh = 32 * E;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int qBlockStart = blockIdx.x * 4;
    int qPos = qBlockStart + wid;
    int bh = blockIdx.y;
    int b = bh / Hq;
    int hq = bh % Hq;
    int hkv = hq / (Hq / Hkv);
    bool validQ = (qPos < S);

    float scale = rsqrtf(float(Dh));
    float qReg[E], doReg[E], dqAcc[E];
    float dRowLoc = 0.0f;
    float lse = 0.0f;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        dqAcc[e] = 0.0f;
        if (validQ) {
            size_t qOff = ((size_t(b) * S + qPos) * Hq + hq) * Dh + (lane + 32 * e);
            qReg[e] = __bfloat162float(q[qOff]) * scale;
            doReg[e] = __bfloat162float(dOut[qOff]);
            dRowLoc += doReg[e] * __bfloat162float(out[qOff]);
        } else {
            qReg[e] = 0.0f;
            doReg[e] = 0.0f;
        }
    }
    float D_row = warpAllReduceSumBwd(dRowLoc);
    if (validQ) {
        size_t idx = (size_t(b) * S + qPos) * Hq + hq;
        lse = lseIn[idx];
        if (lane == 0) tmpD[idx] = D_row;
    }

    __shared__ __nv_bfloat16 sK[TILE_K][Dh + 8];
    __shared__ __nv_bfloat16 sV[TILE_K][Dh + 8];

    int qBlockMax = min(S - 1, qBlockStart + 3);
    for (int t0 = 0; t0 <= qBlockMax; t0 += TILE_K) {
        for (int idx = tid; idx < TILE_K * Dh; idx += 128) {
            int j = idx / Dh;
            int d = idx % Dh;
            int t = t0 + j;
            if (t < S) {
                size_t kvOff = ((size_t(b) * S + t) * Hkv + hkv) * Dh + d;
                sK[j][d] = k[kvOff];
                sV[j][d] = v[kvOff];
            } else {
                sK[j][d] = __float2bfloat16(0.0f);
                sV[j][d] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        if (validQ) {
            int jEnd = min(TILE_K, qPos - t0 + 1);
            for (int j = 0; j < jEnd; ++j) {
                float dotK = 0.0f, dotV = 0.0f;
                float kvReg[E];
                #pragma unroll
                for (int e = 0; e < E; ++e) {
                    kvReg[e] = __bfloat162float(sK[j][lane + 32 * e]);
                    dotK += qReg[e] * kvReg[e];
                    dotV += doReg[e] * __bfloat162float(sV[j][lane + 32 * e]);
                }
                float score = warpAllReduceSumBwd(dotK);
                float dP = warpAllReduceSumBwd(dotV);
                float p = expf(score - lse);
                float dS = scale * p * (dP - D_row);
                #pragma unroll
                for (int e = 0; e < E; ++e) {
                    dqAcc[e] += dS * kvReg[e];
                }
            }
        }
        __syncthreads();
    }

    if (validQ) {
        size_t qBase = ((size_t(b) * S + qPos) * Hq + hq) * Dh;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            dQ[qBase + (lane + 32 * e)] = __float2bfloat16(dqAcc[e]);
        }
    }
}

template <int TILE_Q, int E>
__global__ void flashGqaBwdKVKernel(const __nv_bfloat16 *__restrict__ q,
                                    const __nv_bfloat16 *__restrict__ k,
                                    const __nv_bfloat16 *__restrict__ v,
                                    const __nv_bfloat16 *__restrict__ dOut,
                                    const float *__restrict__ lseIn,
                                    const float *__restrict__ tmpD,
                                    __nv_bfloat16 *__restrict__ dK,
                                    __nv_bfloat16 *__restrict__ dV,
                                    int B, int S, int Hq, int Hkv) {
    constexpr int Dh = 32 * E;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int kBlockStart = blockIdx.x * 4;
    int kPos = kBlockStart + wid;
    int bhkv = blockIdx.y;
    int b = bhkv / Hkv;
    int hkv = bhkv % Hkv;
    int kvGroup = Hq / Hkv;
    bool validK = (kPos < S);

    float scale = rsqrtf(float(Dh));
    float kReg[E], vReg[E], dkAcc[E], dvAcc[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        dkAcc[e] = 0.0f;
        dvAcc[e] = 0.0f;
        if (validK) {
            size_t kvOff = ((size_t(b) * S + kPos) * Hkv + hkv) * Dh + (lane + 32 * e);
            kReg[e] = __bfloat162float(k[kvOff]) * scale;
            vReg[e] = __bfloat162float(v[kvOff]);
        } else {
            kReg[e] = 0.0f;
            vReg[e] = 0.0f;
        }
    }

    __shared__ __nv_bfloat16 sQ[TILE_Q][Dh + 8];
    __shared__ __nv_bfloat16 sDO[TILE_Q][Dh + 8];
    __shared__ float sLse[TILE_Q];
    __shared__ float sDRow[TILE_Q];

    for (int g = 0; g < kvGroup; ++g) {
        int hq = hkv * kvGroup + g;
        for (int q0 = kBlockStart; q0 < S; q0 += TILE_Q) {
            for (int idx = tid; idx < TILE_Q * Dh; idx += 128) {
                int j = idx / Dh;
                int d = idx % Dh;
                int qPos = q0 + j;
                if (qPos < S) {
                    size_t qOff = ((size_t(b) * S + qPos) * Hq + hq) * Dh + d;
                    sQ[j][d] = q[qOff];
                    sDO[j][d] = dOut[qOff];
                } else {
                    sQ[j][d] = __float2bfloat16(0.0f);
                    sDO[j][d] = __float2bfloat16(0.0f);
                }
            }
            if (tid < TILE_Q) {
                int qPos = q0 + tid;
                if (qPos < S) {
                    size_t idx = (size_t(b) * S + qPos) * Hq + hq;
                    sLse[tid] = lseIn[idx];
                    sDRow[tid] = tmpD[idx];
                } else {
                    sLse[tid] = 0.0f;
                    sDRow[tid] = 0.0f;
                }
            }
            __syncthreads();

            if (validK) {
                int jStart = max(0, kPos - q0);
                int jEnd = min(TILE_Q, S - q0);
                for (int j = jStart; j < jEnd; ++j) {
                    float dotK = 0.0f, dotV = 0.0f;
                    float qvReg[E], doReg[E];
                    #pragma unroll
                    for (int e = 0; e < E; ++e) {
                        qvReg[e] = __bfloat162float(sQ[j][lane + 32 * e]);
                        doReg[e] = __bfloat162float(sDO[j][lane + 32 * e]);
                        dotK += qvReg[e] * kReg[e];
                        dotV += doReg[e] * vReg[e];
                    }
                    float score = warpAllReduceSumBwd(dotK);
                    float dP = warpAllReduceSumBwd(dotV);
                    float p = expf(score - sLse[j]);
                    float dS = scale * p * (dP - sDRow[j]);
                    #pragma unroll
                    for (int e = 0; e < E; ++e) {
                        dkAcc[e] += dS * qvReg[e];
                        dvAcc[e] += p * doReg[e];
                    }
                }
            }
            __syncthreads();
        }
    }

    if (validK) {
        size_t kvBase = ((size_t(b) * S + kPos) * Hkv + hkv) * Dh;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            dK[kvBase + (lane + 32 * e)] = __float2bfloat16(dkAcc[e]);
            dV[kvBase + (lane + 32 * e)] = __float2bfloat16(dvAcc[e]);
        }
    }
}

void kFlashGqaBwdBF16(void *stream,
                      const uint16_t *q, const uint16_t *k, const uint16_t *v,
                      const uint16_t *out, const uint16_t *dOut, const float *lseIn,
                      uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                      float *tmpD,
                      int B, int S, int Hq, int Hkv, int Dh) {
    if (B * S <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 gridQ((S + 3) / 4, B * Hq);
    dim3 gridKV((S + 3) / 4, B * Hkv);
    if (Dh == 128) {
        flashGqaBwdDQKernel<16, 4><<<gridQ, 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k),
            reinterpret_cast<const __nv_bfloat16 *>(v),
            reinterpret_cast<const __nv_bfloat16 *>(out),
            reinterpret_cast<const __nv_bfloat16 *>(dOut),
            lseIn, reinterpret_cast<__nv_bfloat16 *>(dQ), tmpD, B, S, Hq, Hkv);
        flashGqaBwdKVKernel<16, 4><<<gridKV, 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k),
            reinterpret_cast<const __nv_bfloat16 *>(v),
            reinterpret_cast<const __nv_bfloat16 *>(dOut),
            lseIn, tmpD,
            reinterpret_cast<__nv_bfloat16 *>(dK),
            reinterpret_cast<__nv_bfloat16 *>(dV), B, S, Hq, Hkv);
    } else if (Dh == 64) {
        flashGqaBwdDQKernel<16, 2><<<gridQ, 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k),
            reinterpret_cast<const __nv_bfloat16 *>(v),
            reinterpret_cast<const __nv_bfloat16 *>(out),
            reinterpret_cast<const __nv_bfloat16 *>(dOut),
            lseIn, reinterpret_cast<__nv_bfloat16 *>(dQ), tmpD, B, S, Hq, Hkv);
        flashGqaBwdKVKernel<16, 2><<<gridKV, 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k),
            reinterpret_cast<const __nv_bfloat16 *>(v),
            reinterpret_cast<const __nv_bfloat16 *>(dOut),
            lseIn, tmpD,
            reinterpret_cast<__nv_bfloat16 *>(dK),
            reinterpret_cast<__nv_bfloat16 *>(dV), B, S, Hq, Hkv);
    } else {
        fprintf(stderr, "[braid-cuda] kFlashGqaBwdBF16 unsupported Dh=%d\n", Dh);
    }
}

__global__ void qkNormRopeBwdFullKernel(const __nv_bfloat16 *__restrict__ qPre,
                                        const __nv_bfloat16 *__restrict__ kPre,
                                        const __nv_bfloat16 *__restrict__ qNormW,
                                        const __nv_bfloat16 *__restrict__ kNormW,
                                        __nv_bfloat16 *__restrict__ dQ,
                                        __nv_bfloat16 *__restrict__ dK,
                                        float *__restrict__ dQNormWF32,
                                        float *__restrict__ dKNormWF32,
                                        const int32_t *__restrict__ posIds,
                                        int posOffset,
                                        int B, int S, int Hq, int Hkv, int Dh,
                                        float eps, float ropeTheta) {
    int hIdx = blockIdx.y;
    int tid = threadIdx.x;
    if (tid >= Dh) return;

    bool isQ = (hIdx < Hq);
    int h = isQ ? hIdx : (hIdx - Hq);
    int nH = isQ ? Hq : Hkv;
    const __nv_bfloat16 *nw = isQ ? qNormW : kNormW;
    float *dnw = isQ ? dQNormWF32 : dKNormWF32;
    float wv = nw ? __bfloat162float(nw[tid]) : 1.0f;

    int half = Dh >> 1;
    float invFreq = (tid < half) ? (1.0f / powf(ropeTheta, (2.0f * float(tid)) / float(Dh))) : 0.0f;

    __shared__ float dyBuf[256];
    __shared__ float duBuf[256];
    __shared__ float sm1[8], sm2[8];
    float locDw = 0.0f;
    const int totalBS = B * S;

    for (int bs = blockIdx.x; bs < totalBS; bs += gridDim.x) {
        int s = bs % S;
        int pos = posIds ? posIds[bs] : (posOffset + s);
        size_t off = (size_t(bs) * nH + h) * Dh;
        const __nv_bfloat16 *xVec = (isQ ? qPre : kPre) + off;
        __nv_bfloat16 *dVec = (isQ ? dQ : dK) + off;

        dyBuf[tid] = __bfloat162float(dVec[tid]);
        __syncthreads();

        if (tid < half) {
            float ang = float(pos) * invFreq;
            float sn, c;
            sincosf(ang, &sn, &c);
            float dy1 = dyBuf[tid];
            float dy2 = dyBuf[tid + half];
            duBuf[tid]        = dy1 * c + dy2 * sn;
            duBuf[tid + half] = dy2 * c - dy1 * sn;
        }
        __syncthreads();

        float xv = __bfloat162float(xVec[tid]);
        float du = duBuf[tid];
        float sumSq = blockReduceSumVar(xv * xv, sm1);
        float sumDot = blockReduceSumVar(du * wv * xv, sm2);
        float inv = rsqrtf(sumSq / float(Dh) + eps);
        float coeff = (sumDot * inv * inv) / float(Dh);

        dVec[tid] = __float2bfloat16(inv * (du * wv - xv * coeff));
        if (dnw) locDw += du * xv * inv;
        __syncthreads();
    }
    if (dnw && locDw != 0.0f) {
        atomicAdd(&dnw[tid], locDw);
    }
}

void kQkNormRopeBwdFullBF16(void *stream,
                            const uint16_t *qPre, const uint16_t *kPre,
                            const uint16_t *qNormW, const uint16_t *kNormW,
                            uint16_t *dQ, uint16_t *dK,
                            float *dQNormWF32, float *dKNormWF32,
                            const int32_t *posIds, int posOffset,
                            int B, int S, int Hq, int Hkv, int Dh,
                            float eps, float ropeTheta) {
    if (B * S <= 0) return;
    int gx = (B * S < 128) ? (B * S) : 128;
    dim3 grid(gx, Hq + Hkv);
    qkNormRopeBwdFullKernel<<<grid, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qPre),
        reinterpret_cast<const __nv_bfloat16 *>(kPre),
        reinterpret_cast<const __nv_bfloat16 *>(qNormW),
        reinterpret_cast<const __nv_bfloat16 *>(kNormW),
        reinterpret_cast<__nv_bfloat16 *>(dQ),
        reinterpret_cast<__nv_bfloat16 *>(dK),
        dQNormWF32, dKNormWF32,
        posIds, posOffset, B, S, Hq, Hkv, Dh, eps, ropeTheta);
}

__global__ void embedLookupBwdF32Kernel(const int32_t *__restrict__ ids,
                                        const float *__restrict__ dOutF32,
                                        float *__restrict__ gEmbedF32,
                                        int N_tok, int D) {
    int tok = blockIdx.x;
    if (tok >= N_tok) return;
    int id = ids[tok];
    if (id < 0) return;
    const float *dr = dOutF32 + size_t(tok) * D;
    float *ge = gEmbedF32 + size_t(id) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&ge[d], dr[d]);
    }
}

void kEmbedLookupBwdF32(void *stream, const int32_t *ids, const float *dOutF32,
                        float *gEmbedF32, int N_tok, int D) {
    if (N_tok <= 0) return;
    embedLookupBwdF32Kernel<<<N_tok, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, dOutF32, gEmbedF32, N_tok, D);
}

__global__ void torusInjectBwdKernel(const __nv_bfloat16 *__restrict__ hPrev,
                                     const __nv_bfloat16 *__restrict__ x0,
                                     const __nv_bfloat16 *__restrict__ betaH,
                                     const __nv_bfloat16 *__restrict__ betaX,
                                     const __nv_bfloat16 *__restrict__ bridgeW,
                                     const float *__restrict__ dOutF32,
                                     float *__restrict__ dHPrevF32,
                                     float *__restrict__ dX0F32,
                                     float *__restrict__ dBetaHF32,
                                     float *__restrict__ dBetaXF32,
                                     float *__restrict__ dBridgeWF32,
                                     float *__restrict__ dPhaseVecF32,
                                     int N_rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16 *hr = hPrev + size_t(row) * D;
    const __nv_bfloat16 *xr = x0 + size_t(row) * D;
    const float *dr = dOutF32 + size_t(row) * D;

    __shared__ float sm1[8], sm2[8], sm3[8];
    float sqH = 0.0f, sqX = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float hv = __bfloat162float(hr[d]);
        float xv = __bfloat162float(xr[d]);
        sqH += hv * hv;
        sqX += xv * xv;
    }
    float rH = rsqrtf(blockReduceSum256Bwd(sqH, sm1) / float(D) + eps);
    float rX = rsqrtf(blockReduceSum256Bwd(sqX, sm2) / float(D) + eps);

    float sqM = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float bh = betaH ? __bfloat162float(betaH[d]) : 0.5f;
        float bx = betaX ? __bfloat162float(betaX[d]) : 0.5f;
        float mv = bh * (__bfloat162float(hr[d]) * rH) + bx * (__bfloat162float(xr[d]) * rX);
        sqM += mv * mv;
    }
    float rM = rsqrtf(blockReduceSum256Bwd(sqM, sm3) / float(D) + eps);

    float dotM = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float bh = betaH ? __bfloat162float(betaH[d]) : 0.5f;
        float bx = betaX ? __bfloat162float(betaX[d]) : 0.5f;
        float wv = bridgeW ? __bfloat162float(bridgeW[d]) : 1.0f;
        float mv = bh * (__bfloat162float(hr[d]) * rH) + bx * (__bfloat162float(xr[d]) * rX);
        float mHat = mv * rM;
        dotM += (dr[d] * wv) * mHat;
    }
    float cM = blockReduceSum256Bwd(dotM, sm1) / float(D);

    float dotH = 0.0f, dotX = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float bh = betaH ? __bfloat162float(betaH[d]) : 0.5f;
        float bx = betaX ? __bfloat162float(betaX[d]) : 0.5f;
        float wv = bridgeW ? __bfloat162float(bridgeW[d]) : 1.0f;
        float hHat = __bfloat162float(hr[d]) * rH;
        float xHat = __bfloat162float(xr[d]) * rX;
        float mHat = (bh * hHat + bx * xHat) * rM;
        float gMHat = dr[d] * wv;
        float gM = rM * (gMHat - cM * mHat);
        dotH += (gM * bh) * hHat;
        dotX += (gM * bx) * xHat;
    }
    float cH = blockReduceSum256Bwd(dotH, sm2) / float(D);
    float cX = blockReduceSum256Bwd(dotX, sm3) / float(D);

    float *dhpR = dHPrevF32 ? (dHPrevF32 + size_t(row) * D) : nullptr;
    float *dx0R = dX0F32 ? (dX0F32 + size_t(row) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float bh = betaH ? __bfloat162float(betaH[d]) : 0.5f;
        float bx = betaX ? __bfloat162float(betaX[d]) : 0.5f;
        float wv = bridgeW ? __bfloat162float(bridgeW[d]) : 1.0f;
        float hHat = __bfloat162float(hr[d]) * rH;
        float xHat = __bfloat162float(xr[d]) * rX;
        float mHat = (bh * hHat + bx * xHat) * rM;
        float dy = dr[d];
        float gMHat = dy * wv;
        float gM = rM * (gMHat - cM * mHat);
        if (dhpR) dhpR[d] += rH * (gM * bh - cH * hHat);
        if (dx0R) dx0R[d] += rX * (gM * bx - cX * xHat);
        if (dBetaHF32) atomicAdd(&dBetaHF32[d], gM * hHat);
        if (dBetaXF32) atomicAdd(&dBetaXF32[d], gM * xHat);
        if (dBridgeWF32) atomicAdd(&dBridgeWF32[d], dy * mHat);
        if (dPhaseVecF32) atomicAdd(&dPhaseVecF32[d], dy);
    }
}

void kTorusInjectBwdBF16(void *stream,
                         const uint16_t *hPrev, const uint16_t *x0,
                         const uint16_t *betaH, const uint16_t *betaX,
                         const uint16_t *bridgeW, const float *dOutF32,
                         float *dHPrevF32, float *dX0F32,
                         float *dBetaHF32, float *dBetaXF32,
                         float *dBridgeWF32, float *dPhaseVecF32,
                         int N_rows, int D, float eps) {
    if (N_rows <= 0) return;
    torusInjectBwdKernel<<<N_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hPrev),
        reinterpret_cast<const __nv_bfloat16 *>(x0),
        reinterpret_cast<const __nv_bfloat16 *>(betaH),
        reinterpret_cast<const __nv_bfloat16 *>(betaX),
        reinterpret_cast<const __nv_bfloat16 *>(bridgeW),
        dOutF32, dHPrevF32, dX0F32, dBetaHF32, dBetaXF32, dBridgeWF32, dPhaseVecF32,
        N_rows, D, eps);
}

// Per-channel leaky blend backward: 1 block per channel d (zero atomics!)
__global__ void leakyBlendPerChanBwdKernel(const __nv_bfloat16 *__restrict__ hPrev,
                                           const __nv_bfloat16 *__restrict__ target,
                                           const float *__restrict__ dHOutF32,
                                           const float *__restrict__ alphaD,
                                           float *__restrict__ dHPrevF32,
                                           __nv_bfloat16 *__restrict__ dTargetBF16,
                                           float *__restrict__ dAlphaDF32,
                                           int N_rows, int D) {
    int d = blockIdx.x;
    if (d >= D) return;
    float a = alphaD[d];
    float oneMinusA = 1.0f - a;
    float locDA = 0.0f;
    for (int row = threadIdx.x; row < N_rows; row += blockDim.x) {
        size_t idx = size_t(row) * D + d;
        float dy = dHOutF32[idx];
        float hp = __bfloat162float(hPrev[idx]);
        float tg = __bfloat162float(target[idx]);
        if (dHPrevF32) dHPrevF32[idx] += oneMinusA * dy;
        if (dTargetBF16) dTargetBF16[idx] = __float2bfloat16(a * dy);
        locDA += dy * (tg - hp);
    }
    __shared__ float sm[8];
    float sumDA = blockReduceSum256Bwd(locDA, sm);
    if (threadIdx.x == 0 && dAlphaDF32) {
        dAlphaDF32[d] += sumDA;
    }
}

void kLeakyBlendPerChanBwdBF16(void *stream,
                               const uint16_t *hPrev, const uint16_t *target,
                               const float *dHOutF32, const float *alphaD_F32,
                               float *dHPrevF32, uint16_t *dTargetBF16, float *dAlphaDF32,
                               int N_rows, int D) {
    if (N_rows <= 0 || D <= 0) return;
    leakyBlendPerChanBwdKernel<<<D, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hPrev),
        reinterpret_cast<const __nv_bfloat16 *>(target),
        dHOutF32, alphaD_F32, dHPrevF32,
        reinterpret_cast<__nv_bfloat16 *>(dTargetBF16),
        dAlphaDF32, N_rows, D);
}

// ── Zero-Sync GPU-Side Toroid v2 Phase/Gate Backward ──────────────────────────

__global__ void natPhaseGateBwdKernel(const float *__restrict__ dAlphaF32,
                                      const float *__restrict__ alphaF32,
                                      const float *__restrict__ sigF32,
                                      float *__restrict__ dGateBaseGradF32,
                                      float *__restrict__ dGatePhaseGradF32,
                                      int D, int phaseDim, float tPhase) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float kPi = 3.14159265358979323846f;
    float dLogit = dAlphaF32[d] * alphaF32[d] * (1.0f - sigF32[d]);
    dGateBaseGradF32[d] += dLogit;
    float *gRow = dGatePhaseGradF32 + size_t(d) * phaseDim;
    int halfP = phaseDim >> 1;
    for (int m = 0; m < halfP; ++m) {
        float ang = kPi * float(m + 1) * tPhase;
        float s, c;
        sincosf(ang, &s, &c);
        gRow[2 * m]     += dLogit * s;
        gRow[2 * m + 1] += dLogit * c;
    }
}

void kNatPhaseGateBwdF32(void *stream,
                         const float *dAlphaF32, const float *alphaF32, const float *sigF32,
                         float *dGateBaseGradF32, float *dGatePhaseGradF32,
                         int D, int phaseDim, float tPhase) {
    if (D <= 0) return;
    int blocks = (D + 255) / 256;
    natPhaseGateBwdKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dAlphaF32, alphaF32, sigF32, dGateBaseGradF32, dGatePhaseGradF32, D, phaseDim, tPhase);
}

__global__ void natPhaseProjBwdKernel(const float *__restrict__ dPhaseVecF32,
                                      float *__restrict__ dPhaseProjGradF32,
                                      int D, int phaseDim, float tPhase) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float kPi = 3.14159265358979323846f;
    float dv = dPhaseVecF32[d];
    float *pRow = dPhaseProjGradF32 + size_t(d) * phaseDim;
    int halfP = phaseDim >> 1;
    for (int m = 0; m < halfP; ++m) {
        float ang = kPi * float(m + 1) * tPhase;
        float s, c;
        sincosf(ang, &s, &c);
        pRow[2 * m]     += dv * s;
        pRow[2 * m + 1] += dv * c;
    }
}

void kNatPhaseProjBwdF32(void *stream,
                         const float *dPhaseVecF32, float *dPhaseProjGradF32,
                         int D, int phaseDim, float tPhase) {
    if (D <= 0) return;
    int blocks = (D + 255) / 256;
    natPhaseProjBwdKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        dPhaseVecF32, dPhaseProjGradF32, D, phaseDim, tPhase);
}

// ── Native CUDA Muon Optimizer Kernels (Nesterov + BF16 Newton-Schulz) ────────

__global__ void muonMomentumNormKernel(const float *__restrict__ gradF32,
                                       float *__restrict__ mStateF32,
                                       float *__restrict__ uOutF32,
                                       float *__restrict__ normSqOutF32,
                                       int N, float mu, float gradScale) {
    float locSq = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float g = gradF32[i] * gradScale;
        float m = mu * mStateF32[i] + g;
        mStateF32[i] = m;
        float u = g + mu * m; // Nesterov momentum
        uOutF32[i] = u;
        locSq += u * u;
    }
    __shared__ float sm[8];
    float sum = blockReduceSum256Bwd(locSq, sm);
    if (threadIdx.x == 0) atomicAdd(normSqOutF32, sum);
}

void kMuonMomentumNormF32(void *stream, const float *gradF32, float *mStateF32,
                          float *uOutF32, float *normSqOutF32,
                          int N, float mu, float gradScale) {
    if (N <= 0) return;
    int blocks = min(1024, (N + 255) / 256);
    muonMomentumNormKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gradF32, mStateF32, uOutF32, normSqOutF32, N, mu, gradScale);
}

__global__ void muonNormalizeToBF16Kernel(const float *__restrict__ uF32,
                                          const float *__restrict__ normSqF32,
                                          __nv_bfloat16 *__restrict__ xOutBF16,
                                          int rows, int cols, int transpose) {
    int total = rows * cols;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float invN = rsqrtf(normSqF32[0] + 1e-14f);
    float val = uF32[idx] * invN;
    if (transpose) {
        int r = idx / cols;
        int c = idx - r * cols;
        xOutBF16[size_t(c) * rows + r] = __float2bfloat16(val);
    } else {
        xOutBF16[idx] = __float2bfloat16(val);
    }
}

void kMuonNormalizeToBF16(void *stream, const float *uF32, const float *normSqF32,
                          uint16_t *xOutBF16, int rows, int cols, bool transpose) {
    int total = rows * cols;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    muonNormalizeToBF16Kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        uF32, normSqF32, reinterpret_cast<__nv_bfloat16 *>(xOutBF16),
        rows, cols, transpose ? 1 : 0);
}

__global__ void muonPolyBKernel(const __nv_bfloat16 *__restrict__ A,
                                const __nv_bfloat16 *__restrict__ A2,
                                __nv_bfloat16 *__restrict__ B,
                                int N, float coeffB, float coeffC) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = coeffB * __bfloat162float(A[idx]) + coeffC * __bfloat162float(A2[idx]);
    B[idx] = __float2bfloat16(v);
}

void kMuonPolyB_BF16(void *stream, const uint16_t *A, const uint16_t *A2,
                     uint16_t *B, int N, float coeffB, float coeffC) {
    if (N <= 0) return;
    int blocks = (N + 255) / 256;
    muonPolyBKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(A),
        reinterpret_cast<const __nv_bfloat16 *>(A2),
        reinterpret_cast<__nv_bfloat16 *>(B), N, coeffB, coeffC);
}

__global__ void muonApplyUpdateKernel(float *__restrict__ masterF32,
                                      __nv_bfloat16 *__restrict__ paramBF16,
                                      const __nv_bfloat16 *__restrict__ orthBF16,
                                      int rows, int cols, int transposed,
                                      float lrScaled, float wdDecay) {
    int total = rows * cols;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float o;
    if (transposed) {
        int r = idx / cols;
        int c = idx - r * cols;
        o = __bfloat162float(orthBF16[size_t(c) * rows + r]);
    } else {
        o = __bfloat162float(orthBF16[idx]);
    }
    float w = masterF32[idx] * (1.0f - wdDecay) - lrScaled * o;
    masterF32[idx] = w;
    paramBF16[idx] = __float2bfloat16(w);
}

void kMuonApplyUpdateF32(void *stream, float *masterF32, uint16_t *paramBF16,
                         const uint16_t *orthBF16, int rows, int cols, bool transposed,
                         float lrScaled, float wdDecay) {
    int total = rows * cols;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    muonApplyUpdateKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        masterF32, reinterpret_cast<__nv_bfloat16 *>(paramBF16),
        reinterpret_cast<const __nv_bfloat16 *>(orthBF16),
        rows, cols, transposed ? 1 : 0, lrScaled, wdDecay);
}

// ── Phase-2 Nine Greek Muses Toroid Choir Exact Backward Kernels ──────────────

__global__ void museLinkMixBwdKernel(const __nv_bfloat16 *__restrict__ M,
                                     const __nv_bfloat16 *__restrict__ dC,
                                     const float *__restrict__ jSym,
                                     const float *__restrict__ jAsym,
                                     const float *__restrict__ hearMask,
                                     const float *__restrict__ gateU,
                                     __nv_bfloat16 *__restrict__ dM,
                                     float *__restrict__ dJSym,
                                     float *__restrict__ dJAsym,
                                     float *__restrict__ dGateU,
                                     int B_ep, int K, int S, int R) {
    // 1 block per (b, s); K <= 32, R <= 256
    int bs = blockIdx.x;
    int s = bs % S;
    int b = bs / S;
    if (b >= B_ep) return;

    __shared__ float sm[8];
    __shared__ float sGamma[32];
    __shared__ float sDLogit[32];
    __shared__ float sW[32 * 32];
    __shared__ float sDTanh[32 * 32]; // mask * (1 - tanh^2(J))

    // 1. Precompute W[k, j] and gamma[k] for all k in 0..K-1
    for (int idx = threadIdx.x; idx < K * K; idx += blockDim.x) {
        int k = idx / K;
        int j = idx % K;
        if (k == j) {
            sW[idx] = 0.0f;
            sDTanh[idx] = 0.0f;
        } else {
            float js = 0.5f * (jSym[k * K + j] + jSym[j * K + k]);
            float ja = 0.5f * (jAsym[k * K + j] - jAsym[j * K + k]);
            float th = tanhf(js + ja);
            float hm = hearMask ? hearMask[k * K + j] : 1.0f;
            sW[idx] = hm * th;
            sDTanh[idx] = hm * (1.0f - th * th);
        }
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16 *mK = M + ((size_t(b) * K + k) * S + s) * R;
        const float *uK = gateU + size_t(k) * R;
        float loc = 0.0f;
        for (int r = threadIdx.x; r < R; r += blockDim.x) {
            loc += __bfloat162float(mK[r]) * uK[r];
        }
        float dot = blockReduceSum256Bwd(loc, sm);
        if (threadIdx.x == 0) sGamma[k] = 1.0f / (1.0f + expf(-dot));
        __syncthreads();
    }

    // 2. For each receiver k: compute dGamma[k], dLogit[k], dGateU[k, r], and dJ[k, j]
    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16 *dcK = dC + ((size_t(b) * K + k) * S + s) * R;
        const __nv_bfloat16 *mK = M + ((size_t(b) * K + k) * S + s) * R;
        float gK = sGamma[k];

        float locDG = 0.0f;
        for (int j = 0; j < K; ++j) {
            if (j == k) continue;
            const __nv_bfloat16 *mJ = M + ((size_t(b) * K + j) * S + s) * R;
            float locDot = 0.0f;
            for (int r = threadIdx.x; r < R; r += blockDim.x) {
                locDot += __bfloat162float(dcK[r]) * __bfloat162float(mJ[r]);
            }
            float dotCJ = blockReduceSum256Bwd(locDot, sm);
            if (threadIdx.x == 0) {
                float wKJ = sW[k * K + j];
                locDG += wKJ * dotCJ;
                float dJ = (gK * dotCJ) * sDTanh[k * K + j];
                if (dJSym) {
                    atomicAdd(&dJSym[k * K + j], 0.5f * dJ);
                    atomicAdd(&dJSym[j * K + k], 0.5f * dJ);
                }
                if (dJAsym) {
                    atomicAdd(&dJAsym[k * K + j],  0.5f * dJ);
                    atomicAdd(&dJAsym[j * K + k], -0.5f * dJ);
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) sDLogit[k] = locDG * gK * (1.0f - gK);
        __syncthreads();

        float dlK = sDLogit[k];
        if (dGateU) {
            float *duK = dGateU + size_t(k) * R;
            for (int r = threadIdx.x; r < R; r += blockDim.x) {
                atomicAdd(&duK[r], dlK * __bfloat162float(mK[r]));
            }
        }
    }

    // 3. Compute exact dM[b, j, s, r] = dLogit[j]*u[j,r] + sum_{k!=j} gamma[k]*W[k,j]*dC[b,k,s,r]
    for (int j = 0; j < K; ++j) {
        __nv_bfloat16 *dmJ = dM + ((size_t(b) * K + j) * S + s) * R;
        const float *uJ = gateU + size_t(j) * R;
        float dlJ = sDLogit[j];
        for (int r = threadIdx.x; r < R; r += blockDim.x) {
            float acc = dlJ * uJ[r];
            for (int k = 0; k < K; ++k) {
                if (k == j) continue;
                const __nv_bfloat16 *dcK = dC + ((size_t(b) * K + k) * S + s) * R;
                acc += (sGamma[k] * sW[k * K + j]) * __bfloat162float(dcK[r]);
            }
            dmJ[r] = __float2bfloat16(acc);
        }
    }
}

void kMuseLinkMixBwdBF16(void *stream,
                         const uint16_t *M, const uint16_t *dC,
                         const float *jSym, const float *jAsym,
                         const float *hearMask, const float *gateU,
                         uint16_t *dM, float *dJSym, float *dJAsym, float *dGateU,
                         int B_ep, int K, int S, int R) {
    int total = B_ep * S;
    if (total <= 0 || K <= 0 || K > 32 || R <= 0) return;
    museLinkMixBwdKernel<<<total, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(M),
        reinterpret_cast<const __nv_bfloat16 *>(dC),
        jSym, jAsym, hearMask, gateU,
        reinterpret_cast<__nv_bfloat16 *>(dM),
        dJSym, dJAsym, dGateU, B_ep, K, S, R);
}

__global__ void museMergeBwdKernel(const __nv_bfloat16 *__restrict__ hIn,
                                   const float *__restrict__ gateW,
                                   const float *__restrict__ wOut,
                                   const float *__restrict__ dHOutF32,
                                   const float *__restrict__ dWExtF32,
                                   float *__restrict__ dHInF32,
                                   float *__restrict__ dGateWF32,
                                   int B_ep, int K, int S, int D,
                                   int soloMuse, float temp, float eps) {
    int bs = blockIdx.x;
    int s = bs % S;
    int b = bs / S;
    if (b >= B_ep) return;

    __shared__ float sm[8];
    __shared__ float sW[32];
    __shared__ float sDW[32];
    __shared__ float sDZ[32];

    const float *dho = dHOutF32 + size_t(bs) * D;
    const float *wo = wOut + size_t(bs) * K;
    const float *dwe = dWExtF32 ? (dWExtF32 + size_t(bs) * K) : nullptr;

    // 1. Compute dW[k] = dot(dHOut, hIn[k]) + dWExt[k]
    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16 *hk = hIn + ((size_t(b) * K + k) * S + s) * D;
        float loc = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            loc += dho[d] * __bfloat162float(hk[d]);
        }
        float dot = blockReduceSum256Bwd(loc, sm);
        if (threadIdx.x == 0) {
            sW[k] = wo[k];
            sDW[k] = dot + (dwe ? dwe[k] : 0.0f);
        }
        __syncthreads();
    }

    // 2. Softmax backward -> sDZ[k] (zero if soloMuse >= 0)
    if (threadIdx.x == 0) {
        if (soloMuse >= 0 && soloMuse < K) {
            for (int k = 0; k < K; ++k) sDZ[k] = 0.0f;
        } else {
            float dotW = 0.0f;
            for (int k = 0; k < K; ++k) dotW += sW[k] * sDW[k];
            float invT = 1.0f / fmaxf(1e-4f, temp);
            for (int k = 0; k < K; ++k) sDZ[k] = sW[k] * (sDW[k] - dotW) * invT;
        }
    }
    __syncthreads();

    float invSqrtD = rsqrtf(float(D));
    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16 *hk = hIn + ((size_t(b) * K + k) * S + s) * D;
        const float *gk = gateW + size_t(k) * D;
        float *dhk = dHInF32 + ((size_t(b) * K + k) * S + s) * D;
        float *dgk = dGateWF32 ? (dGateWF32 + size_t(k) * D) : nullptr;
        float wK = sW[k];
        float dzK = sDZ[k];

        if (dzK == 0.0f) {
            if (wK != 0.0f) {
                for (int d = threadIdx.x; d < D; d += blockDim.x) dhk[d] += wK * dho[d];
            }
            continue;
        }

        float locSq = 0.0f, locDot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(hk[d]);
            locSq += v * v;
            locDot += v * gk[d];
        }
        float sumSq = blockReduceSum256Bwd(locSq, sm);
        float sumDot = blockReduceSum256Bwd(locDot, sm);
        float invRms = rsqrtf(sumSq / float(D) + eps);
        float scale = dzK * invSqrtD;
        float cTerm = (scale * sumDot * invRms * invRms) / float(D);

        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(hk[d]);
            float u = v * invRms;
            if (dgk) atomicAdd(&dgk[d], scale * u);
            float dGateH = invRms * (scale * gk[d] - cTerm * v);
            dhk[d] += wK * dho[d] + dGateH;
        }
    }
}

void kMuseMergeBwdBF16(void *stream,
                       const uint16_t *hIn, const float *gateW, const float *wOut,
                       const float *dHOutF32, const float *dWExtF32,
                       float *dHInF32, float *dGateWF32,
                       int B_ep, int K, int S, int D, int soloMuse, float temp, float eps) {
    int total = B_ep * S;
    if (total <= 0 || K <= 0 || K > 32) return;
    museMergeBwdKernel<<<total, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(hIn), gateW, wOut, dHOutF32, dWExtF32,
        dHInF32, dGateWF32, B_ep, K, S, D, soloMuse, temp, eps);
}

// ── cuBLAS BF16 Tensor Core Batched Causal GQA Attention Helpers ───────────────

__global__ void attnPackQkvBshdToBhsdKernel(const __nv_bfloat16 *__restrict__ q,
                                            const __nv_bfloat16 *__restrict__ k,
                                            const __nv_bfloat16 *__restrict__ v,
                                            __nv_bfloat16 *__restrict__ qT,
                                            __nv_bfloat16 *__restrict__ kT,
                                            __nv_bfloat16 *__restrict__ vT,
                                            int B, int S, int Hq, int Hkv, int Dh) {
    int bhs = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int s = bhs % S;
    int bh = bhs / S;
    int h = bh % Hq;
    int b = bh / Hq;
    int kvH = h / (Hq / Hkv);
    size_t dstOff = size_t(bhs) * Dh + d;
    size_t qSrc   = ((size_t(b) * S + s) * Hq + h) * Dh + d;
    size_t kvSrc  = ((size_t(b) * S + s) * Hkv + kvH) * Dh + d;
    qT[dstOff] = q[qSrc];
    kT[dstOff] = k[kvSrc];
    vT[dstOff] = v[kvSrc];
}

void kAttnPackQKV_BSHD_to_BHSD(void *stream,
                               const uint16_t *q, const uint16_t *k, const uint16_t *v,
                               uint16_t *qT, uint16_t *kT, uint16_t *vT,
                               int B, int S, int Hq, int Hkv, int Dh) {
    int blocks = B * Hq * S;
    if (blocks <= 0) return;
    attnPackQkvBshdToBhsdKernel<<<blocks, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(k),
        reinterpret_cast<const __nv_bfloat16 *>(v),
        reinterpret_cast<__nv_bfloat16 *>(qT),
        reinterpret_cast<__nv_bfloat16 *>(kT),
        reinterpret_cast<__nv_bfloat16 *>(vT),
        B, S, Hq, Hkv, Dh);
}

__global__ void attnUnpackOBhsdToBshdKernel(const __nv_bfloat16 *__restrict__ oT,
                                            __nv_bfloat16 *__restrict__ o,
                                            int B, int S, int Hq, int Dh) {
    int bhs = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int s = bhs % S;
    int bh = bhs / S;
    int h = bh % Hq;
    int b = bh / Hq;
    o[((size_t(b) * S + s) * Hq + h) * Dh + d] = oT[size_t(bhs) * Dh + d];
}

void kAttnUnpackO_BHSD_to_BSHD(void *stream,
                               const uint16_t *oT, uint16_t *o,
                               int B, int S, int Hq, int Dh) {
    int blocks = B * Hq * S;
    if (blocks <= 0) return;
    attnUnpackOBhsdToBshdKernel<<<blocks, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(oT),
        reinterpret_cast<__nv_bfloat16 *>(o),
        B, S, Hq, Dh);
}

__global__ void attnCausalSoftmaxFwdKernel(const float *__restrict__ scoresF32,
                                           __nv_bfloat16 *__restrict__ probsBF16,
                                           float *__restrict__ lseOut,
                                           int B, int S, int Hq) {
    int row = blockIdx.x;
    int i = row % S;
    int bh = row / S;
    const float *sRow = scoresF32 + size_t(row) * S;
    __nv_bfloat16 *pRow = probsBF16 + size_t(row) * S;
    __shared__ float sm[8];

    float locMax = -1e30f;
    for (int j = threadIdx.x; j <= i; j += 256) {
        locMax = fmaxf(locMax, sRow[j]);
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) locMax = fmaxf(locMax, __shfl_down_sync(0xFFFFFFFFu, locMax, off));
    if (lane == 0) sm[wid] = locMax;
    __syncthreads();
    float mMax = (threadIdx.x < 8) ? sm[lane] : -1e30f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) mMax = fmaxf(mMax, __shfl_down_sync(0xFFFFFFFFu, mMax, off));
        if (threadIdx.x == 0) sm[0] = mMax;
    }
    __syncthreads();
    mMax = sm[0];
    __syncthreads();

    float locSum = 0.0f;
    for (int j = threadIdx.x; j <= i; j += 256) {
        locSum += expf(sRow[j] - mMax);
    }
    float sumExp = blockReduceSum256Bwd(locSum, sm);
    float invSum = 1.0f / sumExp;

    const __nv_bfloat16 zeroBf = __float2bfloat16(0.0f);
    for (int j = threadIdx.x; j < S; j += 256) {
        pRow[j] = (j <= i) ? __float2bfloat16(expf(sRow[j] - mMax) * invSum) : zeroBf;
    }
    if (threadIdx.x == 0 && lseOut) {
        int h = bh % Hq;
        int b = bh / Hq;
        lseOut[(size_t(b) * S + i) * Hq + h] = mMax + logf(sumExp);
    }
}

void kAttnCausalSoftmaxFwd(void *stream,
                           const float *scoresF32, uint16_t *probsBF16, float *lseOut,
                           int B, int S, int Hq) {
    int blocks = B * Hq * S;
    if (blocks <= 0) return;
    attnCausalSoftmaxFwdKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        scoresF32, reinterpret_cast<__nv_bfloat16 *>(probsBF16), lseOut, B, S, Hq);
}

__global__ void attnBwdPrepDOKernel(const __nv_bfloat16 *__restrict__ oBshd,
                                    const __nv_bfloat16 *__restrict__ dOBshd,
                                    __nv_bfloat16 *__restrict__ dOBhsd,
                                    float *__restrict__ dRowOut,
                                    int B, int S, int Hq, int Dh) {
    int bhs = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int s = bhs % S;
    int bh = bhs / S;
    int h = bh % Hq;
    int b = bh / Hq;
    size_t src = ((size_t(b) * S + s) * Hq + h) * Dh + d;
    __nv_bfloat16 dov = dOBshd[src];
    dOBhsd[size_t(bhs) * Dh + d] = dov;
    float prod = __bfloat162float(oBshd[src]) * __bfloat162float(dov);
    __shared__ float sm[8];
    float dot = blockReduceSumVar(prod, sm);
    if (d == 0) dRowOut[bhs] = dot;
}

void kAttnBwdPrepDO(void *stream,
                    const uint16_t *oBshd, const uint16_t *dOBshd,
                    uint16_t *dOBhsd, float *dRowOut,
                    int B, int S, int Hq, int Dh) {
    int blocks = B * Hq * S;
    if (blocks <= 0) return;
    attnBwdPrepDOKernel<<<blocks, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(oBshd),
        reinterpret_cast<const __nv_bfloat16 *>(dOBshd),
        reinterpret_cast<__nv_bfloat16 *>(dOBhsd),
        dRowOut, B, S, Hq, Dh);
}

__global__ void attnCausalExpFromLseKernel(const float *__restrict__ scoresF32,
                                           const float *__restrict__ lseIn,
                                           __nv_bfloat16 *__restrict__ probsBF16,
                                           int B, int S, int Hq) {
    int row = blockIdx.x;
    int i = row % S;
    int bh = row / S;
    int h = bh % Hq;
    int b = bh / Hq;
    float lse = lseIn[(size_t(b) * S + i) * Hq + h];
    const float *sRow = scoresF32 + size_t(row) * S;
    __nv_bfloat16 *pRow = probsBF16 + size_t(row) * S;
    const __nv_bfloat16 zeroBf = __float2bfloat16(0.0f);
    for (int j = threadIdx.x; j < S; j += 256) {
        pRow[j] = (j <= i) ? __float2bfloat16(expf(sRow[j] - lse)) : zeroBf;
    }
}

void kAttnCausalExpFromLse(void *stream,
                           const float *scoresF32, const float *lseIn, uint16_t *probsBF16,
                           int B, int S, int Hq) {
    int blocks = B * Hq * S;
    if (blocks <= 0) return;
    attnCausalExpFromLseKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        scoresF32, lseIn, reinterpret_cast<__nv_bfloat16 *>(probsBF16), B, S, Hq);
}

__global__ void attnCausalSoftmaxBwdInplaceKernel(__nv_bfloat16 *__restrict__ probsToDS,
                                                  const float *__restrict__ dPF32,
                                                  const float *__restrict__ dRowF32,
                                                  float scale, int S) {
    int row = blockIdx.x;
    int i = row % S;
    __nv_bfloat16 *pRow = probsToDS + size_t(row) * S;
    const float *dpRow = dPF32 + size_t(row) * S;
    float di = dRowF32[row];
    const __nv_bfloat16 zeroBf = __float2bfloat16(0.0f);
    for (int j = threadIdx.x; j < S; j += 256) {
        if (j <= i) {
            float p = __bfloat162float(pRow[j]);
            pRow[j] = __float2bfloat16(p * (dpRow[j] - di) * scale);
        } else {
            pRow[j] = zeroBf;
        }
    }
}

void kAttnCausalSoftmaxBwdInplace(void *stream,
                                  uint16_t *probsToDSBF16, const float *dPF32,
                                  const float *dRowF32, float scale,
                                  int B, int S, int Hq) {
    int blocks = B * Hq * S;
    if (blocks <= 0) return;
    attnCausalSoftmaxBwdInplaceKernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 *>(probsToDSBF16), dPF32, dRowF32, scale, S);
}

__global__ void attnUnpackDKVKernel(const __nv_bfloat16 *__restrict__ dKtExp,
                                    const __nv_bfloat16 *__restrict__ dVtExp,
                                    __nv_bfloat16 *__restrict__ dK,
                                    __nv_bfloat16 *__restrict__ dV,
                                    int B, int S, int Hq, int Hkv, int Dh) {
    int bkvs = blockIdx.x;
    int d = threadIdx.x;
    if (d >= Dh) return;
    int s = bkvs % S;
    int bkv = bkvs / S;
    int kvh = bkv % Hkv;
    int b = bkv / Hkv;
    int group = Hq / Hkv;
    float sumK = 0.0f, sumV = 0.0f;
    for (int g = 0; g < group; ++g) {
        int h = kvh * group + g;
        size_t src = ((size_t(b) * Hq + h) * S + s) * Dh + d;
        sumK += __bfloat162float(dKtExp[src]);
        sumV += __bfloat162float(dVtExp[src]);
    }
    size_t dst = ((size_t(b) * S + s) * Hkv + kvh) * Dh + d;
    dK[dst] = __float2bfloat16(sumK);
    dV[dst] = __float2bfloat16(sumV);
}

void kAttnUnpackDKV_BHSD_to_BSHD(void *stream,
                                 const uint16_t *dKtExp, const uint16_t *dVtExp,
                                 uint16_t *dK, uint16_t *dV,
                                 int B, int S, int Hq, int Hkv, int Dh) {
    int blocks = B * Hkv * S;
    if (blocks <= 0) return;
    attnUnpackDKVKernel<<<blocks, Dh, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(dKtExp),
        reinterpret_cast<const __nv_bfloat16 *>(dVtExp),
        reinterpret_cast<__nv_bfloat16 *>(dK),
        reinterpret_cast<__nv_bfloat16 *>(dV),
        B, S, Hq, Hkv, Dh);
}

} // namespace braid
