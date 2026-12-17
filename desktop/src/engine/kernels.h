#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace braid {

// Pure C++ interface to CUDA/cuBLAS kernels (no CUDA headers needed in Qt/MOC files).
// All BF16 device buffers are typed as uint16_t* (raw 16-bit IEEE bfloat16 representation).

struct GpuContext {
    int deviceId = 0;
    void *stream = nullptr;       // cudaStream_t
    void *cublas = nullptr;       // cublasHandle_t
    std::string deviceName;
    size_t totalMemBytes = 0;
    size_t freeMemBytes = 0;
};

// Device lifecycle & memory helpers
bool gpuInit(GpuContext &ctx, int preferredDevice = -1, std::string *err = nullptr);
void gpuShutdown(GpuContext &ctx);
void gpuQueryMem(GpuContext &ctx);

void *gpuAlloc(size_t bytes);
void gpuFree(void *ptr);
void gpuMemsetZero(void *ptr, size_t bytes, void *stream = nullptr);
void gpuMemcpyH2D(void *dst, const void *src, size_t bytes, void *stream = nullptr);
void gpuMemcpyD2H(void *dst, const void *src, size_t bytes, void *stream = nullptr);
void gpuMemcpyD2D(void *dst, const void *src, size_t bytes, void *stream = nullptr);
void gpuSync(void *stream = nullptr);

// BF16 <-> F32 host conversion helpers
uint16_t floatToBf16(float x);
float bf16ToFloat(uint16_t h);

// ── cuBLAS GEMM helpers (row-major semantics) ─────────────────────────────────
// Linear: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
void gpuLinearBF16(GpuContext &ctx,
                   const uint16_t *A, const uint16_t *B, uint16_t *C,
                   int M, int N, int K,
                   float alpha = 1.0f, float beta = 0.0f);

// Linear with FP32 output (used for LM head & training logits)
void gpuLinearBF16ToF32(GpuContext &ctx,
                        const uint16_t *A, const uint16_t *B, float *C,
                        int M, int N, int K,
                        float alpha = 1.0f, float beta = 0.0f);

// General row-major BF16 GEMM: C[M, N] = alpha * op(A) @ op(B) + beta * C
// transA=false: A is [M, K]; transA=true: A is [K, M]
// transB=false: B is [K, N]; transB=true: B is [N, K]
void gpuGemmBF16(GpuContext &ctx,
                 bool transA, bool transB,
                 const uint16_t *A, const uint16_t *B, uint16_t *C,
                 int M, int N, int K,
                 float alpha = 1.0f, float beta = 0.0f);

// General row-major BF16 inputs -> FP32 output (e.g. grad accumulation dW += dY^T @ X)
void gpuGemmBF16ToF32(GpuContext &ctx,
                      bool transA, bool transB,
                      const uint16_t *A, const uint16_t *B, float *C,
                      int M, int N, int K,
                      float alpha = 1.0f, float beta = 0.0f);

// Strided batched Linear: for b in 0..batchCount-1:
//   C_b[M, N] = alpha * A_b[M, K] @ B_b[N, K]^T + beta * C_b[M, N]
void gpuStridedBatchedLinearBF16(GpuContext &ctx,
                                 const uint16_t *A, long long strideA,
                                 const uint16_t *B, long long strideB,
                                 uint16_t *C, long long strideC,
                                 int M, int N, int K, int batchCount,
                                 float alpha = 1.0f, float beta = 0.0f);

// General row-major strided batched BF16 GEMM: C_b[M, N] = alpha * op(A_b) @ op(B_b) + beta * C_b
void gpuStridedBatchedGemmBF16(GpuContext &ctx,
                               bool transA, bool transB,
                               const uint16_t *A, long long strideA,
                               const uint16_t *B, long long strideB,
                               uint16_t *C, long long strideC,
                               int M, int N, int K, int batchCount,
                               float alpha = 1.0f, float beta = 0.0f);

// General row-major strided batched BF16 -> FP32 GEMM (for per-strand LoRA weight grad accumulation)
void gpuStridedBatchedGemmBF16ToF32(GpuContext &ctx,
                                    bool transA, bool transB,
                                    const uint16_t *A, long long strideA,
                                    const uint16_t *B, long long strideB,
                                    float *C, long long strideC,
                                    int M, int N, int K, int batchCount,
                                    float alpha = 1.0f, float beta = 0.0f);

// ── Core Forward Kernels ──────────────────────────────────────────────────────

void kEmbedLookupBF16(void *stream, const int32_t *ids, const uint16_t *embedTable,
                      uint16_t *out, int N_tokens, int D);

// RMSNorm: out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * (w ? w[d] : 1)
void kRmsNormBF16(void *stream, const uint16_t *x, const uint16_t *w,
                  uint16_t *out, int N_rows, int D, float eps);

// Fused QK-Norm (RMSNorm over Dh=128) + Half-Split FP32 RoPE for Q[B,S,Hq,Dh] & K[B,S,Hkv,Dh]
// If posIds != nullptr (shape [B, S]), uses posIds[b*S + s]; else posOffset + s.
void kQkNormRopeBF16(void *stream,
                     uint16_t *q, uint16_t *k,
                     const uint16_t *qNormW, const uint16_t *kNormW,
                     const int32_t *posIds, int posOffset,
                     int B, int S, int Hq, int Hkv, int Dh,
                     float eps, float ropeTheta);

// Append K[B,S,Hkv,Dh], V[B,S,Hkv,Dh] into cache [B, Hkv, maxSeq, Dh] at [posOffset .. posOffset+S-1]
void kAppendKvCacheBF16(void *stream,
                        const uint16_t *kIn, const uint16_t *vIn,
                        uint16_t *kCache, uint16_t *vCache,
                        int posOffset, int B, int S, int Hkv, int maxSeq, int Dh);

// Causal GQA Attention reading from KV cache [B, Hkv, maxSeq, Dh]
// q: [B, S, Hq, Dh], out: [B, S, Hq, Dh]. Causal bound for query s is key_pos <= posOffset + s.
void kGqaAttentionBF16(void *stream,
                       const uint16_t *q,
                       const uint16_t *kCache, const uint16_t *vCache,
                       uint16_t *out,
                       int B, int S, int posOffset,
                       int Hq, int Hkv, int maxSeq, int Dh);

// SwiGLU activation: out[i] = silu(gate[i]) * up[i]
void kSiluMulBF16(void *stream, const uint16_t *gate, const uint16_t *up,
                  uint16_t *out, int N);

// Elementwise residual operations
void kAddInplaceBF16(void *stream, uint16_t *dst, const uint16_t *src, int N);
void kAddScaledInplaceBF16(void *stream, uint16_t *dst, const uint16_t *src, float scale, int N);
void kAddBroadcastVecBF16(void *stream, uint16_t *dst, const float *vecF32,
                          int N_rows, int D, float scale);

// Add per-strand bias[K, D] to dst[B*K, S, D] (for strand_embed & per-strand affect steering)
// If biasF32 is provided, adds scale * biasF32[k, d]; else uses biasBF16[k, d].
void kAddPerStrandBiasBF16(void *stream, uint16_t *dst,
                           const uint16_t *biasBF16, const float *biasF32,
                           int B_ep, int K, int S, int D, float scale);

// Sum stack of committed blocks + partial: out = sum_{c=0..nC-1} committed[c] + partial
void kSumStackBF16(void *stream, const uint16_t *const *committedHostPtrs, int nCommitted,
                   const uint16_t *partial, uint16_t *out, int N);

// Precompute qw = query * normW and wU = normW[:, None] * U (called once per routing site on load)
void kPrecomputeRouteTermsBF16(void *stream,
                               const uint16_t *query, const uint16_t *normW,
                               const uint16_t *U,
                               uint16_t *qwOut, uint16_t *wUOut,
                               int D, int rank);

// Block AttnRes + 2-step Simplex Energy Routing (exact FP32 simplex math)
// committedHostPtrs: up to 8 device pointers of shape [N_rows, D] BF16
// partial: [N_rows, D] BF16
// out: [N_rows, D] BF16
void kEnergyRouteBF16(void *stream,
                      const uint16_t *const *committedHostPtrs, int nCommitted,
                      const uint16_t *partial,
                      const uint16_t *qw,      // [D]
                      const uint16_t *wU,      // [D, rank]
                      const uint16_t *sigma,   // [rank]
                      uint16_t *out,           // [N_rows, D]
                      int N_rows, int D, int rank, int steps, float eps);

// ── StrandLink Kernels ────────────────────────────────────────────────────────

// Prepare StrandLink key input: kin[r, t, d] = hk[r, t, d] + src_k[r%K, d] + (ticks[r,t] < 0 ? trunk_k[d] : 0)
void kLinkPrepKeyInBF16(void *stream,
                        const uint16_t *hk, const uint16_t *srcK, const uint16_t *trunkK,
                        const int32_t *ticks, uint16_t *kInOut,
                        int BK, int K, int S, int D);

// Compute per-token gate g = sigmoid(dot(rms_unweighted(x), gateW) + gateB) and apply to v[BK, S, H*Dh]
void kLinkGateValuesBF16(void *stream,
                         const uint16_t *x, const uint16_t *gateW, const uint16_t *gateB,
                         uint16_t *v, int BK, int S, int D, int innerDim, float eps);

// Apply Tick-RoPE (theta=10000, pos = max(tick, -1) + 1) to [BK, S, H, Dh] in-place
void kTickRopeBF16(void *stream, uint16_t *x, const int32_t *ticks,
                   int BK, int S, int H, int Dh, float theta);

// Joint Cross-Strand Attention (partners="all") reading from link KV cache [BK, H, maxSeq, Dh]
// q: [BK, S, H, Dh]
// kCache, vCache: [BK, H, maxSeq, Dh]
// ticksAll, validAll: [BK, maxSeq] int32 (0/1 for valid)
// hearMat: optional [K, K] float (1.0=hear, 0.0=mute); nullptr = all hear
// valScaleMat: optional [K, K] float (reader x src value scale, handles value_off & value_mask); nullptr = all 1.0
// out: [BK, S, H, Dh]
// massOut: optional [BK, H, S, K+1] float (indices 0..K-1 = by_source, index K = null mass); nullptr = skip
void kStrandLinkAttendBF16(void *stream,
                           const uint16_t *q,
                           const uint16_t *kCache, const uint16_t *vCache,
                           const uint16_t *nullK,
                           const int32_t *ticksAll, const int32_t *validAll,
                           const float *hearMat, const float *valScaleMat,
                           uint16_t *out, float *massOut,
                           int B_ep, int K, int S, int posOffset, int totalKvLen,
                           int H, int maxSeq, int Dh);

// ── StrandMerge Kernels ───────────────────────────────────────────────────────

// Pack and unweighted-RMSNorm present strands for StrandMerge:
// hSum: [B_ep*K, S, D] -> zOut: [B_ep*S, Kp*D] BF16 (normed over Kp*D with eps=1e-6)
void kMergePackNormBF16(void *stream, const uint16_t *hSum, const int32_t *presentIdx,
                        uint16_t *zOut, int B_ep, int K, int Kp, int S, int D, float eps);

// SiLU in-place
void kSiluInplaceBF16(void *stream, uint16_t *x, int N);

// Softmax + smoothing floor (1-smooth)*softmax(logits) + smooth/Kp, scattered to full [B_ep, S, K] FP32
void kMergeSoftmaxBF16ToF32(void *stream, const uint16_t *logits, const int32_t *presentIdx,
                            float *wOut, int B_ep, int S, int K, int Kp, float smooth);

// Combine tensor t[B_ep*K, S, D] using weights w[B_ep, S, K] -> out[B_ep, S, D]
void kStrandCombineBF16(void *stream, const float *w, const uint16_t *t,
                        uint16_t *out, int B_ep, int K, int S, int D);

// ── Training Kernels (Native CUDA Two-Stage grow_strands) ─────────────────────

// Cross-entropy forward + backward over valid positions (targets[n] == -100 ignored)
// logits: [N, V] F32, targets: [N] I32 -> dLogits: [N, V] BF16 (scaled by 1/validCount),
// lossSumOut[0] += sum(loss), validCountOut[0] += validCount
void kCrossEntropyFwdBwd(void *stream, const float *logits, const int32_t *targets,
                         uint16_t *dLogitsBF16, float *lossSumOut, int32_t *validCountOut,
                         int N, int V);

// RMSNorm backward: computes dX[N, D] BF16 (and optionally accumulates dW[D] F32 if dW != nullptr)
void kRmsNormBwdBF16(void *stream, const uint16_t *x, const uint16_t *w, const uint16_t *dOut,
                     uint16_t *dX, float *dW, int N_rows, int D, float eps);

// SwiGLU backward: given gate, up, dOut -> dGate, dUp
void kSiluMulBwdBF16(void *stream, const uint16_t *gate, const uint16_t *up, const uint16_t *dOut,
                     uint16_t *dGate, uint16_t *dUp, int N);

// SiLU backward in-place: dX = dY * silu'(x)
void kSiluBwdBF16(void *stream, const uint16_t *x, const uint16_t *dY, uint16_t *dX, int N);

// Convert F32 <-> BF16 on GPU
void kF32ToBF16(void *stream, const float *src, uint16_t *dst, int N);
void kBF16ToF32(void *stream, const uint16_t *src, float *dst, int N);

// FP32 AdamW update + mirror master weight into BF16 param buffer
void kAdamWStepF32(void *stream,
                   float *paramF32, uint16_t *paramBF16,
                   const float *gradF32,
                   float *mState, float *vState,
                   int N, float lr, float beta1, float beta2,
                   float eps, float weightDecay,
                   float bc1, float bc2, float gradScale);

// Compute L2 norm squared of an FP32 gradient buffer (adds into normSqOut[0])
void kGradNormSqF32(void *stream, const float *gradF32, float *normSqOut, int N);

// Scale an FP32 buffer in-place
void kScaleInplaceF32(void *stream, float *buf, float scale, int N);

// Accumulate per-strand sum of dPartial[B_ep*K, S, D] into dEmbedF32[K, D]
void kAccumStrandEmbedGrad(void *stream, const uint16_t *dPartial, float *dEmbedF32,
                           int B_ep, int K, int S, int D);

// StrandMerge backward wrt weights w[B_ep, S, K] and inputs t[B_ep*K, S, D]
void kStrandCombineBwdW(void *stream, const uint16_t *dOut, const uint16_t *t,
                        float *dW, int B_ep, int K, int S, int D);

void kMergeSoftmaxBwd(void *stream, const float *w, const float *dW,
                      uint16_t *dLogitsBF16, int B_ep, int S, int K, float smooth);

// ── Toroidal Vertical-Loop Kernels (Mode A: strand, Mode B: torus) ────────────

// Match row-wise RMS of src to ref, apply optional bridge norm w[D] and passEmbed[D]
void kRmsScaleMatchBF16(void *stream,
                        const uint16_t *src, const uint16_t *ref,
                        const uint16_t *bridgeW, const uint16_t *passEmbed,
                        uint16_t *out, int N_rows, int D, float eps);

// Broadcast merged consensus [B_ep, S, D] -> [B_ep*K, S, D] for Mode B (torus) re-entry
void kBroadcastMergedToStrandsBF16(void *stream, const uint16_t *merged, uint16_t *out,
                                   int B_ep, int K, int S, int D);

// Per-strand gated residual blend: dst[k] += (scale * tanh(gateF32[k])) * delta[k]
void kPerStrandGateBlendBF16(void *stream, uint16_t *dst, const uint16_t *delta,
                             const float *gateF32, int B_ep, int K, int S, int D,
                             float scale = 1.0f);

// Exact backward of per-strand gate blend: computes dDelta and accumulates dGateF32[K]
void kPerStrandGateBwdBF16(void *stream, const uint16_t *dOut, const uint16_t *delta,
                           const float *gateF32, uint16_t *dDelta, float *dGateF32,
                           int B_ep, int K, int S, int D,
                           float scale = 1.0f);

// Backward of StrandMerge.combine wrt strand inputs: dStrands[b*K+k,s,d] = w[b,s,k] * dMerged[b,s,d]
void kStrandCombineBwdInputBF16(void *stream, const float *w, const uint16_t *dMerged,
                                uint16_t *dStrands, int B_ep, int K, int S, int D);

// ── Toroid v2 Forward Kernels (Contractive Leaky Integrator + Phase Conditioning) ─

// out = a + b (out-of-place BF16 sum)
void kAddTwoBF16(void *stream, const uint16_t *a, const uint16_t *b, uint16_t *out, int N);

// Toroid v2 RMS-scale-match re-entry:
// out[r,s,d] = src[r,s,d] * (rms(ref[r,s]) / rms(src[r,s])) * bridgeW[d]
//            + passEmbedK[k,d] + phaseVecF32[d]
void kRmsScaleMatchV2BF16(void *stream,
                          const uint16_t *src, const uint16_t *ref,
                          const uint16_t *bridgeW, const uint16_t *passEmbedK,
                          const float *phaseVecF32, uint16_t *out,
                          int B_ep, int K, int S, int D, float eps);

// Contractive leaky-integrator blend:
// hOut[b,k,s,d] = (1 - alphaK[k]) * hPrev[b,k,s,d] + alphaK[k] * target[b,k,s,d]
void kLeakyBlendBF16(void *stream, const uint16_t *hPrev, const uint16_t *target,
                     const float *alphaK_F32, uint16_t *hOut,
                     int B_ep, int K, int S, int D);

// ── Exact Native CUDA Backward Kernels (kernels_bwd.cu) ──────────────────────

// FP32 gradient accumulation helpers
void kAddBF16ToF32(void *stream, float *dstF32, const uint16_t *srcBF16, int N, float scale = 1.0f);
void kAddF32Inplace(void *stream, float *dstF32, const float *srcF32, int N, float scale = 1.0f);

// Exact backward of Block AttnRes + 2-step Simplex Energy Routing.
// Accumulates (+=) into dCommittedF32[0..nCommitted-1] and dPartialF32 (all FP32 [N_rows, D]).
void kEnergyRouteBwdBF16(void *stream,
                         const uint16_t *const *committedHostPtrs, int nCommitted,
                         const uint16_t *partial,
                         const uint16_t *qw, const uint16_t *wU, const uint16_t *sigma,
                         const uint16_t *dOut,
                         float *const *dCommittedF32HostPtrs, float *dPartialF32,
                         int N_rows, int D, int rank, int steps, float eps);

// Exact Flash-style causal GQA Attention backward (training contiguous [B, S, H, Dh] layout, posOffset=0)
// tmpLse and tmpD must be FP32 buffers of size B * S * Hq.
void kGqaAttentionBwdBF16(void *stream,
                          const uint16_t *q, const uint16_t *k, const uint16_t *v,
                          const uint16_t *out, const uint16_t *dOut,
                          uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                          float *tmpLse, float *tmpD,
                          int B, int S, int Hq, int Hkv, int Dh);

// Exact backward of fused QK-Norm + Half-Split FP32 RoPE.
// qPre, kPre are the pre-norm Q/K inputs; dQ, dK are modified in-place to dQPre, dKPre.
void kQkNormRopeBwdBF16(void *stream,
                        const uint16_t *qPre, const uint16_t *kPre,
                        const uint16_t *qNormW, const uint16_t *kNormW,
                        uint16_t *dQ, uint16_t *dK,
                        const int32_t *posIds, int posOffset,
                        int B, int S, int Hq, int Hkv, int Dh,
                        float eps, float ropeTheta);

// Exact inverse Tick-RoPE in-place on [BK, S, H, Dh]
void kTickRopeBwdBF16(void *stream, uint16_t *dX, const int32_t *ticks,
                      int BK, int S, int H, int Dh, float theta);

// Exact Flash-style Joint Cross-Strand Attention backward (contiguous [B_ep*K, S, H, Dh] layout)
// tmpLse and tmpD must be FP32 buffers of size B_ep * K * S * H.
void kStrandLinkAttendBwdBF16(void *stream,
                              const uint16_t *q, const uint16_t *k, const uint16_t *v,
                              const uint16_t *nullK,
                              const uint16_t *out, const uint16_t *dOut,
                              const int32_t *ticks, const int32_t *valid,
                              const float *hearMat, const float *valScaleMat,
                              uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                              float *tmpLse, float *tmpD,
                              int B_ep, int K, int S, int H, int Dh);

// Exact backward of StrandLink per-token value gate:
// vPre: pre-gate values [BK, S, innerDim]; dV: grad wrt gated values -> writes dVPre and accumulates (+=) into dStateF32 [BK, S, D]
void kLinkGateValuesBwdBF16(void *stream,
                            const uint16_t *state, const uint16_t *gateW, const uint16_t *gateB,
                            const uint16_t *vPre, const uint16_t *dV,
                            uint16_t *dVPre, float *dStateF32,
                            int BK, int S, int D, int innerDim, float eps);

// Exact backward of StrandMerge pack + unweighted RMSNorm (all K strands present):
// hSum: [B_ep*K, S, D], dZ: [B_ep*S, K*D] -> accumulates (+=) into dHSumF32 [B_ep*K, S, D]
void kMergePackNormBwdBF16(void *stream, const uint16_t *hSum, const uint16_t *dZ,
                           float *dHSumF32, int B_ep, int K, int S, int D, float eps);

// Exact backward of Toroid v2 RMS-scale-match re-entry:
// Given dOutF32 [B_ep*K, S, D], accumulates (+=) into dSrcF32, dBridgeWF32[D], dPassEmbedKF32[K,D], dPhaseVecF32[D]
void kRmsScaleMatchV2BwdBF16(void *stream,
                             const uint16_t *src, const uint16_t *ref,
                             const uint16_t *bridgeW, const float *dOutF32,
                             float *dSrcF32, float *dBridgeWF32,
                             float *dPassEmbedKF32, float *dPhaseVecF32,
                             int B_ep, int K, int S, int D, float eps);

// Exact backward of Contractive Leaky-Integrator blend:
// hOut = (1 - alpha[k]) * hPrev + alpha[k] * target
// Accumulates (+=) into dHPrevF32 [BK, S, D], writes dTargetBF16 [BK, S, D], accumulates (+=) into dAlphaKF32[K]
void kLeakyBlendBwdBF16(void *stream,
                        const uint16_t *hPrev, const uint16_t *target,
                        const float *dHOutF32, const float *alphaK_F32,
                        float *dHPrevF32, uint16_t *dTargetBF16, float *dAlphaKF32,
                        int B_ep, int K, int S, int D);

// StrandCombine backward accumulating (+=) into FP32 dStrandsF32 [B_ep*K, S, D]
void kStrandCombineBwdInputF32(void *stream, const float *w, const float *dMergedF32,
                               float *dStrandsF32, int B_ep, int K, int S, int D);

// StrandCombine backward wrt weights w[B_ep, S, K] using FP32 dOutF32
void kStrandCombineBwdWF32(void *stream, const float *dOutF32, const uint16_t *t,
                           float *dW, int B_ep, int K, int S, int D);

// ── From-Scratch Native Toroid Pretraining Kernels (Fast Tiled Flash GQA + Full Grads) ─

// Warp-register shared-memory-tiled Flash Causal GQA Forward (contiguous [B, S, H, Dh] layout)
// Optionally writes exact FP32 lseOut [B, S, Hq] for fast Flash GQA backward.
void kFlashGqaFwdBF16(void *stream,
                      const uint16_t *q, const uint16_t *k, const uint16_t *v,
                      uint16_t *out, float *lseOut,
                      int B, int S, int Hq, int Hkv, int Dh);

// Warp-register shared-memory-tiled Flash Causal GQA Backward (zero atomics, zero O(S^2) VRAM).
// Reads precomputed lseIn [B, S, Hq] from kFlashGqaFwdBF16; tmpD is [B, S, Hq] FP32 scratch.
void kFlashGqaBwdBF16(void *stream,
                      const uint16_t *q, const uint16_t *k, const uint16_t *v,
                      const uint16_t *out, const uint16_t *dOut, const float *lseIn,
                      uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                      float *tmpD,
                      int B, int S, int Hq, int Hkv, int Dh);

// Exact backward of QK-Norm + Half-Split RoPE WITH FP32 weight gradients dQNormW[Dh], dKNormW[Dh]
void kQkNormRopeBwdFullBF16(void *stream,
                            const uint16_t *qPre, const uint16_t *kPre,
                            const uint16_t *qNormW, const uint16_t *kNormW,
                            uint16_t *dQ, uint16_t *dK,
                            float *dQNormWF32, float *dKNormWF32,
                            const int32_t *posIds, int posOffset,
                            int B, int S, int Hq, int Hkv, int Dh,
                            float eps, float ropeTheta);

// Exact embedding lookup backward: scatter-adds FP32 dOutF32[N_tok, D] into gEmbedF32[V, D]
void kEmbedLookupBwdF32(void *stream, const int32_t *ids, const float *dOutF32,
                        float *gEmbedF32, int N_tok, int D);

// Anchored Toroid v2 Input-Injection Re-Entry Bridge (single-stream from-scratch):
// out = rmsNorm(betaH * rmsNorm(hPrev) + betaX * rmsNorm(x0)) * bridgeW + phaseVec
void kTorusInjectBF16(void *stream,
                      const uint16_t *hPrev, const uint16_t *x0,
                      const uint16_t *betaH, const uint16_t *betaX,
                      const uint16_t *bridgeW, const float *phaseVecF32,
                      uint16_t *out, int N_rows, int D, float eps);

// Exact backward of kTorusInjectBF16: accumulates (+=) into dHPrevF32, dX0F32, dBetaHF32, dBetaXF32, dBridgeWF32, dPhaseVecF32
void kTorusInjectBwdBF16(void *stream,
                         const uint16_t *hPrev, const uint16_t *x0,
                         const uint16_t *betaH, const uint16_t *betaX,
                         const uint16_t *bridgeW, const float *dOutF32,
                         float *dHPrevF32, float *dX0F32,
                         float *dBetaHF32, float *dBetaXF32,
                         float *dBridgeWF32, float *dPhaseVecF32,
                         int N_rows, int D, float eps);

// Per-channel contractive leaky integrator (single-stream):
// hOut[t, d] = (1 - alphaD[d]) * hPrev[t, d] + alphaD[d] * target[t, d]
void kLeakyBlendPerChanBF16(void *stream,
                            const uint16_t *hPrev, const uint16_t *target,
                            const float *alphaD_F32, uint16_t *hOut,
                            int N_rows, int D);

// Exact backward of kLeakyBlendPerChanBF16 (zero-atomic column reduction for dAlphaDF32[D]):
// Accumulates (+=) into dHPrevF32[N_rows, D], writes dTargetBF16[N_rows, D], accumulates (+=) into dAlphaDF32[D]
void kLeakyBlendPerChanBwdBF16(void *stream,
                               const uint16_t *hPrev, const uint16_t *target,
                               const float *dHOutF32, const float *alphaD_F32,
                               float *dHPrevF32, uint16_t *dTargetBF16, float *dAlphaDF32,
                               int N_rows, int D);

// Chunked cross-entropy forward + backward over N_chunk rows, scaling dLogits by gradScale
// and atomic-adding raw NLL sum into lossSumOut[0] (caller zeroes lossSumOut before chunks!)
void kCrossEntropyChunkFwdBwd(void *stream, const float *logits, const int32_t *targets,
                              uint16_t *dLogitsBF16, float *lossSumOut,
                              int N_chunk, int V, float gradScale);

// Zero-sync GPU-side Toroid v2 phase/gate prep & backward (replaces host round-trips per lap!)
void kNatPhasePrepF32(void *stream,
                      const float *gateBaseF32, const float *gatePhaseF32,
                      const uint16_t *phaseProjBF16,
                      float *alphaOutF32, float *sigOutF32, float *phaseVecOutF32,
                      int D, int phaseDim, float dt, float tPhase);

void kNatPhaseGateBwdF32(void *stream,
                         const float *dAlphaF32, const float *alphaF32, const float *sigF32,
                         float *dGateBaseGradF32, float *dGatePhaseGradF32,
                         int D, int phaseDim, float tPhase);

void kNatPhaseProjBwdF32(void *stream,
                         const float *dPhaseVecF32, float *dPhaseProjGradF32,
                         int D, int phaseDim, float tPhase);

// Native CUDA Muon Optimizer Kernels (Nesterov momentum + BF16 Newton-Schulz orthogonalization)
void kMuonMomentumNormF32(void *stream, const float *gradF32, float *mStateF32,
                          float *uOutF32, float *normSqOutF32,
                          int N, float mu, float gradScale);

void kMuonNormalizeToBF16(void *stream, const float *uF32, const float *normSqF32,
                          uint16_t *xOutBF16, int rows, int cols, bool transpose);

void kMuonPolyB_BF16(void *stream, const uint16_t *A, const uint16_t *A2,
                     uint16_t *B, int N, float coeffB, float coeffC);

void kMuonApplyUpdateF32(void *stream, float *masterF32, uint16_t *paramBF16,
                         const uint16_t *orthBF16, int rows, int cols, bool transposed,
                         float lrScaled, float wdDecay);

// ── Phase-2 Nine Greek Muses Toroid Choir Kernels ─────────────────────────────

// Directed Symmetric + Antisymmetric Cross-Muse Coupling (J = J_sym + J_asym, zero diag):
// M: [B_ep, K, S, R] BF16, jSym/jAsym/hearMask: [K, K] F32, gateU: [K, R] F32
// -> C: [B_ep, K, S, R] BF16 where c[b,k,s,r] = sig(<m[b,k,s], u[k]>) * sum_{j!=k} W[k,j] m[b,j,s,r]
void kMuseLinkMixBF16(void *stream,
                      const uint16_t *M, const float *jSym, const float *jAsym,
                      const float *hearMask, const float *gateU,
                      uint16_t *C, int B_ep, int K, int S, int R);

// Exact backward of kMuseLinkMixBF16:
// Writes dM [B_ep, K, S, R] BF16, accumulates (+=) into dJSym[K,K], dJAsym[K,K], dGateU[K,R] F32
void kMuseLinkMixBwdBF16(void *stream,
                         const uint16_t *M, const uint16_t *dC,
                         const float *jSym, const float *jAsym,
                         const float *hearMask, const float *gateU,
                         uint16_t *dM, float *dJSym, float *dJAsym, float *dGateU,
                         int B_ep, int K, int S, int R);

// Gauge-Anchored Dynamic Muse Consensus Merge:
// hIn: [B_ep, K, S, D] BF16, gateW: [K, D] F32 -> hOut: [B_ep, S, D] BF16, wOut: [B_ep, S, K] F32
// soloMuse >= 0 forces one-hot routing to that Muse; presentMask (optional [K] F32) masks absent Muses.
void kMuseMergeFwdBF16(void *stream,
                       const uint16_t *hIn, const float *gateW, const float *presentMask,
                       uint16_t *hOut, float *wOut,
                       int B_ep, int K, int S, int D, int soloMuse, float temp, float eps);

// Exact backward of kMuseMergeFwdBF16:
// Accumulates (+=) into dHInF32 [B_ep, K, S, D] and dGateWF32 [K, D] F32.
// Optional dWExtF32 [B_ep, S, K] adds auxiliary router loss gradient wrt consensus weights w.
void kMuseMergeBwdBF16(void *stream,
                       const uint16_t *hIn, const float *gateW, const float *wOut,
                       const float *dHOutF32, const float *dWExtF32,
                       float *dHInF32, float *dGateWF32,
                       int B_ep, int K, int S, int D, int soloMuse, float temp, float eps);

// ── cuBLAS BF16 Tensor Core Batched Causal GQA Attention Helpers ───────────────
void kAttnPackQKV_BSHD_to_BHSD(void *stream,
                               const uint16_t *q, const uint16_t *k, const uint16_t *v,
                               uint16_t *qT, uint16_t *kT, uint16_t *vT,
                               int B, int S, int Hq, int Hkv, int Dh);

void kAttnUnpackO_BHSD_to_BSHD(void *stream,
                               const uint16_t *oT, uint16_t *o,
                               int B, int S, int Hq, int Dh);

void kAttnCausalSoftmaxFwd(void *stream,
                           const float *scoresF32, uint16_t *probsBF16, float *lseOut,
                           int B, int S, int Hq);

void kAttnBwdPrepDO(void *stream,
                    const uint16_t *oBshd, const uint16_t *dOBshd,
                    uint16_t *dOBhsd, float *dRowOut,
                    int B, int S, int Hq, int Dh);

void kAttnCausalExpFromLse(void *stream,
                           const float *scoresF32, const float *lseIn, uint16_t *probsBF16,
                           int B, int S, int Hq);

void kAttnCausalSoftmaxBwdInplace(void *stream,
                                  uint16_t *probsToDSBF16, const float *dPF32,
                                  const float *dRowF32, float scale,
                                  int B, int S, int Hq);

void kAttnUnpackDKV_BHSD_to_BSHD(void *stream,
                                 const uint16_t *dKtExp, const uint16_t *dVtExp,
                                 uint16_t *dK, uint16_t *dV,
                                 int B, int S, int Hq, int Hkv, int Dh);

} // namespace braid
