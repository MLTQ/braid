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

} // namespace braid
