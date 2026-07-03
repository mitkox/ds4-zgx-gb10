/* ds4_cuda_glm.inc — GLM-5.2 (DwarfStar 4 / GLM) CUDA kernels.
 *
 * Included at the end of ds4_cuda.cu.  Implements the ds4_gpu_glm_* backend
 * entry points declared in ds4_gpu.h, plus a handful of GLM-specific helper
 * ops (Q8_0 embedding, add3, fused residual RMS norm, shared-FFN swiglu).
 *
 * Design: correctness-first.  Every kernel mirrors the CPU f32 reference math
 * in ds4.c (layer_glm_* / *_f32_ref) and the Metal reference kernels in
 * metal/dsv4_misc.metal.  All existing device dequant helpers (dev_f16_to_f32,
 * dev_iq2_xxs_dot_f32, dev_q2_K_dot_f32, dev_q4_K_get_scale_min,
 * rope_yarn_ramp_dev, cuda_model_range_ptr, cuda_ok) are reused.
 *
 * GLM shape (see ds4.c:269-311): n_head=64, kv_lora=512, qk_nope=192,
 * qk_rope=64, qk_dim=256, value_dim=256, indexer n_head=32 head_dim=128
 * rot=64.  RoPE is adjacent-pair interleaved (GPT-J), YaRN inert for GLM
 * (freq_scale=1, ext_factor=0) but implemented in full for generality.
 * Compact caches are normally f16.
 */

/* ------------------------------------------------------------------ */
/* Device helpers                                                     */
/* ------------------------------------------------------------------ */

__device__ __forceinline__ static float glm_silu_dev(float x) {
    /* numerically stable silu(x) = x * sigmoid(x) */
    float s = x >= 0.0f ? 1.0f / (1.0f + __expf(-x))
                        : __expf(x) / (1.0f + __expf(x));
    return x * s;
}

__device__ __forceinline__ static float glm_sigmoid_dev(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + __expf(-x))
                     : __expf(x) / (1.0f + __expf(x));
}

__device__ __forceinline__ static float glm_cache_load_dev(const void *cache, uint64_t idx, int f16) {
    return f16 ? __half2float(((const __half *)cache)[idx])
               : ((const float *)cache)[idx];
}

__device__ __forceinline__ static void glm_cache_store_dev(void *cache, uint64_t idx, float v, int f16) {
    if (f16) ((__half *)cache)[idx] = __float2half(v);
    else     ((float *)cache)[idx]  = v;
}

/* Q8_0 weight row (34-byte blocks: [half d][32 int8]) dotted with dense f32 x. */
__device__ static float glm_q8_0_dot_f32_dev(const unsigned char *row, const float *x, uint32_t n) {
    float acc = 0.0f;
    uint32_t blocks = (n + 31u) / 32u;
    for (uint32_t b = 0; b < blocks; b++) {
        const unsigned char *bp = row + (uint64_t)b * 34u;
        float d = __half2float(*(const __half *)bp);
        const int8_t *qs = (const int8_t *)(bp + 2);
        uint32_t i0 = b * 32u;
        uint32_t bn = (n - i0 < 32u) ? (n - i0) : 32u;
        for (uint32_t i = 0; i < bn; i++) acc += d * (float)qs[i] * x[i0 + i];
    }
    return acc;
}

/* Q4_K row dotted with dense f32 x over nb super-blocks (llama.cpp layout). */
__device__ static float dev_q4_K_dot_f32(const cuda_block_q4_K *row, const float *x, uint32_t nb) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const cuda_block_q4_K *xb = row + b;
        const float d = dev_f16_to_f32(xb->d);
        const float dmin = dev_f16_to_f32(xb->dmin);
        const uint8_t *q = xb->qs;
        const float *xf = x + (uint64_t)b * CUDA_QK_K;
        uint32_t is = 0, yoff = 0;
        for (uint32_t i = 0; i < CUDA_QK_K / 64u; i++) {
            uint8_t sc, m;
            dev_q4_K_get_scale_min(is + 0u, xb->scales, &sc, &m);
            const float d1 = d * (float)sc, m1 = dmin * (float)m;
            dev_q4_K_get_scale_min(is + 1u, xb->scales, &sc, &m);
            const float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (uint32_t l = 0; l < 32u; l++)
                acc += (d1 * (float)(q[l] & 0x0fu) - m1) * xf[yoff + l];
            for (uint32_t l = 0; l < 32u; l++)
                acc += (d2 * (float)(q[l] >> 4) - m2) * xf[yoff + 32u + l];
            q += 32u; is += 2u; yoff += 64u;
        }
    }
    return acc;
}

/* Dispatch an expert-weight row dot against dense f32 x. type: 16=IQ2_XXS,
 * 10=Q2_K, 12=Q4_K.  nb = in_dim / CUDA_QK_K. */
__device__ static float glm_expert_dot_f32_dev(const char *row, uint32_t type, const float *x, uint32_t nb) {
    if (type == 16u) return dev_iq2_xxs_dot_f32((const cuda_block_iq2_xxs *)row, x, nb);
    if (type == 10u) return dev_q2_K_dot_f32((const cuda_block_q2_K *)row, x, nb);
    if (type == 12u) return dev_q4_K_dot_f32((const cuda_block_q4_K *)row, x, nb);
    return 0.0f;
}

/* YaRN cos/sin for an even pair index i over a rot_dim rotation. */
__device__ static void glm_rope_cs_dev(
        uint32_t i, uint32_t rot_dim, float pos, uint32_t n_ctx_orig,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float beta_fast, float beta_slow, float *co, float *si) {
    float corr0 = 0.0f, corr1 = 0.0f;
    if (ext_factor != 0.0f) {
        float denom = 2.0f * logf(freq_base);
        corr0 = fmaxf(0.0f, floorf((float)rot_dim * logf((float)n_ctx_orig / (beta_fast * 2.0f * (float)M_PI)) / denom));
        corr1 = fminf((float)(rot_dim - 1u), ceilf((float)rot_dim * logf((float)n_ctx_orig / (beta_slow * 2.0f * (float)M_PI)) / denom));
    }
    float theta_extrap = pos * powf(freq_base, -((float)i) / (float)rot_dim);
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        float ramp = rope_yarn_ramp_dev(corr0, corr1, (int)i) * ext_factor;
        theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *co = cosf(theta) * mscale;
    *si = sinf(theta) * mscale;
}

/* Block reduction into shared[0] (sum).  blockDim must be power-of-two-ish;
 * uses a standard tree reduction over `sh` of size blockDim. */
__device__ __forceinline__ static float glm_block_reduce_sum(float v, float *sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ static float glm_block_reduce_max(float v, float *sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

/* ------------------------------------------------------------------ */
/* Group 1: foundational ops                                          */
/* ------------------------------------------------------------------ */

extern "C" int ds4_gpu_flush_encoder(void) {
    return cuda_ok(cudaDeviceSynchronize(), "glm flush encoder");
}

__global__ static void glm_add3_kernel(float *out, const float *a, const float *b, const float *c, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i] + c[i];
}

extern "C" int ds4_gpu_add3_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        const ds4_gpu_tensor *c, uint32_t n) {
    if (!out || !a || !b || !c ||
        out->bytes < (uint64_t)n * sizeof(float) ||
        a->bytes < (uint64_t)n * sizeof(float) ||
        b->bytes < (uint64_t)n * sizeof(float) ||
        c->bytes < (uint64_t)n * sizeof(float)) return 0;
    glm_add3_kernel<<<(n + 255u) / 256u, 256>>>((float *)out->ptr, (const float *)a->ptr,
                                                (const float *)b->ptr, (const float *)c->ptr, n);
    return cuda_ok(cudaGetLastError(), "glm add3 launch");
}

/* norm_out = rms_norm(a+b) * weight ; sum_out = a+b (residual). One block. */
__global__ static void glm_add_rms_norm_weight_kernel(
        float *norm_out, float *sum_out, const float *a, const float *b,
        const float *w, uint32_t n, float eps) {
    __shared__ float sh[256];
    float local = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float s = a[i] + b[i];
        if (sum_out) sum_out[i] = s;
        local += s * s;
    }
    sh[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float scale = rsqrtf(sh[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float s = a[i] + b[i];
        norm_out[i] = s * scale * w[i];
    }
}

extern "C" int ds4_gpu_add_rms_norm_weight_tensor(
        ds4_gpu_tensor *norm_out, ds4_gpu_tensor *sum_out,
        const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n, float eps) {
    if (!norm_out || !a || !b || !model_map ||
        weight_offset > model_size || model_size - weight_offset < (uint64_t)n * sizeof(float) ||
        norm_out->bytes < (uint64_t)n * sizeof(float) ||
        a->bytes < (uint64_t)n * sizeof(float) ||
        b->bytes < (uint64_t)n * sizeof(float) ||
        (sum_out && sum_out->bytes < (uint64_t)n * sizeof(float))) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, weight_offset, (uint64_t)n * sizeof(float), "glm_add_rms_w");
    if (!w) return 0;
    glm_add_rms_norm_weight_kernel<<<1, 256>>>((float *)norm_out->ptr,
                                               sum_out ? (float *)sum_out->ptr : NULL,
                                               (const float *)a->ptr, (const float *)b->ptr,
                                               w, n, eps);
    return cuda_ok(cudaGetLastError(), "glm add_rms_norm_weight launch");
}

/* Q8_0 token embedding: out[tok,i] = dequant(row[token], i). */
__global__ static void glm_embed_q8_0_kernel(
        float *out, const unsigned char *w, const int32_t *tokens, uint32_t token_scalar,
        uint32_t n_tokens, uint32_t n_embd, uint64_t row_bytes) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)n_tokens * n_embd;
    if (gid >= total) return;
    uint32_t tok = (uint32_t)(gid / n_embd);
    uint32_t i = (uint32_t)(gid - (uint64_t)tok * n_embd);
    int32_t token = tokens ? tokens[tok] : (int32_t)token_scalar;
    const unsigned char *row = w + (uint64_t)token * row_bytes;
    uint32_t b = i >> 5;
    uint32_t qi = i & 31u;
    const unsigned char *bp = row + (uint64_t)b * 34u;
    float d = __half2float(*(const __half *)bp);
    int8_t q = ((const int8_t *)(bp + 2))[qi];
    out[gid] = d * (float)q;
}

extern "C" int ds4_gpu_embed_token_q8_0_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t n_vocab, uint32_t token, uint32_t n_embd) {
    if (!out || !model_map || token >= n_vocab ||
        out->bytes < (uint64_t)n_embd * sizeof(float)) return 0;
    uint64_t row_bytes = (uint64_t)((n_embd + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)n_vocab * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    const unsigned char *w = (const unsigned char *)cuda_model_range_ptr(model_map, weight_offset, weight_bytes, "glm_token_embd");
    if (!w) return 0;
    glm_embed_q8_0_kernel<<<(n_embd + 255u) / 256u, 256>>>((float *)out->ptr, w, NULL, token, 1u, n_embd, row_bytes);
    return cuda_ok(cudaGetLastError(), "glm embed_token_q8_0 launch");
}

extern "C" int ds4_gpu_embed_tokens_q8_0_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_vocab,
        uint32_t n_tokens, uint32_t n_embd) {
    if (!out || !tokens || !model_map || n_tokens == 0 ||
        tokens->bytes < (uint64_t)n_tokens * sizeof(int32_t) ||
        out->bytes < (uint64_t)n_tokens * n_embd * sizeof(float)) return 0;
    uint64_t row_bytes = (uint64_t)((n_embd + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)n_vocab * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    const unsigned char *w = (const unsigned char *)cuda_model_range_ptr(model_map, weight_offset, weight_bytes, "glm_token_embd");
    if (!w) return 0;
    uint64_t total = (uint64_t)n_tokens * n_embd;
    glm_embed_q8_0_kernel<<<(total + 255u) / 256u, 256>>>((float *)out->ptr, w, (const int32_t *)tokens->ptr, 0u, n_tokens, n_embd, row_bytes);
    return cuda_ok(cudaGetLastError(), "glm embed_tokens_q8_0 launch");
}

/* Q8_0 matmul decode (model-view): out = W . x.  Delegates to the existing
 * Q8_0 matmul which already reads weights via cuda_model_range_ptr. */
extern "C" int ds4_gpu_matmul_q8_0_decode_mpp_model_view_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok) {
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size, weight_offset,
                                      in_dim, out_dim, x, (uint32_t)n_tok);
}

/* Fused shared-FFN gate/up/down producing gate, up and mid=swiglu(gate,up).
 * One block per (token,row); block reduces the Q8_0 dot over in_dim. */
__global__ static void glm_shared_gate_up_mid_kernel(
        float *gate_out, float *up_out, float *mid_out,
        const unsigned char *gate_w, const unsigned char *up_w,
        const float *x, uint32_t in_dim, uint32_t out_dim, uint32_t n_tok, float clamp) {
    uint32_t row = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (row >= out_dim || tok >= n_tok) return;
    uint64_t blocks = (in_dim + 31u) / 32u;
    uint64_t row_bytes = blocks * 34u;
    const unsigned char *gr = gate_w + (uint64_t)row * row_bytes;
    const unsigned char *ur = up_w + (uint64_t)row * row_bytes;
    const float *xr = x + (uint64_t)tok * in_dim;
    float g = 0.0f, u = 0.0f;
    for (uint64_t b = threadIdx.x; b < blocks; b += blockDim.x) {
        const unsigned char *gb = gr + b * 34u;
        const unsigned char *ub = ur + b * 34u;
        float gd = __half2float(*(const __half *)gb);
        float ud = __half2float(*(const __half *)ub);
        const int8_t *gq = (const int8_t *)(gb + 2);
        const int8_t *uq = (const int8_t *)(ub + 2);
        uint64_t i0 = b * 32u;
        uint64_t bn = (in_dim - i0 < 32u) ? (in_dim - i0) : 32u;
        for (uint64_t i = 0; i < bn; i++) {
            float xv = xr[i0 + i];
            g += gd * (float)gq[i] * xv;
            u += ud * (float)uq[i] * xv;
        }
    }
    __shared__ float shg[256];
    __shared__ float shu[256];
    shg[threadIdx.x] = g;
    shu[threadIdx.x] = u;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) { shg[threadIdx.x] += shg[threadIdx.x + s]; shu[threadIdx.x] += shu[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float gg = shg[0], uu = shu[0];
        if (clamp > 1.0e-6f) { gg = fminf(gg, clamp); uu = fminf(fmaxf(uu, -clamp), clamp); }
        uint64_t o = (uint64_t)tok * out_dim + row;
        if (gate_out) gate_out[o] = gg;
        if (up_out) up_out[o] = uu;
        mid_out[o] = glm_silu_dev(gg) * uu;
    }
}

static int glm_shared_gate_up_swiglu_impl(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok, float clamp) {
    if (!mid || !x || !model_map || n_tok == 0 ||
        gate_offset > model_size || up_offset > model_size ||
        mid->bytes < (uint64_t)n_tok * out_dim * sizeof(float) ||
        x->bytes < (uint64_t)n_tok * in_dim * sizeof(float)) return 0;
    uint64_t row_bytes = (uint64_t)((in_dim + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    if (weight_bytes > model_size - gate_offset || weight_bytes > model_size - up_offset) return 0;
    const unsigned char *gw = (const unsigned char *)cuda_model_range_ptr(model_map, gate_offset, weight_bytes, "glm_shared_gate");
    const unsigned char *uw = (const unsigned char *)cuda_model_range_ptr(model_map, up_offset, weight_bytes, "glm_shared_up");
    if (!gw || !uw) return 0;
    dim3 grid((uint32_t)out_dim, (uint32_t)n_tok, 1u);
    glm_shared_gate_up_mid_kernel<<<grid, 256>>>(
            gate ? (float *)gate->ptr : NULL,
            up ? (float *)up->ptr : NULL,
            (float *)mid->ptr, gw, uw, (const float *)x->ptr,
            (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok, clamp);
    return cuda_ok(cudaGetLastError(), "glm shared_gate_up_swiglu launch");
}

extern "C" int ds4_gpu_shared_mid_swiglu_q8_0_tensor(
        ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, float clamp) {
    return glm_shared_gate_up_swiglu_impl(NULL, NULL, mid, model_map, model_size,
                                          gate_offset, up_offset, in_dim, out_dim, x, 1u, clamp);
}

extern "C" int ds4_gpu_shared_gate_up_swiglu_q8_0_model_view_tensor(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, float clamp) {
    return glm_shared_gate_up_swiglu_impl(gate, up, mid, model_map, model_size,
                                          gate_offset, up_offset, in_dim, out_dim, x, 1u, clamp);
}

extern "C" int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok, float clamp) {
    return glm_shared_gate_up_swiglu_impl(gate, up, mid, model_map, model_size,
                                          gate_offset, up_offset, in_dim, out_dim, x, n_tok, clamp);
}

/* RoPE tails: identical to the existing rope_tail_kernel.  GLM Q/K MLA tail
 * rotates the LAST rot_dim dims of each head; the indexer rotates the FRONT
 * rot_dim dims (rot_offset = 0). */
extern "C" int ds4_gpu_glm_rope_tail_tensor(
        ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t n_head, uint32_t head_dim,
        uint32_t rot_dim, uint32_t pos0, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    if (!x || rot_dim > head_dim || (rot_dim & 1u) ||
        x->bytes < (uint64_t)n_tokens * n_head * head_dim * sizeof(float)) return 0;
    uint32_t pairs = n_tokens * n_head * (rot_dim / 2u);
    if (pairs == 0) return 1;
    rope_tail_kernel<<<(pairs + 255u) / 256u, 256>>>((float *)x->ptr, n_tokens, n_head,
            head_dim, rot_dim, pos0, 1u, n_ctx_orig, 0, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    return cuda_ok(cudaGetLastError(), "glm rope_tail launch");
}

/* Indexer query rope: rotates the FRONT rot_dim dims of each [n_head][head_dim] row. */
__global__ static void glm_indexer_rope_front_kernel(
        float *x, uint32_t n_tokens, uint32_t n_head, uint32_t head_dim, uint32_t rot_dim,
        uint32_t pos0, uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pairs = n_tokens * n_head * (rot_dim / 2u);
    if (gid >= pairs) return;
    uint32_t pair = gid % (rot_dim / 2u);
    uint32_t tmp = gid / (rot_dim / 2u);
    uint32_t h = tmp % n_head;
    uint32_t t = tmp / n_head;
    uint32_t i = pair * 2u;
    float co, si;
    glm_rope_cs_dev(i, rot_dim, (float)(pos0 + t), n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow, &co, &si);
    float *row = x + ((uint64_t)t * n_head + h) * head_dim; /* rot_offset = 0 (front) */
    float x0 = row[i], x1 = row[i + 1];
    row[i] = x0 * co - x1 * si;
    row[i + 1] = x0 * si + x1 * co;
}

extern "C" int ds4_gpu_glm_indexer_rope_tail_tensor(
        ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t n_head, uint32_t head_dim,
        uint32_t rot_dim, uint32_t pos0, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    if (!x || rot_dim > head_dim || (rot_dim & 1u) ||
        x->bytes < (uint64_t)n_tokens * n_head * head_dim * sizeof(float)) return 0;
    uint32_t pairs = n_tokens * n_head * (rot_dim / 2u);
    if (pairs == 0) return 1;
    glm_indexer_rope_front_kernel<<<(pairs + 255u) / 256u, 256>>>((float *)x->ptr, n_tokens,
            n_head, head_dim, rot_dim, pos0, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    return cuda_ok(cudaGetLastError(), "glm indexer_rope_tail launch");
}

/* ------------------------------------------------------------------ */
/* Group 2: GLM MLA projections                                        */
/* ------------------------------------------------------------------ */

/* Plain RMS-norm (weighted) of the first kv_lora_dim of each kv_raw row. */
__global__ static void glm_kv_lora_rms_norm_kernel(
        float *out, const float *kv_raw, const float *w, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t n_tokens, float eps) {
    uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const float *src = kv_raw + (uint64_t)tok * kv_raw_dim;
    __shared__ float sh[256];
    float local = 0.0f;
    for (uint32_t i = threadIdx.x; i < kv_lora_dim; i += blockDim.x) local += src[i] * src[i];
    sh[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float scale = rsqrtf(sh[0] / (float)kv_lora_dim + eps);
    float *dst = out + (uint64_t)tok * kv_lora_dim;
    for (uint32_t i = threadIdx.x; i < kv_lora_dim; i += blockDim.x) dst[i] = src[i] * scale * w[i];
}

extern "C" int ds4_gpu_glm_kv_lora_rms_norm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *kv_raw, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_tokens,
        uint32_t kv_raw_dim, uint32_t kv_lora_dim, float eps) {
    if (!out || !kv_raw || !model_map || n_tokens == 0 ||
        weight_offset > model_size || model_size - weight_offset < (uint64_t)kv_lora_dim * sizeof(float) ||
        out->bytes < (uint64_t)n_tokens * kv_lora_dim * sizeof(float) ||
        kv_raw->bytes < (uint64_t)n_tokens * kv_raw_dim * sizeof(float)) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, weight_offset, (uint64_t)kv_lora_dim * sizeof(float), "glm_kv_lora_norm");
    if (!w) return 0;
    glm_kv_lora_rms_norm_kernel<<<n_tokens, 256>>>((float *)out->ptr, (const float *)kv_raw->ptr, w, kv_raw_dim, kv_lora_dim, n_tokens, eps);
    return cuda_ok(cudaGetLastError(), "glm kv_lora_rms_norm launch");
}

/* K_b projection: out[t,h,i] = sum_j kv_norm[t,j] * dequant(W_kb[i,j,h]).
 * W_kb is Q8_0 logically [n_head][kv_lora_dim][qk_nope]; row(h,j) has qk_nope cols. */
__global__ static void glm_k_b_project_kernel(
        float *out, const float *kv_norm, const unsigned char *w,
        uint32_t n_tokens, uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t n_head) {
    /* one block per (token, head); thread owns output dim i in [0,qk_nope). */
    uint32_t tok = blockIdx.x;
    uint32_t head = blockIdx.y;
    if (tok >= n_tokens || head >= n_head) return;
    uint64_t row_bytes = (uint64_t)((qk_nope + 31u) / 32u) * 34u;
    const float *xr = kv_norm + (uint64_t)tok * kv_lora_dim;
    float *dst = out + ((uint64_t)tok * n_head + head) * qk_nope;
    for (uint32_t i = threadIdx.x; i < qk_nope; i += blockDim.x) {
        float acc = 0.0f;
        uint32_t bcol = i >> 5;
        uint32_t qi = i & 31u;
        for (uint32_t j = 0; j < kv_lora_dim; j++) {
            const unsigned char *row = w + ((uint64_t)head * kv_lora_dim + j) * row_bytes;
            const unsigned char *bp = row + (uint64_t)bcol * 34u;
            float d = __half2float(*(const __half *)bp);
            int8_t q = ((const int8_t *)(bp + 2))[qi];
            acc += d * (float)q * xr[j];
        }
        dst[i] = acc;
    }
}

extern "C" int ds4_gpu_glm_k_b_project_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *kv_norm, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_tokens,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t n_head) {
    if (!out || !kv_norm || !model_map || n_tokens == 0 ||
        out->bytes < (uint64_t)n_tokens * n_head * qk_nope * sizeof(float) ||
        kv_norm->bytes < (uint64_t)n_tokens * kv_lora_dim * sizeof(float)) return 0;
    uint64_t row_bytes = (uint64_t)((qk_nope + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)n_head * kv_lora_dim * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    const unsigned char *w = (const unsigned char *)cuda_model_range_ptr(model_map, weight_offset, weight_bytes, "glm_k_b");
    if (!w) return 0;
    dim3 grid(n_tokens, n_head, 1u);
    glm_k_b_project_kernel<<<grid, 128>>>((float *)out->ptr, (const float *)kv_norm->ptr, w, n_tokens, kv_lora_dim, qk_nope, n_head);
    return cuda_ok(cudaGetLastError(), "glm k_b_project launch");
}

/* QK low-rank projection: qk_low[t,h,j] = sum_{c<qk_nope} dequant(W[h,j,c]) * q[t,h,c].
 * W is Q8_0 [n_head][kv_lora_dim][qk_nope]; only the first qk_nope of qk_dim used. */
__global__ static void glm_qk_lowrank_kernel(
        float *qk_low, const float *q, const unsigned char *w, uint32_t n_tokens,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_dim) {
    uint32_t head = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (head >= n_head || tok >= n_tokens) return;
    uint64_t row_bytes = (uint64_t)((qk_nope + 31u) / 32u) * 34u;
    const float *qh = q + ((uint64_t)tok * n_head + head) * qk_dim; /* first qk_nope used */
    float *dst = qk_low + ((uint64_t)tok * n_head + head) * kv_lora_dim;
    for (uint32_t j = threadIdx.x; j < kv_lora_dim; j += blockDim.x) {
        const unsigned char *row = w + ((uint64_t)head * kv_lora_dim + j) * row_bytes;
        dst[j] = glm_q8_0_dot_f32_dev(row, qh, qk_nope);
    }
}

extern "C" int ds4_gpu_glm_qk_lowrank_q8_0_batch_tensor(
        ds4_gpu_tensor *qk_low, const ds4_gpu_tensor *q, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_tokens, uint32_t n_head,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_dim) {
    if (!qk_low || !q || !model_map || n_tokens == 0 ||
        qk_low->bytes < (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float) ||
        q->bytes < (uint64_t)n_tokens * n_head * qk_dim * sizeof(float)) return 0;
    uint64_t row_bytes = (uint64_t)((qk_nope + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)n_head * kv_lora_dim * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    const unsigned char *w = (const unsigned char *)cuda_model_range_ptr(model_map, weight_offset, weight_bytes, "glm_qk_low");
    if (!w) return 0;
    dim3 grid(n_head, n_tokens, 1u);
    glm_qk_lowrank_kernel<<<grid, 256>>>((float *)qk_low->ptr, (const float *)q->ptr, w, n_tokens, n_head, kv_lora_dim, qk_nope, qk_dim);
    return cuda_ok(cudaGetLastError(), "glm qk_lowrank batch launch");
}

extern "C" int ds4_gpu_glm_qk_lowrank_q8_0_tensor(
        ds4_gpu_tensor *qk_low, const ds4_gpu_tensor *q, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_head,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_dim) {
    return ds4_gpu_glm_qk_lowrank_q8_0_batch_tensor(qk_low, q, model_map, model_size,
            weight_offset, 1u, n_head, kv_lora_dim, qk_nope, qk_dim);
}

/* Value projection: heads[t,h,d] = sum_{j<kv_lora_dim} dequant(W[h,d,j]) * lora[t,h,j].
 * W is Q8_0 [n_head][value_dim][kv_lora_dim]. */
__global__ static void glm_value_project_kernel(
        float *heads, const float *lora, const unsigned char *w, uint32_t n_tokens,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t value_dim) {
    uint32_t head = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (head >= n_head || tok >= n_tokens) return;
    uint64_t row_bytes = (uint64_t)((kv_lora_dim + 31u) / 32u) * 34u;
    const float *lr = lora + ((uint64_t)tok * n_head + head) * kv_lora_dim;
    float *dst = heads + ((uint64_t)tok * n_head + head) * value_dim;
    for (uint32_t d = threadIdx.x; d < value_dim; d += blockDim.x) {
        const unsigned char *row = w + ((uint64_t)head * value_dim + d) * row_bytes;
        dst[d] = glm_q8_0_dot_f32_dev(row, lr, kv_lora_dim);
    }
}

extern "C" int ds4_gpu_glm_value_project_q8_0_batch_heads_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *lora, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_tokens, uint32_t n_head,
        uint32_t kv_lora_dim, uint32_t value_dim) {
    if (!heads || !lora || !model_map || n_tokens == 0 ||
        heads->bytes < (uint64_t)n_tokens * n_head * value_dim * sizeof(float) ||
        lora->bytes < (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float)) return 0;
    uint64_t row_bytes = (uint64_t)((kv_lora_dim + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)n_head * value_dim * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    const unsigned char *w = (const unsigned char *)cuda_model_range_ptr(model_map, weight_offset, weight_bytes, "glm_value_proj");
    if (!w) return 0;
    dim3 grid(n_head, n_tokens, 1u);
    glm_value_project_kernel<<<grid, 256>>>((float *)heads->ptr, (const float *)lora->ptr, w, n_tokens, n_head, kv_lora_dim, value_dim);
    return cuda_ok(cudaGetLastError(), "glm value_project launch");
}

/* Store compact caches: latent (kv_norm) and un-rotated rope key (kv_raw tail). */
__global__ static void glm_store_compact_kv_kernel(
        void *kv_lora_cache, void *k_rope_cache, const float *kv_norm, const float *kv_raw,
        uint32_t pos0, uint32_t n_tokens, uint32_t cache_cap, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t qk_rope, int cache_f16) {
    uint32_t tok = blockIdx.x;
    uint32_t part = blockIdx.y;
    if (tok >= n_tokens) return;
    uint32_t pos = pos0 + tok;
    if (pos >= cache_cap) return;
    if (part == 0) {
        const float *src = kv_norm + (uint64_t)tok * kv_lora_dim;
        uint64_t base = (uint64_t)pos * kv_lora_dim;
        for (uint32_t i = threadIdx.x; i < kv_lora_dim; i += blockDim.x)
            glm_cache_store_dev(kv_lora_cache, base + i, src[i], cache_f16);
    } else {
        const float *src = kv_raw + (uint64_t)tok * kv_raw_dim + kv_lora_dim;
        uint64_t base = (uint64_t)pos * qk_rope;
        for (uint32_t i = threadIdx.x; i < qk_rope; i += blockDim.x)
            glm_cache_store_dev(k_rope_cache, base + i, src[i], cache_f16);
    }
}

extern "C" int ds4_gpu_glm_store_compact_kv_tensor(
        ds4_gpu_tensor *kv_lora_cache, ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *kv_norm, const ds4_gpu_tensor *kv_raw,
        uint32_t pos0, uint32_t n_tokens, uint32_t cache_cap, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t qk_rope, bool cache_f16) {
    if (!kv_lora_cache || !k_rope_cache || !kv_norm || !kv_raw || n_tokens == 0) return 0;
    dim3 grid(n_tokens, 2u, 1u);
    glm_store_compact_kv_kernel<<<grid, 256>>>(kv_lora_cache->ptr, k_rope_cache->ptr,
            (const float *)kv_norm->ptr, (const float *)kv_raw->ptr, pos0, n_tokens,
            cache_cap, kv_raw_dim, kv_lora_dim, qk_rope, cache_f16 ? 1 : 0);
    return cuda_ok(cudaGetLastError(), "glm store_compact_kv launch");
}

/* Fused: q_out = rms_norm(q)*qw (per token, q_n dims) and store compact kv
 * (latent normed with kv weight -> kv_lora_cache; rope tail -> k_rope_cache). */
__global__ static void glm_qkv_norm_store_kernel(
        float *q_out, const float *q, const float *qw, uint32_t q_n,
        void *kv_lora_cache, void *k_rope_cache, const float *kv_raw, const float *kvw,
        uint32_t pos0, uint32_t n_tokens, uint32_t cache_cap, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t qk_rope, int cache_f16, float eps) {
    uint32_t tok = blockIdx.x;
    uint32_t part = blockIdx.y; /* 0 = q norm, 1 = kv latent norm+store, 2 = rope store */
    if (tok >= n_tokens) return;
    __shared__ float sh[256];
    if (part == 0) {
        const float *src = q + (uint64_t)tok * q_n;
        float local = 0.0f;
        for (uint32_t i = threadIdx.x; i < q_n; i += blockDim.x) local += src[i] * src[i];
        float ss = glm_block_reduce_sum(local, sh);
        float scale = rsqrtf(ss / (float)q_n + eps);
        float *dst = q_out + (uint64_t)tok * q_n;
        for (uint32_t i = threadIdx.x; i < q_n; i += blockDim.x) dst[i] = src[i] * scale * qw[i];
    } else if (part == 1) {
        uint32_t pos = pos0 + tok;
        if (pos >= cache_cap) return;
        const float *src = kv_raw + (uint64_t)tok * kv_raw_dim;
        float local = 0.0f;
        for (uint32_t i = threadIdx.x; i < kv_lora_dim; i += blockDim.x) local += src[i] * src[i];
        float ss = glm_block_reduce_sum(local, sh);
        float scale = rsqrtf(ss / (float)kv_lora_dim + eps);
        uint64_t base = (uint64_t)pos * kv_lora_dim;
        for (uint32_t i = threadIdx.x; i < kv_lora_dim; i += blockDim.x)
            glm_cache_store_dev(kv_lora_cache, base + i, src[i] * scale * kvw[i], cache_f16);
    } else {
        uint32_t pos = pos0 + tok;
        if (pos >= cache_cap) return;
        const float *src = kv_raw + (uint64_t)tok * kv_raw_dim + kv_lora_dim;
        uint64_t base = (uint64_t)pos * qk_rope;
        for (uint32_t i = threadIdx.x; i < qk_rope; i += blockDim.x)
            glm_cache_store_dev(k_rope_cache, base + i, src[i], cache_f16);
    }
}

extern "C" int ds4_gpu_glm_qkv_norm_store_compact_kv_tensor(
        ds4_gpu_tensor *q_out, const ds4_gpu_tensor *q, const void *model_map,
        uint64_t model_size, uint64_t q_weight_offset, uint32_t q_n,
        ds4_gpu_tensor *kv_lora_cache, ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *kv_raw, uint64_t kv_weight_offset, uint32_t pos0,
        uint32_t n_tokens, uint32_t cache_cap, uint32_t kv_raw_dim, uint32_t kv_lora_dim,
        uint32_t qk_rope, bool cache_f16, float eps) {
    if (!q_out || !q || !model_map || !kv_lora_cache || !k_rope_cache || !kv_raw || n_tokens == 0 ||
        q_weight_offset > model_size || model_size - q_weight_offset < (uint64_t)q_n * sizeof(float) ||
        kv_weight_offset > model_size || model_size - kv_weight_offset < (uint64_t)kv_lora_dim * sizeof(float) ||
        q_out->bytes < (uint64_t)n_tokens * q_n * sizeof(float) ||
        q->bytes < (uint64_t)n_tokens * q_n * sizeof(float) ||
        kv_raw->bytes < (uint64_t)n_tokens * kv_raw_dim * sizeof(float)) return 0;
    const float *qw = (const float *)cuda_model_range_ptr(model_map, q_weight_offset, (uint64_t)q_n * sizeof(float), "glm_q_norm");
    const float *kvw = (const float *)cuda_model_range_ptr(model_map, kv_weight_offset, (uint64_t)kv_lora_dim * sizeof(float), "glm_kv_norm");
    if (!qw || !kvw) return 0;
    dim3 grid(n_tokens, 3u, 1u);
    glm_qkv_norm_store_kernel<<<grid, 256>>>((float *)q_out->ptr, (const float *)q->ptr, qw, q_n,
            kv_lora_cache->ptr, k_rope_cache->ptr, (const float *)kv_raw->ptr, kvw,
            pos0, n_tokens, cache_cap, kv_raw_dim, kv_lora_dim, qk_rope, cache_f16 ? 1 : 0, eps);
    return cuda_ok(cudaGetLastError(), "glm qkv_norm_store_compact_kv launch");
}

/* ------------------------------------------------------------------ */
/* Group 3: DSA lightning indexer                                      */
/* ------------------------------------------------------------------ */

/* Store one shared indexer key per token: mean-subtracted LayerNorm-style
 * normalization + affine (weight,bias) + FRONT rope (rot_dim) + store. */
__global__ static void glm_store_indexer_k_kernel(
        void *indexer_key_cache, const float *raw_k, const float *w, const float *bias,
        uint32_t pos0, uint32_t n_tokens, uint32_t cache_cap, uint32_t head_dim,
        uint32_t rot_dim, uint32_t n_ctx_orig, float eps, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow, int cache_f16) {
    uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    uint32_t pos = pos0 + tok;
    if (pos >= cache_cap) return;
    const float *src = raw_k + (uint64_t)tok * head_dim;
    __shared__ float sh[256];
    __shared__ float s_mean, s_inv;
    /* mean */
    float local = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) local += src[i];
    float sum = glm_block_reduce_sum(local, sh);
    if (threadIdx.x == 0) s_mean = sum / (float)head_dim;
    __syncthreads();
    /* variance */
    float lv = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float dv = src[i] - s_mean;
        lv += dv * dv;
    }
    float var = glm_block_reduce_sum(lv, sh);
    if (threadIdx.x == 0) s_inv = rsqrtf(var / (float)head_dim + eps);
    __syncthreads();
    /* affine-normalized value into shared scratch (reuse sh as the normed row
     * is small: head_dim <= 256 assumed) */
    __shared__ float xn[256];
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x)
        xn[i] = (src[i] - s_mean) * s_inv * w[i] + bias[i];
    __syncthreads();
    /* store with front rope */
    uint64_t base = (uint64_t)pos * head_dim;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float outv;
        if (i < rot_dim) {
            uint32_t pair = i & ~1u; /* even index of the pair */
            float co, si;
            glm_rope_cs_dev(pair, rot_dim, (float)pos, n_ctx_orig, freq_base, freq_scale,
                            ext_factor, attn_factor, beta_fast, beta_slow, &co, &si);
            float x0 = xn[pair], x1 = xn[pair + 1];
            outv = (i == pair) ? (x0 * co - x1 * si) : (x0 * si + x1 * co);
        } else {
            outv = xn[i];
        }
        glm_cache_store_dev(indexer_key_cache, base + i, outv, cache_f16);
    }
}

extern "C" int ds4_gpu_glm_store_indexer_k_tensor(
        ds4_gpu_tensor *indexer_key_cache, const ds4_gpu_tensor *raw_k, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint64_t bias_offset, uint32_t pos0,
        uint32_t n_tokens, uint32_t cache_cap, uint32_t head_dim, uint32_t rot_dim,
        uint32_t n_ctx_orig, float eps, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow, bool cache_f16) {
    if (!indexer_key_cache || !raw_k || !model_map || n_tokens == 0 || head_dim > 256u ||
        weight_offset > model_size || model_size - weight_offset < (uint64_t)head_dim * sizeof(float) ||
        bias_offset > model_size || model_size - bias_offset < (uint64_t)head_dim * sizeof(float) ||
        raw_k->bytes < (uint64_t)n_tokens * head_dim * sizeof(float)) return 0;
    const float *w = (const float *)cuda_model_range_ptr(model_map, weight_offset, (uint64_t)head_dim * sizeof(float), "glm_idx_w");
    const float *bias = (const float *)cuda_model_range_ptr(model_map, bias_offset, (uint64_t)head_dim * sizeof(float), "glm_idx_b");
    if (!w || !bias) return 0;
    glm_store_indexer_k_kernel<<<n_tokens, 256>>>(indexer_key_cache->ptr, (const float *)raw_k->ptr,
            w, bias, pos0, n_tokens, cache_cap, head_dim, rot_dim, n_ctx_orig, eps, freq_base,
            freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, cache_f16 ? 1 : 0);
    return cuda_ok(cudaGetLastError(), "glm store_indexer_k launch");
}

/* score[s] = sum_h max(scale * (q[h] . key_cache[s]), 0) * weights[h].
 * One block per (row, token); blockDim.x threads cooperate per head. */
__global__ static void glm_indexer_scores_kernel(
        float *scores, const float *q, const float *weights, const void *indexer_key_cache,
        uint32_t n_rows, uint32_t n_tokens, uint32_t pos0, uint32_t n_head, uint32_t head_dim,
        float scale, int cache_f16, int causal) {
    uint32_t row = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (row >= n_rows || tok >= n_tokens) return;
    float *scores_row = scores + (uint64_t)tok * n_rows;
    if (causal) {
        uint32_t visible = pos0 + tok + 1u;
        if (row >= visible) { if (threadIdx.x == 0) scores_row[row] = -INFINITY; return; }
    }
    const float *qt = q + (uint64_t)tok * n_head * head_dim;
    const float *wt = weights + (uint64_t)tok * n_head;
    const void *key = (const char *)indexer_key_cache;
    uint64_t kbase = (uint64_t)row * head_dim;
    /* each thread accumulates over a strided subset of heads */
    float acc = 0.0f;
    for (uint32_t h = threadIdx.x; h < n_head; h += blockDim.x) {
        const float *qh = qt + (uint64_t)h * head_dim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < head_dim; d++)
            dot += qh[d] * glm_cache_load_dev(key, kbase + d, cache_f16);
        float v = scale * dot;
        acc += fmaxf(v, 0.0f) * wt[h];
    }
    __shared__ float sh[128];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) scores_row[row] = sh[0];
}

extern "C" int ds4_gpu_glm_indexer_score_one_tensor(
        ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache, uint32_t n_rows, uint32_t n_head,
        uint32_t head_dim, float scale, bool cache_f16) {
    if (!scores || !q || !weights || !indexer_key_cache || n_rows == 0 ||
        scores->bytes < (uint64_t)n_rows * sizeof(float) ||
        q->bytes < (uint64_t)n_head * head_dim * sizeof(float) ||
        weights->bytes < (uint64_t)n_head * sizeof(float)) return 0;
    dim3 grid(n_rows, 1u, 1u);
    glm_indexer_scores_kernel<<<grid, 128>>>((float *)scores->ptr, (const float *)q->ptr,
            (const float *)weights->ptr, indexer_key_cache->ptr, n_rows, 1u, 0u, n_head,
            head_dim, scale, cache_f16 ? 1 : 0, 0);
    return cuda_ok(cudaGetLastError(), "glm indexer_score_one launch");
}

extern "C" int ds4_gpu_glm_indexer_scores_batch_tensor(
        ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache, uint32_t n_rows, uint32_t n_tokens,
        uint32_t pos0, uint32_t n_head, uint32_t head_dim, float scale, bool cache_f16) {
    if (!scores || !q || !weights || !indexer_key_cache || n_rows == 0 || n_tokens == 0 ||
        scores->bytes < (uint64_t)n_tokens * n_rows * sizeof(float) ||
        q->bytes < (uint64_t)n_tokens * n_head * head_dim * sizeof(float) ||
        weights->bytes < (uint64_t)n_tokens * n_head * sizeof(float)) return 0;
    dim3 grid(n_rows, n_tokens, 1u);
    glm_indexer_scores_kernel<<<grid, 128>>>((float *)scores->ptr, (const float *)q->ptr,
            (const float *)weights->ptr, indexer_key_cache->ptr, n_rows, n_tokens, pos0, n_head,
            head_dim, scale, cache_f16 ? 1 : 0, 1);
    return cuda_ok(cudaGetLastError(), "glm indexer_scores_batch launch");
}

/* Fill selected index buffers with a contiguous (causal) range. */
__global__ static void glm_fill_selected_range_kernel(int32_t *selected, uint32_t n_selected) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_selected) selected[i] = (int32_t)i;
}

extern "C" int ds4_gpu_glm_fill_selected_range_tensor(ds4_gpu_tensor *selected, uint32_t n_selected) {
    if (!selected || selected->bytes < (uint64_t)n_selected * sizeof(int32_t)) return 0;
    if (n_selected == 0) return 1;
    glm_fill_selected_range_kernel<<<(n_selected + 255u) / 256u, 256>>>((int32_t *)selected->ptr, n_selected);
    return cuda_ok(cudaGetLastError(), "glm fill_selected_range launch");
}

__global__ static void glm_fill_selected_range_batch_kernel(
        int32_t *selected, uint32_t n_tokens, uint32_t pos0, uint32_t n_selected, uint32_t pad_row) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)n_tokens * n_selected;
    if (gid >= total) return;
    uint32_t tok = (uint32_t)(gid / n_selected);
    uint32_t slot = (uint32_t)(gid - (uint64_t)tok * n_selected);
    uint32_t visible = pos0 + tok + 1u;
    selected[gid] = (slot < visible) ? (int32_t)slot : (int32_t)pad_row;
}

extern "C" int ds4_gpu_glm_fill_selected_range_batch_tensor(
        ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t pos0, uint32_t n_selected, uint32_t pad_row) {
    if (!selected || n_tokens == 0 ||
        selected->bytes < (uint64_t)n_tokens * n_selected * sizeof(int32_t)) return 0;
    uint64_t total = (uint64_t)n_tokens * n_selected;
    glm_fill_selected_range_batch_kernel<<<(total + 255u) / 256u, 256>>>((int32_t *)selected->ptr, n_tokens, pos0, n_selected, pad_row);
    return cuda_ok(cudaGetLastError(), "glm fill_selected_range_batch launch");
}

/* ------------------------------------------------------------------ */
/* Group 4: dense (full / flash) MLA attention                         */
/* ------------------------------------------------------------------ */

/* Build the dense per-head key/value caches for full attention.
 * key_cache[t,h] = concat(k_nope[t,h] (qk_nope), rope(k_rope_shared) (qk_rope)).
 * value_cache[t,h] = value[t,h] (value_dim). Rope applied here at write time. */
__global__ static void glm_build_kv_cache_kernel(
        void *key_cache, void *value_cache, const float *kv_raw, const float *k_nope,
        const float *value, uint32_t pos0, uint32_t n_tokens, uint32_t cache_cap,
        uint32_t n_head, uint32_t kv_raw_dim, uint32_t kv_lora_dim, uint32_t qk_nope,
        uint32_t qk_rope, uint32_t value_dim, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast,
        float beta_slow, int cache_f16) {
    uint32_t head = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (head >= n_head || tok >= n_tokens) return;
    uint32_t pos = pos0 + tok;
    if (pos >= cache_cap) return;
    uint32_t qk_dim = qk_nope + qk_rope;
    uint64_t kbase = ((uint64_t)pos * n_head + head) * qk_dim;
    uint64_t vbase = ((uint64_t)pos * n_head + head) * value_dim;
    const float *knope = k_nope + ((uint64_t)tok * n_head + head) * qk_nope;
    const float *val = value + ((uint64_t)tok * n_head + head) * value_dim;
    const float *rope_src = kv_raw + (uint64_t)tok * kv_raw_dim + kv_lora_dim;
    for (uint32_t d = threadIdx.x; d < qk_dim; d += blockDim.x) {
        float outv;
        if (d < qk_nope) {
            outv = knope[d];
        } else {
            uint32_t r = d - qk_nope;
            uint32_t pair = r & ~1u;
            float co, si;
            glm_rope_cs_dev(pair, qk_rope, (float)pos, n_ctx_orig, freq_base, freq_scale,
                            ext_factor, attn_factor, beta_fast, beta_slow, &co, &si);
            float x0 = rope_src[pair], x1 = rope_src[pair + 1];
            outv = (r == pair) ? (x0 * co - x1 * si) : (x0 * si + x1 * co);
        }
        glm_cache_store_dev(key_cache, kbase + d, outv, cache_f16);
    }
    for (uint32_t d = threadIdx.x; d < value_dim; d += blockDim.x)
        glm_cache_store_dev(value_cache, vbase + d, val[d], cache_f16);
}

static int glm_build_kv_cache_impl(
        ds4_gpu_tensor *key_cache, ds4_gpu_tensor *value_cache, const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope, const ds4_gpu_tensor *value, uint32_t pos0,
        uint32_t n_tokens, uint32_t cache_cap, uint32_t n_head, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope, uint32_t value_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow, bool cache_f16) {
    if (!key_cache || !value_cache || !kv_raw || !k_nope || !value || n_tokens == 0) return 0;
    uint32_t qk_dim = qk_nope + qk_rope;
    dim3 grid(n_head, n_tokens, 1u);
    uint32_t block = qk_dim > 256u ? 256u : ((qk_dim + 31u) & ~31u);
    if (block == 0) block = 32u;
    glm_build_kv_cache_kernel<<<grid, block>>>(key_cache->ptr, value_cache->ptr,
            (const float *)kv_raw->ptr, (const float *)k_nope->ptr, (const float *)value->ptr,
            pos0, n_tokens, cache_cap, n_head, kv_raw_dim, kv_lora_dim, qk_nope, qk_rope,
            value_dim, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
            beta_slow, cache_f16 ? 1 : 0);
    return cuda_ok(cudaGetLastError(), "glm build_kv_cache launch");
}

extern "C" int ds4_gpu_glm_build_kv_cache_tensor(
        ds4_gpu_tensor *key_cache, ds4_gpu_tensor *value_cache, const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope, const ds4_gpu_tensor *value, uint32_t pos0,
        uint32_t n_tokens, uint32_t cache_cap, uint32_t n_head, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope, uint32_t value_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow, bool cache_f16) {
    return glm_build_kv_cache_impl(key_cache, value_cache, kv_raw, k_nope, value, pos0, n_tokens,
            cache_cap, n_head, kv_raw_dim, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, cache_f16);
}

extern "C" int ds4_gpu_glm_build_kv_cache_flash_tensor(
        ds4_gpu_tensor *key_cache, ds4_gpu_tensor *value_cache, const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope, const ds4_gpu_tensor *value, uint32_t pos0,
        uint32_t n_tokens, uint32_t cache_cap, uint32_t n_head, uint32_t kv_raw_dim,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope, uint32_t value_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow, bool cache_f16) {
    /* The persistent cache write is identical to the non-flash variant; the
     * CUDA attention path reads the persistent caches directly (no separate
     * transposed f16 staging buffer is needed). */
    return glm_build_kv_cache_impl(key_cache, value_cache, kv_raw, k_nope, value, pos0, n_tokens,
            cache_cap, n_head, kv_raw_dim, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, cache_f16);
}

/* Dense causal MLA attention over the per-head key/value caches.
 * One block per (head, token); thread d owns output dim d and key/value elem d.
 * Online softmax over visible keys. scale = 1/sqrt(qk_dim). */
__global__ static void glm_attention_full_kernel(
        float *heads, const float *q, const void *key_cache, const void *value_cache,
        uint32_t pos0, uint32_t n_tokens, uint32_t cache_len, uint32_t cache_cap,
        uint32_t n_head, uint32_t qk_dim, uint32_t value_dim, int cache_f16, float scale) {
    uint32_t head = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (head >= n_head || tok >= n_tokens) return;
    uint32_t d = threadIdx.x; /* blockDim.x == qk_dim (== value_dim == 256) */
    uint32_t visible = pos0 + tok + 1u;
    if (visible > cache_len) visible = cache_len;
    const float *qrow = q + ((uint64_t)tok * n_head + head) * qk_dim;
    __shared__ float sh[256];
    __shared__ float s_score, s_m, s_l;
    float qd = qrow[d];
    float acc = 0.0f;
    if (threadIdx.x == 0) { s_m = -INFINITY; s_l = 0.0f; }
    __syncthreads();
    for (uint32_t s = 0; s < visible; s++) {
        uint64_t kbase = ((uint64_t)s * n_head + head) * qk_dim;
        float partial = qd * glm_cache_load_dev(key_cache, kbase + d, cache_f16);
        /* reduce partial across the block */
        sh[threadIdx.x] = partial;
        __syncthreads();
        for (uint32_t r = blockDim.x >> 1; r > 0; r >>= 1) {
            if (threadIdx.x < r) sh[threadIdx.x] += sh[threadIdx.x + r];
            __syncthreads();
        }
        if (threadIdx.x == 0) s_score = sh[0] * scale;
        __syncthreads();
        float score = s_score;
        float m_old = s_m;
        float m_new = fmaxf(m_old, score);
        float corr = __expf(m_old - m_new);
        float p = __expf(score - m_new);
        uint64_t vbase = ((uint64_t)s * n_head + head) * value_dim;
        float vv = (d < value_dim) ? glm_cache_load_dev(value_cache, vbase + d, cache_f16) : 0.0f;
        acc = acc * corr + p * vv;
        if (threadIdx.x == 0) { s_l = s_l * corr + p; s_m = m_new; }
        __syncthreads();
    }
    float denom = fmaxf(s_l, 1.0e-20f);
    if (d < value_dim) heads[((uint64_t)tok * n_head + head) * value_dim + d] = acc / denom;
}

static int glm_attention_full_impl(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache, uint32_t pos0, uint32_t n_tokens, uint32_t cache_len,
        uint32_t cache_cap, uint32_t n_head, uint32_t qk_dim, uint32_t value_dim, bool cache_f16) {
    if (!heads || !q || !key_cache || !value_cache || n_tokens == 0 || qk_dim > 256u ||
        heads->bytes < (uint64_t)n_tokens * n_head * value_dim * sizeof(float) ||
        q->bytes < (uint64_t)n_tokens * n_head * qk_dim * sizeof(float)) return 0;
    dim3 grid(n_head, n_tokens, 1u);
    float scale = 1.0f / sqrtf((float)qk_dim);
    glm_attention_full_kernel<<<grid, qk_dim>>>((float *)heads->ptr, (const float *)q->ptr,
            key_cache->ptr, value_cache->ptr, pos0, n_tokens, cache_len, cache_cap, n_head,
            qk_dim, value_dim, cache_f16 ? 1 : 0, scale);
    return cuda_ok(cudaGetLastError(), "glm attention_full launch");
}

extern "C" int ds4_gpu_glm_attention_full_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache, uint32_t pos0, uint32_t n_tokens, uint32_t cache_len,
        uint32_t cache_cap, uint32_t n_head, uint32_t qk_dim, uint32_t value_dim, bool cache_f16) {
    return glm_attention_full_impl(heads, q, key_cache, value_cache, pos0, n_tokens, cache_len,
            cache_cap, n_head, qk_dim, value_dim, cache_f16);
}

extern "C" int ds4_gpu_glm_attention_flash_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache, uint32_t pos0, uint32_t n_tokens, uint32_t cache_len,
        uint32_t cache_cap, uint32_t n_head, uint32_t qk_dim, uint32_t value_dim, bool cache_f16) {
    /* correctness-first: identical online-softmax result as the full path. */
    return glm_attention_full_impl(heads, q, key_cache, value_cache, pos0, n_tokens, cache_len,
            cache_cap, n_head, qk_dim, value_dim, cache_f16);
}

extern "C" int ds4_gpu_glm_attention_flash_staged_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache, uint32_t pos0, uint32_t n_tokens, uint32_t cache_len,
        uint32_t cache_cap, uint32_t n_head, uint32_t qk_dim, uint32_t value_dim, bool cache_f16) {
    return glm_attention_full_impl(heads, q, key_cache, value_cache, pos0, n_tokens, cache_len,
            cache_cap, n_head, qk_dim, value_dim, cache_f16);
}

/* ------------------------------------------------------------------ */
/* Group 5: indexed (absorbed-MLA) sparse attention                    */
/* ------------------------------------------------------------------ */

/* Compute the aggregated latent (lora_sum, length kv_lora_dim) for one
 * (head, token) over `n_rows` score entries.  rows==NULL => causal identity
 * (row index == position s).  Uses dynamic shared memory laid out as
 * [scores(n_rows)][lora_sum(kv_lora_dim)][reduce(blockDim.x)].
 * Returns via lora_sum (shared). */
__device__ static void glm_indexed_lora_core(
        float *scores, float *lora_sum, float *sh, const float *qh, const float *low,
        const void *kv_lora_cache, const void *k_rope_cache, const int32_t *rows,
        uint32_t n_rows, uint32_t cache_cap, int cache_f16, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_rope, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast,
        float beta_slow, float scale) {
    /* Phase 1: scores */
    for (uint32_t s = threadIdx.x; s < n_rows; s += blockDim.x) {
        int32_t row = rows ? rows[s] : (int32_t)s;
        if (row < 0 || (uint32_t)row >= cache_cap) { scores[s] = -INFINITY; continue; }
        const void *kl = kv_lora_cache;
        uint64_t lbase = (uint64_t)row * kv_lora_dim;
        float dot = 0.0f;
        for (uint32_t j = 0; j < kv_lora_dim; j++)
            dot += low[j] * glm_cache_load_dev(kl, lbase + j, cache_f16);
        uint64_t rbase = (uint64_t)row * qk_rope;
        for (uint32_t r = 0; r < qk_rope; r += 2u) {
            float co, si;
            glm_rope_cs_dev(r, qk_rope, (float)row, n_ctx_orig, freq_base, freq_scale,
                            ext_factor, attn_factor, beta_fast, beta_slow, &co, &si);
            float k0 = glm_cache_load_dev(k_rope_cache, rbase + r, cache_f16);
            float k1 = glm_cache_load_dev(k_rope_cache, rbase + r + 1u, cache_f16);
            float y0 = k0 * co - k1 * si;
            float y1 = k0 * si + k1 * co;
            dot += qh[qk_nope + r] * y0 + qh[qk_nope + r + 1u] * y1;
        }
        scores[s] = dot * scale;
    }
    __syncthreads();
    /* Phase 2: max + softmax denom */
    float lmax = -INFINITY;
    for (uint32_t s = threadIdx.x; s < n_rows; s += blockDim.x) lmax = fmaxf(lmax, scores[s]);
    float gmax = glm_block_reduce_max(lmax, sh);
    float lsum = 0.0f;
    for (uint32_t s = threadIdx.x; s < n_rows; s += blockDim.x) {
        float p = __expf(scores[s] - gmax);
        scores[s] = p;
        lsum += p;
    }
    float denom = glm_block_reduce_sum(lsum, sh);
    denom = fmaxf(denom, 1.0e-20f);
    __syncthreads();
    /* Phase 3: aggregate latent */
    for (uint32_t j = threadIdx.x; j < kv_lora_dim; j += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_rows; s++) {
            int32_t row = rows ? rows[s] : (int32_t)s;
            if (row < 0 || (uint32_t)row >= cache_cap) continue;
            acc += scores[s] * glm_cache_load_dev(kv_lora_cache, (uint64_t)row * kv_lora_dim + j, cache_f16);
        }
        lora_sum[j] = acc / denom;
    }
    __syncthreads();
}

/* Plain indexed attention (decode + batch): aggregates latent then projects
 * to per-head values via the Q8_0 value weight. */
__global__ static void glm_attention_indexed_kernel(
        float *heads, const float *q, const float *qk_low, const void *kv_lora_cache,
        const void *k_rope_cache, const unsigned char *value_w, const int32_t *selected,
        uint32_t n_tokens, uint32_t n_selected, uint32_t cache_cap, int cache_f16,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope,
        uint32_t qk_dim, uint32_t value_dim, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast,
        float beta_slow, float scale) {
    uint32_t head = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (head >= n_head || tok >= n_tokens) return;
    extern __shared__ float smem[];
    float *scores = smem;
    float *lora_sum = smem + n_selected;
    float *sh = lora_sum + kv_lora_dim;
    const float *qh = q + ((uint64_t)tok * n_head + head) * qk_dim;
    const float *low = qk_low + ((uint64_t)tok * n_head + head) * kv_lora_dim;
    const int32_t *rows = selected + (uint64_t)tok * n_selected;
    glm_indexed_lora_core(scores, lora_sum, sh, qh, low, kv_lora_cache, k_rope_cache, rows,
            n_selected, cache_cap, cache_f16, kv_lora_dim, qk_nope, qk_rope, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, scale);
    /* Phase 4: value projection heads[d] = sum_j W(head,d,j) * lora_sum[j] */
    uint64_t row_bytes = (uint64_t)((kv_lora_dim + 31u) / 32u) * 34u;
    float *dst = heads + ((uint64_t)tok * n_head + head) * value_dim;
    for (uint32_t d = threadIdx.x; d < value_dim; d += blockDim.x) {
        const unsigned char *wr = value_w + ((uint64_t)head * value_dim + d) * row_bytes;
        dst[d] = glm_q8_0_dot_f32_dev(wr, lora_sum, kv_lora_dim);
    }
}

static int glm_attention_indexed_impl(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const ds4_gpu_tensor *k_rope_cache,
        const void *model_map, uint64_t model_size, uint64_t value_weight_offset,
        const ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_selected,
        uint32_t cache_cap, bool cache_f16, uint32_t n_head, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_rope, uint32_t value_dim, uint32_t n_ctx_orig,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float beta_fast, float beta_slow) {
    if (!heads || !q || !qk_low || !kv_lora_cache || !k_rope_cache || !model_map || !selected ||
        n_tokens == 0 || n_selected == 0 ||
        heads->bytes < (uint64_t)n_tokens * n_head * value_dim * sizeof(float)) return 0;
    uint32_t qk_dim = qk_nope + qk_rope;
    uint64_t row_bytes = (uint64_t)((kv_lora_dim + 31u) / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)n_head * value_dim * row_bytes;
    if (value_weight_offset > model_size || weight_bytes > model_size - value_weight_offset) return 0;
    const unsigned char *vw = (const unsigned char *)cuda_model_range_ptr(model_map, value_weight_offset, weight_bytes, "glm_idx_value");
    if (!vw) return 0;
    dim3 grid(n_head, n_tokens, 1u);
    uint32_t block = 256u;
    size_t shbytes = ((size_t)n_selected + kv_lora_dim + block) * sizeof(float);
    float scale = 1.0f / sqrtf((float)qk_dim);
    glm_attention_indexed_kernel<<<grid, block, shbytes>>>((float *)heads->ptr, (const float *)q->ptr,
            (const float *)qk_low->ptr, kv_lora_cache->ptr, k_rope_cache->ptr, vw,
            (const int32_t *)selected->ptr, n_tokens, n_selected, cache_cap, cache_f16 ? 1 : 0,
            n_head, kv_lora_dim, qk_nope, qk_rope, qk_dim, value_dim, n_ctx_orig, freq_base,
            freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, scale);
    return cuda_ok(cudaGetLastError(), "glm attention_indexed launch");
}

extern "C" int ds4_gpu_glm_attention_indexed_decode_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const ds4_gpu_tensor *k_rope_cache,
        const void *model_map, uint64_t model_size, uint64_t value_weight_offset,
        const ds4_gpu_tensor *selected, uint32_t n_selected, uint32_t cache_cap, bool cache_f16,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope,
        uint32_t value_dim, uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    return glm_attention_indexed_impl(heads, q, qk_low, kv_lora_cache, k_rope_cache, model_map,
            model_size, value_weight_offset, selected, 1u, n_selected, cache_cap, cache_f16,
            n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
}

extern "C" int ds4_gpu_glm_attention_indexed_batch_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const ds4_gpu_tensor *k_rope_cache,
        const void *model_map, uint64_t model_size, uint64_t value_weight_offset,
        const ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_selected,
        uint32_t cache_cap, bool cache_f16, uint32_t n_head, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_rope, uint32_t value_dim, uint32_t n_ctx_orig,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float beta_fast, float beta_slow) {
    return glm_attention_indexed_impl(heads, q, qk_low, kv_lora_cache, k_rope_cache, model_map,
            model_size, value_weight_offset, selected, n_tokens, n_selected, cache_cap, cache_f16,
            n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
}

/* LoRA variants: emit the aggregated latent (kv_lora_dim) directly; a separate
 * value-projection pass turns it into per-head values. */
__global__ static void glm_attention_indexed_lora_kernel(
        float *lora_out, const float *q, const float *qk_low, const void *kv_lora_cache,
        const void *k_rope_cache, const int32_t *selected, uint32_t n_tokens, uint32_t pos0,
        uint32_t n_selected, uint32_t cache_cap, int cache_f16, uint32_t n_head,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope, uint32_t qk_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow, float scale, int causal) {
    uint32_t head = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (head >= n_head || tok >= n_tokens) return;
    extern __shared__ float smem[];
    float *scores = smem;
    float *lora_sum = smem + n_selected;
    float *sh = lora_sum + kv_lora_dim;
    const float *qh = q + ((uint64_t)tok * n_head + head) * qk_dim;
    const float *low = qk_low + ((uint64_t)tok * n_head + head) * kv_lora_dim;
    const int32_t *rows;
    uint32_t n_rows;
    if (causal) {
        rows = NULL;
        uint32_t visible = pos0 + tok + 1u;
        n_rows = visible < n_selected ? visible : n_selected;
    } else {
        rows = selected + (uint64_t)tok * n_selected;
        n_rows = n_selected;
    }
    glm_indexed_lora_core(scores, lora_sum, sh, qh, low, kv_lora_cache, k_rope_cache, rows,
            n_rows, cache_cap, cache_f16, kv_lora_dim, qk_nope, qk_rope, n_ctx_orig, freq_base,
            freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, scale);
    float *dst = lora_out + ((uint64_t)tok * n_head + head) * kv_lora_dim;
    for (uint32_t j = threadIdx.x; j < kv_lora_dim; j += blockDim.x) dst[j] = lora_sum[j];
}

static int glm_attention_indexed_lora_impl(
        ds4_gpu_tensor *lora_out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t pos0, uint32_t n_selected,
        uint32_t cache_cap, bool cache_f16, uint32_t n_head, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_rope, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast,
        float beta_slow, int causal) {
    if (!lora_out || !q || !qk_low || !kv_lora_cache || !k_rope_cache || n_tokens == 0 ||
        n_selected == 0 || (!causal && !selected) ||
        lora_out->bytes < (uint64_t)n_tokens * n_head * kv_lora_dim * sizeof(float)) return 0;
    uint32_t qk_dim = qk_nope + qk_rope;
    dim3 grid(n_head, n_tokens, 1u);
    uint32_t block = 256u;
    size_t shbytes = ((size_t)n_selected + kv_lora_dim + block) * sizeof(float);
    float scale = 1.0f / sqrtf((float)qk_dim);
    glm_attention_indexed_lora_kernel<<<grid, block, shbytes>>>((float *)lora_out->ptr,
            (const float *)q->ptr, (const float *)qk_low->ptr, kv_lora_cache->ptr,
            k_rope_cache->ptr, selected ? (const int32_t *)selected->ptr : NULL, n_tokens, pos0,
            n_selected, cache_cap, cache_f16 ? 1 : 0, n_head, kv_lora_dim, qk_nope, qk_rope,
            qk_dim, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
            beta_slow, scale, causal);
    return cuda_ok(cudaGetLastError(), "glm attention_indexed_lora launch");
}

extern "C" int ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(
        ds4_gpu_tensor *lora_out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const ds4_gpu_tensor *k_rope_cache,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_selected, uint32_t cache_cap, bool cache_f16,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_rope,
        uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow) {
    return glm_attention_indexed_lora_impl(lora_out, q, qk_low, kv_lora_cache, k_rope_cache, NULL,
            n_tokens, pos0, n_selected, cache_cap, cache_f16, n_head, kv_lora_dim, qk_nope,
            qk_rope, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
            beta_slow, 1);
}

extern "C" int ds4_gpu_glm_attention_indexed_batch_lora_valid_tensor(
        ds4_gpu_tensor *lora_out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_selected,
        uint32_t cache_cap, bool cache_f16, uint32_t n_head, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_rope, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    return glm_attention_indexed_lora_impl(lora_out, q, qk_low, kv_lora_cache, k_rope_cache,
            selected, n_tokens, 0u, n_selected, cache_cap, cache_f16, n_head, kv_lora_dim,
            qk_nope, qk_rope, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor,
            beta_fast, beta_slow, 0);
}

/* ------------------------------------------------------------------ */
/* Group 6: router select + routed MoE + expert cache                  */
/* ------------------------------------------------------------------ */

/* GLM router: per-expert sigmoid gating; bias steers selection only; final
 * weights = probs[selected]/sum * expert_weight_scale (sum floored at fp16 min). */
__global__ static void glm_router_select_kernel(
        int32_t *selected, float *weights, float *probs, const float *bias,
        const float *logits, uint32_t n_expert, uint32_t n_expert_used,
        float expert_weight_scale, uint32_t n_tokens) {
    uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    __shared__ float sprobs[256];
    __shared__ float ssel[256];
    const float *lg = logits + (uint64_t)tok * n_expert;
    for (uint32_t i = threadIdx.x; i < n_expert; i += blockDim.x) {
        float p = glm_sigmoid_dev(lg[i]);
        sprobs[i] = p;
        ssel[i] = p + bias[i];
        if (probs) probs[(uint64_t)tok * n_expert + i] = p;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t idx[16];
        float best[16];
        uint32_t k = n_expert_used > 16u ? 16u : n_expert_used;
        for (uint32_t j = 0; j < k; j++) { idx[j] = -1; best[j] = -INFINITY; }
        for (uint32_t i = 0; i < n_expert; i++) {
            float v = ssel[i];
            /* insert into descending top-k (ties: first-seen wins via strict >) */
            for (uint32_t j = 0; j < k; j++) {
                if (v > best[j]) {
                    for (uint32_t m = k - 1u; m > j; m--) { best[m] = best[m - 1u]; idx[m] = idx[m - 1u]; }
                    best[j] = v; idx[j] = (int32_t)i;
                    break;
                }
            }
        }
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) sum += (idx[j] >= 0) ? sprobs[idx[j]] : 0.0f;
        sum = fmaxf(sum, 6.103515625e-5f); /* 2^-14 */
        int32_t *sel_out = selected + (uint64_t)tok * n_expert_used;
        float *w_out = weights + (uint64_t)tok * n_expert_used;
        for (uint32_t j = 0; j < k; j++) {
            sel_out[j] = idx[j];
            w_out[j] = ((idx[j] >= 0) ? sprobs[idx[j]] : 0.0f) / sum * expert_weight_scale;
        }
    }
}

extern "C" int ds4_gpu_glm_router_select_batch_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        const ds4_gpu_tensor *logits, uint32_t n_expert, uint32_t n_expert_used,
        float expert_weight_scale, uint32_t n_tokens) {
    if (!selected || !weights || !logits || !model_map || n_tokens == 0 ||
        n_expert == 0 || n_expert > 256u || n_expert_used == 0 || n_expert_used > 16u ||
        bias_offset > model_size || model_size - bias_offset < (uint64_t)n_expert * sizeof(float) ||
        logits->bytes < (uint64_t)n_tokens * n_expert * sizeof(float) ||
        selected->bytes < (uint64_t)n_tokens * n_expert_used * sizeof(int32_t) ||
        weights->bytes < (uint64_t)n_tokens * n_expert_used * sizeof(float)) return 0;
    const float *bias = (const float *)cuda_model_range_ptr(model_map, bias_offset, (uint64_t)n_expert * sizeof(float), "glm_router_bias");
    if (!bias) return 0;
    glm_router_select_kernel<<<n_tokens, 256>>>((int32_t *)selected->ptr, (float *)weights->ptr,
            probs ? (float *)probs->ptr : NULL, bias, (const float *)logits->ptr, n_expert,
            n_expert_used, expert_weight_scale, n_tokens);
    return cuda_ok(cudaGetLastError(), "glm router_select_batch launch");
}

extern "C" int ds4_gpu_glm_router_select_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        const ds4_gpu_tensor *logits, uint32_t n_expert, uint32_t n_expert_used,
        float expert_weight_scale) {
    return ds4_gpu_glm_router_select_batch_tensor(selected, weights, probs, model_map, model_size,
            bias_offset, logits, n_expert, n_expert_used, expert_weight_scale, 1u);
}

/* Routed MoE mid: mid[tok,e,row] = silu(gate)*up*expert_weight[tok,e]. */
__global__ static void glm_routed_moe_mid_kernel(
        float *mid, const char *gate_base, const char *up_base, uint32_t gate_type, uint32_t up_type,
        uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t up_expert_bytes,
        uint64_t up_row_bytes, const float *x, const int32_t *selected, const float *weights,
        uint32_t n_tokens, uint32_t n_total_expert, uint32_t n_expert, uint32_t expert_in_dim,
        uint32_t expert_mid_dim, uint64_t mid_token_stride) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)n_tokens * n_expert * expert_mid_dim;
    if (gid >= total) return;
    uint32_t row = (uint32_t)(gid % expert_mid_dim);
    uint64_t tmp = gid / expert_mid_dim;
    uint32_t e = (uint32_t)(tmp % n_expert);
    uint32_t tok = (uint32_t)(tmp / n_expert);
    float outv = 0.0f;
    int32_t sel = selected[(uint64_t)tok * n_expert + e];
    if (sel >= 0 && (uint32_t)sel < n_total_expert) {
        const float *xr = x + (uint64_t)tok * expert_in_dim;
        uint32_t nb = expert_in_dim / CUDA_QK_K;
        const char *gr = gate_base + (uint64_t)sel * gate_expert_bytes + (uint64_t)row * gate_row_bytes;
        const char *ur = up_base + (uint64_t)sel * up_expert_bytes + (uint64_t)row * up_row_bytes;
        float gate = glm_expert_dot_f32_dev(gr, gate_type, xr, nb);
        float up = glm_expert_dot_f32_dev(ur, up_type, xr, nb);
        float w = weights[(uint64_t)tok * n_expert + e];
        outv = glm_silu_dev(gate) * up * w;
    }
    mid[(uint64_t)tok * mid_token_stride + (uint64_t)e * expert_mid_dim + row] = outv;
}

/* Routed MoE down: out[tok,row] = sum_e dot(down_row(sel_e,row), mid[tok,e,*]). */
__global__ static void glm_routed_moe_down_kernel(
        float *out, const char *down_base, uint32_t down_type, uint64_t down_expert_bytes,
        uint64_t down_row_bytes, const float *mid, const int32_t *selected, uint32_t n_tokens,
        uint32_t n_total_expert, uint32_t n_expert, uint32_t expert_mid_dim, uint32_t out_dim,
        uint64_t mid_token_stride) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)n_tokens * out_dim;
    if (gid >= total) return;
    uint32_t row = (uint32_t)(gid % out_dim);
    uint32_t tok = (uint32_t)(gid / out_dim);
    uint32_t nb = expert_mid_dim / CUDA_QK_K;
    float acc = 0.0f;
    for (uint32_t e = 0; e < n_expert; e++) {
        int32_t sel = selected[(uint64_t)tok * n_expert + e];
        if (sel < 0 || (uint32_t)sel >= n_total_expert) continue;
        const char *dr = down_base + (uint64_t)sel * down_expert_bytes + (uint64_t)row * down_row_bytes;
        const float *midp = mid + (uint64_t)tok * mid_token_stride + (uint64_t)e * expert_mid_dim;
        acc += glm_expert_dot_f32_dev(dr, down_type, midp, nb);
    }
    out[(uint64_t)tok * out_dim + row] = acc;
}

static int glm_routed_moe_impl(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset, uint32_t gate_type,
        uint32_t up_type, uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
        uint64_t up_expert_bytes, uint64_t up_row_bytes, uint64_t down_expert_bytes,
        uint64_t down_row_bytes, uint32_t expert_in_dim, uint32_t expert_mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert,
        uint32_t n_expert, const ds4_gpu_tensor *x, uint32_t n_tokens, uint64_t mid_token_stride) {
    if (!out || !mid || !model_map || !selected || !weights || !x || n_tokens == 0 ||
        n_total_expert == 0 || n_expert == 0 ||
        expert_in_dim % CUDA_QK_K != 0 || expert_mid_dim % CUDA_QK_K != 0 ||
        gate_offset > model_size || up_offset > model_size || down_offset > model_size ||
        x->bytes < (uint64_t)n_tokens * expert_in_dim * sizeof(float) ||
        selected->bytes < (uint64_t)n_tokens * n_expert * sizeof(int32_t) ||
        weights->bytes < (uint64_t)n_tokens * n_expert * sizeof(float) ||
        out->bytes < (uint64_t)n_tokens * out_dim * sizeof(float) ||
        mid->bytes < (uint64_t)n_tokens * mid_token_stride * sizeof(float)) return 0;
    const uint64_t gate_bytes = (uint64_t)n_total_expert * gate_expert_bytes;
    const uint64_t up_bytes = (uint64_t)n_total_expert * up_expert_bytes;
    const uint64_t down_bytes = (uint64_t)n_total_expert * down_expert_bytes;
    if (gate_bytes > model_size - gate_offset || up_bytes > model_size - up_offset ||
        down_bytes > model_size - down_offset) return 0;
    const char *gate_w = cuda_model_range_ptr(model_map, gate_offset, gate_bytes, "glm_moe_gate");
    const char *up_w = cuda_model_range_ptr(model_map, up_offset, up_bytes, "glm_moe_up");
    const char *down_w = cuda_model_range_ptr(model_map, down_offset, down_bytes, "glm_moe_down");
    if (!gate_w || !up_w || !down_w) return 0;
    uint64_t mid_total = (uint64_t)n_tokens * n_expert * expert_mid_dim;
    glm_routed_moe_mid_kernel<<<(mid_total + 255u) / 256u, 256>>>((float *)mid->ptr, gate_w, up_w,
            gate_type, up_type, gate_expert_bytes, gate_row_bytes, up_expert_bytes, up_row_bytes,
            (const float *)x->ptr, (const int32_t *)selected->ptr, (const float *)weights->ptr,
            n_tokens, n_total_expert, n_expert, expert_in_dim, expert_mid_dim, mid_token_stride);
    if (!cuda_ok(cudaGetLastError(), "glm routed_moe mid launch")) return 0;
    uint64_t out_total = (uint64_t)n_tokens * out_dim;
    glm_routed_moe_down_kernel<<<(out_total + 255u) / 256u, 256>>>((float *)out->ptr, down_w,
            down_type, down_expert_bytes, down_row_bytes, (const float *)mid->ptr,
            (const int32_t *)selected->ptr, n_tokens, n_total_expert, n_expert, expert_mid_dim,
            out_dim, mid_token_stride);
    return cuda_ok(cudaGetLastError(), "glm routed_moe down launch");
}

extern "C" int ds4_gpu_glm_routed_moe_one_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset, uint32_t gate_type,
        uint32_t up_type, uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
        uint64_t up_expert_bytes, uint64_t up_row_bytes, uint64_t down_expert_bytes,
        uint64_t down_row_bytes, uint32_t expert_in_dim, uint32_t expert_mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert,
        uint32_t n_expert, uint32_t layer_index, const ds4_gpu_tensor *x, bool force_resident) {
    (void)layer_index; (void)force_resident;
    return glm_routed_moe_impl(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
            gate_type, up_type, down_type, gate_expert_bytes, gate_row_bytes, up_expert_bytes,
            up_row_bytes, down_expert_bytes, down_row_bytes, expert_in_dim, expert_mid_dim, out_dim,
            selected, weights, n_total_expert, n_expert, x, 1u,
            (uint64_t)n_expert * expert_mid_dim);
}

extern "C" int ds4_gpu_glm_routed_moe_batch_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset, uint32_t gate_type,
        uint32_t up_type, uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
        uint64_t up_expert_bytes, uint64_t up_row_bytes, uint64_t down_expert_bytes,
        uint64_t down_row_bytes, uint32_t expert_in_dim, uint32_t expert_mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert,
        uint32_t n_expert, uint32_t layer_index, const ds4_gpu_tensor *x, uint32_t n_tokens,
        uint32_t mid_token_stride) {
    (void)layer_index;
    uint64_t stride = mid_token_stride ? (uint64_t)mid_token_stride : (uint64_t)n_expert * expert_mid_dim;
    return glm_routed_moe_impl(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
            gate_type, up_type, down_type, gate_expert_bytes, gate_row_bytes, up_expert_bytes,
            up_row_bytes, down_expert_bytes, down_row_bytes, expert_in_dim, expert_mid_dim, out_dim,
            selected, weights, n_total_expert, n_expert, x, n_tokens, stride);
}

/* Expert-cache prefetch for SSD streaming.  When not streaming this is a
 * no-op; otherwise copy the selected ids to the host and delegate. */
extern "C" int ds4_gpu_glm_stream_expert_cache_begin_selected_load_tensor(
        const ds4_gpu_stream_expert_table *table, const ds4_gpu_tensor *selected, uint32_t n_selected) {
    if (!g_ssd_streaming_mode) return 1;
    if (!table || !selected || n_selected == 0 ||
        selected->bytes < (uint64_t)n_selected * sizeof(int32_t)) return 0;
    std::vector<int32_t> host(n_selected);
    if (cudaMemcpy(host.data(), selected->ptr, (size_t)n_selected * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 0;
    return ds4_gpu_stream_expert_cache_begin_selected_load(table, host.data(), n_selected);
}
