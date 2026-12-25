// checks the MUL_MAT+ADD packs of the Metal graph reorder (devices, pack readers, src1 rows), and that the encoder fuses
// no MUL_MAT+ADD the reorder leaves unpacked
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-ops.h"

#include <algorithm>
#include <cstdio>
#include <vector>

static constexpr int     n_tensors = 64;
static constexpr float   scale     = 2.0f;
static constexpr float   norm_eps  = 1e-6f;
// a mat-mul the few-row MMA kernels take: K a multiple of their 64-weight step, 2..16 src1 rows
static constexpr int64_t n_k       = 64;
static constexpr int64_t n_m       = 16;
static constexpr int64_t n_rows    = 8;
// src1 row counts below, inside and above the 2..16 rows of the few-row MMA kernels
static const std::vector<int64_t> batch_rows = { 1, 4, 9, 64, 512 };

struct device_case {
    const char * name;

    bool has_native_simdgroup_mm;
    bool packed;
};

// a device with probed simdgroup matrices that are native (MTLGPUFamilyApple7+) only if has_native_simdgroup_mm
static ggml_metal_device_props device_props(bool has_native_simdgroup_mm) {
    ggml_metal_device_props props = {};
    props.has_simdgroup_mm = has_native_simdgroup_mm;
    return props;
}

// the index of t in the nodes of graph, -1 if absent
static int node_index(ggml_cgraph * graph, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == t) {
            return i;
        }
    }
    return -1;
}

// the reordered positions of the tracked nodes
static std::vector<int> node_positions(ggml_cgraph * graph, const std::vector<ggml_tensor *> & tracked) {
    std::vector<int> res;
    for (const ggml_tensor * t : tracked) {
        res.push_back(node_index(graph, t));
    }
    return res;
}

// allocates the tensors of ctx in a CPU buffer marked as weights, as the model loader does
static ggml_backend_buffer_t alloc_weights(ggml_context * ctx) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

// what the add sums with the mat-mul
enum add_operand_kind {
    ADD_RESIDUAL,  // a same-shape activation
    ADD_BIAS,      // a one-row bias weight
    ADD_BIAS_VIEW, // a view of a bias weight
};

static const char * add_operand_name(add_operand_kind kind) {
    switch (kind) {
        case ADD_RESIDUAL:  return "residual";
        case ADD_BIAS:      return "bias";
        case ADD_BIAS_VIEW: return "bias view";
    }
    return "?";
}

static ggml_tensor * new_add_operand(ggml_context * ctx, ggml_context * ctx_w, add_operand_kind kind, int64_t rows) {
    switch (kind) {
        case ADD_RESIDUAL:  return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, rows);
        case ADD_BIAS:      return ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_m, 1);
        case ADD_BIAS_VIEW: return ggml_reshape_2d(ctx, ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, n_m), n_m, 1);
    }
    return nullptr;
}

// the reordered positions of a mat-mul with rows src1 rows, the add of an operand of kind to it and an independent
// mat-mul, which the reorder runs between the first mat-mul and the add unless the pair is packed
static std::vector<int> reorder_mul_mat_add(int64_t rows, add_operand_kind kind) {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, rows);
    ggml_tensor * mm    = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add   = ggml_add(ctx, mm, new_add_operand(ctx, ctx_w, kind, rows));
    ggml_tensor * other = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_backend_buffer_t weights = alloc_weights(ctx_w);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, add);
    ggml_build_forward_expand(graph, other);
    ggml_graph_optimize(graph);
    const std::vector<int> res = node_positions(graph, { mm, add, other });

    ggml_backend_buffer_free(weights);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return res;
}

// true if the independent mat-mul of reorder_mul_mat_add does not run between the mat-mul and the add
static bool add_packed(const std::vector<int> & pos) {
    return !(pos[0] < pos[2] && pos[2] < pos[1]);
}

static bool check_pack(const device_case & c) {
    const std::vector<int> pos = reorder_mul_mat_add(n_rows, ADD_RESIDUAL);
    const bool packed = add_packed(pos);

    const bool ok = packed == c.packed;
    std::printf("%s: mat-mul and add packed %d (expected %d): %s\n", c.name, packed, c.packed, ok ? "OK" : "FAIL");
    return ok;
}

static int run_pack_cases(const std::vector<device_case> & cases) {
    int failures = 0;
    for (const device_case & c : cases) {
        failures += check_pack(c) ? 0 : 1;
    }
    return failures;
}

// true if every row count in rows gives the reorder of the first one, on a device that fuses MUL_MAT+ADD
static bool same_reorder_for_rows(const std::vector<int64_t> & rows, add_operand_kind kind) {
    const std::vector<int> first = reorder_mul_mat_add(rows.front(), kind);
    for (auto r = rows.begin() + 1; r != rows.end(); ++r) {
        if (reorder_mul_mat_add(*r, kind) != first) {
            return false;
        }
    }
    return true;
}

// the pack must not depend on the batch size, or graphs with the same nodes get another allocation per ubatch size,
// and a bias add, which the encoder never fuses, must stay free to run next to independent nodes
static bool check_row_independent_pack(add_operand_kind kind) {
    const bool same = same_reorder_for_rows(batch_rows, kind);
    const bool packed = add_packed(reorder_mul_mat_add(batch_rows.front(), kind));
    const bool expected = kind == ADD_RESIDUAL;
    const bool ok = same && packed == expected;
    std::printf("MUL_MAT+ADD of a %s, reorder independent of src1 rows %d, packed %d (expected %d): %s\n",
        add_operand_name(kind), same, packed, expected, ok ? "OK" : "FAIL");
    return ok;
}

static int run_row_independent_pack_cases() {
    int failures = 0;
    for (add_operand_kind kind : { ADD_RESIDUAL, ADD_BIAS, ADD_BIAS_VIEW }) {
        failures += check_row_independent_pack(kind) ? 0 : 1;
    }
    return failures;
}

// true if the encoder's check fuses a few-row MUL_MAT with a same-shape residual, which is a weight if weight_res;
// the check compares Metal buffer ranges, so the tensors live in Metal buffers
static bool encoder_fuses_mul_mat_add(bool weight_res) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU));
    ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows);
    ggml_tensor * mm  = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add = ggml_add(ctx, mm, ggml_new_tensor_2d(weight_res ? ctx_w : ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_backend_buffer_t buffer  = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params params_gf = { ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_gf = ggml_init(params_gf);
    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
    ggml_build_forward_expand(gf, add);

    const int idxs[] = { 0, 1 };
    int n_fused = 1;
    const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, 2, 0, GGML_METAL_FUSION_FULL, &n_fused);
    const bool fused = fusion != nullptr && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MAT_ADD;
    ggml_free(ctx_gf);

    ggml_backend_buffer_free(weights);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return fused;
}

// the encoder may fuse only what the reorder packs, so it must leave a same-shape residual alone when it is a weight
static bool check_encoder_skips_weight_residual() {
    const bool fuses_residual = encoder_fuses_mul_mat_add(false);
    const bool fuses_weight   = encoder_fuses_mul_mat_add(true);
    const bool ok = fuses_residual && !fuses_weight;
    std::printf("encoder fuses MUL_MAT+ADD of a residual %d (expected 1), of a weight %d (expected 0): %s\n",
        fuses_residual, fuses_weight, ok ? "OK" : "FAIL");
    return ok;
}

static ggml_context * graph_ctx() {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_init(params);
}

static void expand_all(ggml_cgraph * graph, const std::vector<ggml_tensor *> & outputs) {
    for (ggml_tensor * t : outputs) {
        ggml_build_forward_expand(graph, t);
    }
}

// the graph of outputs in build order, reordered for a device that fuses MUL_MAT+ADD
static ggml_cgraph * optimized_graph(ggml_context * ctx, const std::vector<ggml_tensor *> & outputs) {
    ggml_cgraph * graph = ggml_new_graph(ctx);
    expand_all(graph, outputs);
    ggml_graph_optimize(graph);
    return graph;
}

// the position of t among the nodes the encoder runs (views are skipped), -1 if absent
static int encoded_index(ggml_cgraph * graph, const ggml_tensor * t) {
    int res = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == t) {
            return res;
        }
        res += ggml_op_is_empty(node->op) ? 0 : 1;
    }
    return -1;
}

// true if the encoder runs the nodes back to back in this order, so they fuse
static bool encoded_in_a_row(ggml_cgraph * graph, const std::vector<ggml_tensor *> & nodes) {
    const int first = encoded_index(graph, nodes[0]);
    for (size_t j = 1; j < nodes.size(); ++j) {
        if (encoded_index(graph, nodes[j]) != first + (int) j) {
            return false;
        }
    }
    return true;
}

static bool report_reader(const char * name, bool packed, bool reader_after) {
    const bool ok = packed && reader_after;
    std::printf("%s: packed %d, reader after the write %d (expected 1, 1): %s\n", name, packed, reader_after, ok ? "OK" : "FAIL");
    return ok;
}

// x feeds a MUL_MAT+ADD pack chained with RMS_NORM+MUL, and c reads the residual sum h, an output inside the pack
static bool check_chained_pack_reader() {
    ggml_context * ctx = graph_ctx();
    ggml_tensor * x  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows), scale);
    ggml_tensor * mm = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * h  = ggml_add(ctx, mm, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_tensor * n  = ggml_rms_norm(ctx, h, norm_eps);
    ggml_tensor * m  = ggml_mul(ctx, n, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_m));
    ggml_tensor * c  = ggml_scale(ctx, h, scale);

    ggml_cgraph * graph = optimized_graph(ctx, { m, c });
    const bool packed = encoded_in_a_row(graph, { mm, h, n, m });
    const bool after  = encoded_index(graph, c) > encoded_index(graph, h);
    ggml_free(ctx);

    return report_reader("reader of a chained MUL_MAT+ADD sum", packed, after);
}

static bool check_flash_attn_support() {
    auto props = device_props(true);
    props.max_buffer_size = SIZE_MAX;
    props.max_theadgroup_memory_size = 32768;
    props.gpu_family = 9;
    auto * ctx = ggml_init({ 192*ggml_tensor_overhead(), nullptr, true });
    const auto supports = [&](int dk, int dv, int nq, int cols, ggml_type kv = GGML_TYPE_F16,
                              bool orphan_idx = false, bool with_rows = false) {
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, nq, 1);
        auto * k = ggml_new_tensor_3d(ctx, kv, dk, cols, 1);
        auto * v = ggml_new_tensor_3d(ctx, kv, dv, cols, 1);
        auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cols, nq);
        auto * r = with_rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cols, 1) : nullptr;
        auto * op = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f, 0.0f, 0.0f);
        if (orphan_idx) {
            op->src[7] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cols, nq);
        }
        return ggml_metal_op_flash_attn_ext_supported(op, &props);
    };

    // D1 missing kernel vs neighbor, D2 F8 smem > 32768 vs 32768 neighbor,
    // D3 nq=65535 vs 65536, legal odd packed mask (safe scalar fallback), orphan index,
    // quantized kv_rows whitelist (Q4_K/Q6_K declined vs Q8_0 supported).
    bool ok = !supports(320, 320, 24, 64) && supports(320, 256, 24, 64) &&
              !supports(576, 512, 24, 64, GGML_TYPE_F8_E4M3) &&
               supports(512, 512, 24, 64, GGML_TYPE_F8_E4M3) &&
               supports(128, 128, 24, 65) && supports(32, 32, 65535, 1) &&
              !supports(32, 32, 65536, 1) &&
              !supports(128, 128, 24, 64, GGML_TYPE_F16, true) &&
              !supports(256, 256, 24, 64, GGML_TYPE_Q4_K, false, true) &&
              !supports(256, 256, 24, 64, GGML_TYPE_Q6_K, false, true) &&
               supports(256, 256, 24, 64, GGML_TYPE_Q8_0, false, true);

    // Q4_1/Q5_1 blocks contain half2 (4-byte alignment); reject origin=2, accept origin=4.
    for (ggml_type qt : { GGML_TYPE_Q4_1, GGML_TYPE_Q5_1 }) {
        auto * qq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 24, 1);
        auto * kb = ggml_new_tensor_2d(ctx, qt, 128, 65);
        auto * vb = ggml_new_tensor_2d(ctx, qt, 128, 65);
        auto * mm = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 24);
        auto * k2 = ggml_view_2d(ctx, kb, 128, 64, kb->nb[1], 2);
        auto * v2 = ggml_view_2d(ctx, vb, 128, 64, vb->nb[1], 2);
        auto * k4 = ggml_view_2d(ctx, kb, 128, 64, kb->nb[1], 4);
        auto * v4 = ggml_view_2d(ctx, vb, 128, 64, vb->nb[1], 4);
        ok = ok && !ggml_metal_op_flash_attn_ext_supported(ggml_flash_attn_ext(ctx, qq, k2, v2, mm, 1.0f, 0.0f, 0.0f), &props) &&
                    ggml_metal_op_flash_attn_ext_supported(ggml_flash_attn_ext(ctx, qq, k4, v4, mm, 1.0f, 0.0f, 0.0f), &props);
    }

    // Partial-tile pad copies nb[1] bytes per row; reject singleton nb[1] < row_bytes.
    {
        auto * sq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
        auto * sk = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 1);
        auto * sv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 1);
        auto * k_small = ggml_view_2d(ctx, sk, 128, 1, 8, 0);
        auto * v_small = ggml_view_2d(ctx, sv, 128, 1, 8, 0);
        ok = ok && !ggml_metal_op_flash_attn_ext_supported(ggml_flash_attn_ext(ctx, sq, k_small, v_small, nullptr, 1.0f, 0.0f, 0.0f), &props) &&
                    ggml_metal_op_flash_attn_ext_supported(ggml_flash_attn_ext(ctx, sq, sk, sv, nullptr, 1.0f, 0.0f, 0.0f), &props);
    }
    // Check V-prefix storage reuse: true prefix reuses K, suffix and stride views allocate separate V.
    auto * pq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 192, 24, 1, 1);
    auto * pk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 192, 64, 1, 1);
    auto * pm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 24, 1, 1);
    auto * pr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 64, 1);
    auto * v_prefix = ggml_view_2d(ctx, pk, 128, 64, pk->nb[1], 0);
    auto * v_suffix = ggml_view_2d(ctx, pk, 128, 64, pk->nb[1], 64*sizeof(ggml_fp16_t));
    auto * v_stride = ggml_view_2d(ctx, pk, 128, 64, 128*sizeof(ggml_fp16_t), 0);
    auto * op_prefix = ggml_flash_attn_ext_rows(ctx, pq, pk, v_prefix, pm, pr, 1.0f, 0.0f, 0.0f);
    auto * op_suffix = ggml_flash_attn_ext_rows(ctx, pq, pk, v_suffix, pm, pr, 1.0f, 0.0f, 0.0f);
    auto * op_stride = ggml_flash_attn_ext_rows(ctx, pq, pk, v_stride, pm, pr, 1.0f, 0.0f, 0.0f);
    const size_t sz_prefix = ggml_metal_op_flash_attn_ext_alloc_size(op_prefix);
    const size_t sz_suffix = ggml_metal_op_flash_attn_ext_alloc_size(op_suffix);
    const size_t sz_stride = ggml_metal_op_flash_attn_ext_alloc_size(op_stride);
    const bool reuse_ok = (sz_prefix < sz_suffix) && (sz_suffix == sz_stride);
    ggml_free(ctx);
    std::printf("flash attention support contract: %s\n", (ok && reuse_ok) ? "OK" : "FAIL");
    return ok && reuse_ok;
}

static bool check_indexed_flash_attn_support() {
    auto props = device_props(true);
    props.max_buffer_size = SIZE_MAX;
    props.max_theadgroup_memory_size = 32768;
    props.gpu_family = 9;
    auto * ctx = ggml_init({ 128*ggml_tensor_overhead(), nullptr, true });
    constexpr int cols = 64, nq = 24, heads = 64, bins = 17;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, nq, heads);
    auto * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, cols);
    auto * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, cols);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cols, nq);
    auto * op = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    auto * table_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (bins + 1)*heads*nq + 1);
    auto * index_base = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (cols + 1)*nq + 1);
    auto table_view = [&](size_t offset, int width = bins) {
        return ggml_view_3d(ctx, table_base, bins, heads, nq, 4*width, 4*width*heads, offset);
    };
    auto index_view = [&](size_t offset, int width = cols) {
        return ggml_view_2d(ctx, index_base, cols, nq, 4*width, offset);
    };
    auto * table = table_view(0);
    auto * index = index_view(0);
    ggml_flash_attn_ext_set_bias(op, table, index);

    bool ok = true;
    const auto expect = [&](const char * name, bool expected) {
        const bool actual = ggml_metal_op_flash_attn_ext_supported(op, &props);
        if (actual != expected) {
            std::printf("indexed flash attention %s: support %d (expected %d)\n", name, actual, expected);
            ok = false;
        }
    };
    for (bool has_tensor : {false, true}) {
        props.has_tensor = has_tensor;
        for (size_t offset : {0, 1, 2, 4}) {
            op->src[6] = table_view(offset);
            expect("table offset", offset % 4 == 0);
            op->src[6] = table;
            op->src[7] = index_view(offset);
            expect("index offset", offset % 4 == 0);
            op->src[7] = index;
        }

        op->src[6] = table_view(0, bins + 1);
        expect("strided table", false);
        op->src[6] = table;
        op->src[7] = index_view(0, cols + 1);
        expect("strided index", false);
        op->src[7] = index;
        table->ne[0] = 0;
        expect("zero bins", false);
        table->ne[0] = bins;
        table->ne[1] = heads - 1;
        expect("wrong table shape", false);
        table->ne[1] = heads;
        index->type = GGML_TYPE_F32;
        expect("wrong index type", false);
        index->type = GGML_TYPE_I32;
        op->src[3] = nullptr;
        expect("missing mask", false);
        op->src[3] = mask;
        op->src[7] = nullptr;
        expect("dense bias", false);
        op->src[7] = index;
        op->src[6] = nullptr;
        expect("orphan index", false);
        op->src[6] = table;
    }

    // Only the classic tiled kernel fits. With tensor support advertised, the
    // unindexed control selects tensor and declines, while indexed FA bypasses it.
    props.max_theadgroup_memory_size = 16384;
    expect("tensor bypass", true);
    op->src[6] = op->src[7] = nullptr;
    expect("tensor control", false);
    props.has_tensor = false;
    expect("classic control", true);

    ggml_free(ctx);
    std::printf("indexed flash attention support contract: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool check_rel_attn_scratch() {
    auto props = device_props(true);
    props.max_buffer_size = SIZE_MAX;
    props.max_theadgroup_memory_size = 32768;
    props.gpu_family = 9;
    constexpr int D = 128, H = 3;
    bool ok = true;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (auto cols : {8192, 8193, 32768}) {
            auto * ctx = graph_ctx();
            auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H);
            auto * k = ggml_new_tensor_2d(ctx, type, D, cols);
            auto * v = ggml_new_tensor_2d(ctx, type, D, cols);
            auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cols, 1);
            auto * fa = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(fa, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            const size_t plain = ggml_metal_op_flash_attn_ext_alloc_size(fa);
            auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, H);
            auto * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cols);
            ggml_flash_attn_ext_set_bias(fa, table, pos);
            const int chunks = (cols + 255)/256;
            const size_t extra = size_t(std::max(32, chunks) - 32)*H*(D + 2)*sizeof(float);
            ggml_metal_rel_attn_fa_layout layout = {};
            auto * graph = ggml_new_graph_custom(ctx, 32, false);
            ggml_build_forward_expand(graph, fa);
            ggml_metal_rel_attn matched = {};
            const int node = graph->n_nodes - 1;
            const bool layout_ok = ggml_metal_op_flash_attn_ext_rel_attn_layout(fa, &layout) && layout.chunks == chunks;
            const bool fused = ggml_metal_rel_attn_match(graph, node, GGML_METAL_FUSION_STRUCTURAL, &matched);
            const bool supported = ggml_metal_op_flash_attn_ext_supported(fa, &props);
            const bool sized = ggml_metal_op_flash_attn_ext_alloc_size(fa) == plain + extra;
            const bool pass = supported && sized && layout_ok && fused && matched.n_c == chunks &&
                              matched.partial_offset == layout.partial_offset;
            // These legal metadata variants must remain supported by generic FA.
            ggml_set_op_params_f32(fa, 1, -0.5f);
            const bool negative_bias_fallback = ggml_metal_op_flash_attn_ext_supported(fa, &props) &&
                !ggml_metal_rel_attn_match(graph, node, GGML_METAL_FUSION_STRUCTURAL, &matched);
            ggml_set_op_params_f32(fa, 1, 0.0f);
            ggml_set_op_params_f32(fa, 2, 1.0f);
            const bool softcap_fallback = ggml_metal_op_flash_attn_ext_supported(fa, &props) &&
                !ggml_metal_rel_attn_match(graph, node, GGML_METAL_FUSION_STRUCTURAL, &matched);
            ggml_set_op_params_f32(fa, 2, 0.0f);
            auto * root = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3*H + 1);
            fa->src[6] = ggml_view_2d(ctx, root, 3, H, 3*sizeof(float), 1);
            const bool rejects_misalignment = !ggml_metal_op_flash_attn_ext_supported(fa, &props) &&
                !ggml_metal_rel_attn_match(graph, node, GGML_METAL_FUSION_STRUCTURAL, &matched);
            const bool passed = pass && negative_bias_fallback && softcap_fallback && rejects_misalignment;
            std::printf("rel_attn scratch %s n_kv=%d n_c=%d extra=%zu: %s\n", ggml_type_name(type),
                        cols, chunks, extra, passed ? "OK" : "FAIL");
            ok = ok && passed;
            ggml_free(ctx);
        }
    }
    return ok;
}

// verifies ggml_metal_rel_bias_match scans past an unrelated REL_ATTN node in multi-branch graphs
static bool check_rel_bias_multibranch_elide() {
    constexpr int64_t D = 64, H = 4, H_kv = 2, n_kv = 64, n_r = 4, n_bins = 8;
    ggml_context * ctx = graph_ctx();

    auto make_branch = [&](ggml_tensor ** out_pad, ggml_tensor ** out_sub, ggml_tensor ** out_fa) {
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_r, n_bins);
        ggml_tensor * pd  = ggml_pad_ext(ctx, w, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * r   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_r, H);
        ggml_tensor * bm  = ggml_mul_mat(ctx, pd, r);
        ggml_tensor * sv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, H);
        ggml_tensor * sub = ggml_sub(ctx, bm, sv);

        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, H, 1);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, H_kv, 1);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, H_kv, 1);
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
        ggml_tensor * sk   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * pos  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, 1);
        ggml_tensor * fa   = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(fa, sk);
        ggml_flash_attn_ext_set_bias(fa, sub, pos);

        *out_pad = pd;
        *out_sub = sub;
        *out_fa  = fa;
    };

    ggml_tensor * pad_a = nullptr, * sub_a = nullptr, * fa_a = nullptr;
    ggml_tensor * pad_b = nullptr, * sub_b = nullptr, * fa_b = nullptr;
    make_branch(&pad_a, &sub_a, &fa_a);
    make_branch(&pad_b, &sub_b, &fa_b);

    // build explicit topological order: (pad_a, bm_a, sub_a, pad_b, bm_b, sub_b, fa_a, fa_b)
    // using ggml_build_forward_expand so visited_hash_set and use_counts are populated.
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, sub_a);
    ggml_build_forward_expand(gf, sub_b);
    ggml_build_forward_expand(gf, fa_a);
    ggml_build_forward_expand(gf, fa_b);

    int idx_a = -1, idx_b = -1;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == pad_a) { idx_a = i; }
        if (gf->nodes[i] == pad_b) { idx_b = i; }
    }
    const ggml_metal_fusion_mode mode = GGML_METAL_FUSION_STRUCTURAL;
    const bool match_a = idx_a >= 0 && ggml_metal_rel_bias_match(gf, idx_a, mode);
    const bool match_b = idx_b >= 0 && ggml_metal_rel_bias_match(gf, idx_b, mode);
    ggml_build_forward_expand(gf, ggml_scale(ctx, sub_a, 2.0f));
    ggml_metal_rel_bias materialized = {};
    const bool preserves = idx_a >= 0 && !ggml_metal_rel_bias_match(gf, idx_a, mode) &&
        ggml_metal_rel_bias_standalone_match(gf, idx_a, mode, &materialized) && materialized.dst == sub_a;
    ggml_free(ctx);

    const bool ok = match_a && match_b && preserves;
    std::printf("rel_bias multi-branch elide: match_a=%d match_b=%d preserves_table=%d (expected 1, 1, 1): %s\n",
                match_a, match_b, preserves, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    const std::vector<device_case> devices = {
        { "native simdgroup matrices",       true,  true },
        { "probed or no simdgroup matrices", false, true },
    };
    const int failures = run_pack_cases(devices) + (check_chained_pack_reader() ? 0 : 1) + run_row_independent_pack_cases() +
        (check_encoder_skips_weight_residual() ? 0 : 1) + (check_flash_attn_support() ? 0 : 1) +
        (check_indexed_flash_attn_support() ? 0 : 1) +
        (check_rel_attn_scratch() ? 0 : 1) +
        (check_rel_bias_multibranch_elide() ? 0 : 1);

    return failures == 0 ? 0 : 1;
}
