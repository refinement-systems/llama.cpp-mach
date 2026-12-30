#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace ggml_metal_fa {

inline bool add(size_t a, size_t b, size_t & result) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    result = a + b;
    return true;
}

inline bool product(std::initializer_list<size_t> factors, size_t & result) {
    size_t value = 1;
    for (size_t factor : factors) {
        if (factor != 0 && value > std::numeric_limits<size_t>::max() / factor) {
            return false;
        }
        value *= factor;
    }
    result = value;
    return true;
}

inline size_t ceil_div(size_t count, size_t tile) {
    return count / tile + (count % tile != 0);
}

inline bool round_up(size_t value, size_t alignment, size_t & result) {
    return product({ceil_div(value, alignment), alignment}, result);
}

inline bool append_extent(size_t last_index, size_t stride, size_t & extent) {
    size_t displacement;
    return product({last_index, stride}, displacement) && add(extent, displacement, extent);
}

struct storage {
    const ggml_tensor * root;
    size_t origin;
    size_t extent;
    size_t backing;
};

inline bool tensor_extent(const ggml_tensor * tensor, size_t & extent) {
    if (tensor->type < 0 || tensor->type >= GGML_TYPE_COUNT) {
        return false;
    }
    const size_t block = ggml_blck_size(tensor->type);
    const size_t bytes = ggml_type_size(tensor->type);
    if (!block || !bytes || tensor->ne[0] <= 0 ||
            size_t(tensor->ne[0]) % block || tensor->nb[0] != bytes) {
        return false;
    }
    if (!product({size_t(tensor->ne[0])/block, bytes}, extent)) {
        return false;
    }
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (tensor->ne[axis] <= 0 || !append_extent(tensor->ne[axis] - 1, tensor->nb[axis], extent)) {
            return false;
        }
    }
    return true;
}

inline bool tensor_storage(const ggml_tensor * tensor, storage & layout) {
    if (!tensor_extent(tensor, layout.extent)) {
        return false;
    }
    const ggml_tensor * fast = tensor;
    for (const ggml_tensor * slow = tensor; fast->view_src && fast->view_src->view_src;) {
        slow = slow->view_src;
        fast = fast->view_src->view_src;
        if (slow == fast) {
            return false;
        }

    }

    layout.origin = 0;
    while (tensor->view_src) {
        if (!add(layout.origin, tensor->view_offs, layout.origin)) {
            return false;
        }
        tensor = tensor->view_src;
    }
    if (tensor->view_offs != 0) {
        return false;
    }
    layout.root = tensor;
    return tensor_extent(tensor, layout.backing) && layout.origin <= layout.backing &&
           layout.extent <= layout.backing - layout.origin;
}

inline bool v_is_prefix_of_k(const ggml_tensor * k, const storage & kl,
                             const ggml_tensor * v, const storage & vl,
                             bool has_rows) {
    if (!k || !v || !kl.root || kl.root != vl.root || kl.origin != vl.origin ||
        k->type != v->type || k->nb[0] != v->nb[0] || v->ne[0] > k->ne[0] ||
        size_t(v->ne[0]) % ggml_blck_size(v->type) != 0) {
        return false;
    }
    if (k->ne[1] != v->ne[1] || (k->ne[1] > 1 && k->nb[1] != v->nb[1])) {
        return false;
    }
    if (k->ne[2] != v->ne[2] || (k->ne[2] > 1 && k->nb[2] != v->nb[2])) {
        return false;
    }
    if (!has_rows && (k->ne[3] != v->ne[3] || (k->ne[3] > 1 && k->nb[3] != v->nb[3]))) {
        return false;
    }
    return true;
}

inline bool aligned(const ggml_tensor * tensor, const storage & layout, size_t alignment) {
    if (layout.origin % alignment) {
        return false;
    }
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (tensor->ne[axis] > 1 && tensor->nb[axis] % alignment) {
            return false;
        }
    }
    return true;
}

inline bool indexed_layout(const ggml_tensor * mask, const ggml_tensor * table, const ggml_tensor * indices,
                           const storage & table_layout, const storage & index_layout,
                           int64_t cols, int64_t nq, int64_t hq, int64_t sq) {
    size_t queries;
    if (!mask || !ggml_is_contiguous(mask) ||
        mask->ne[0] != cols || mask->ne[1] != nq || mask->ne[2] != 1 || mask->ne[3] != sq ||
        !product({size_t(nq), size_t(sq)}, queries) || queries > INT32_MAX) {
        return false;
    }
    return table->ne[1] == hq && table->ne[2] == int64_t(queries) && table->ne[3] == 1 &&
           indices->ne[0] == cols && indices->ne[1] == int64_t(queries) &&
           indices->ne[2] == 1 && indices->ne[3] == 1 &&
           ggml_is_contiguous(table) && ggml_is_contiguous(indices) &&
           aligned(table, table_layout, 4) && aligned(indices, index_layout, 4);
}

inline bool check_shader_ceil(size_t x, size_t tile) {
    return x >= 1 && tile >= 1 && tile <= size_t(INT32_MAX) && x <= size_t(INT32_MAX) - tile;
}

inline bool check_int32_product(size_t a, size_t b) {
    size_t p;
    return product({a, b}, p) && p >= 1 && p <= size_t(INT32_MAX);
}

inline bool check_blk_grid(size_t ne01, size_t ne30, size_t ne32, size_t ne33,
                           size_t q_tile, size_t c_tile) {
    if (!check_shader_ceil(ne01, q_tile) || !check_shader_ceil(ne30, c_tile) ||
        !check_int32_product(ne32, ne33)) {
        return false;
    }
    size_t total;
    return product({ceil_div(ne30, c_tile), ceil_div(ne01, q_tile), ne32, ne33}, total) &&
           total <= size_t(INT32_MAX) + 1;
}

inline bool check_pad_mask_grid(size_t c_tile, size_t ne31, size_t ne32, size_t ne33) {
    if (!c_tile || !ne31 || !ne32 || !ne33 || ne31 - 1 > size_t(INT32_MAX) - c_tile) {
        return false;
    }
    size_t head_stride, stream_stride, total_elems, bytes;
    return product({c_tile, ne31}, head_stride) && head_stride <= size_t(INT32_MAX) &&
           product({head_stride, ne32}, stream_stride) && stream_stride <= size_t(INT32_MAX) &&
           product({stream_stride, ne33}, total_elems) && total_elems - c_tile <= size_t(INT32_MAX) &&
           product({sizeof(uint16_t), total_elems}, bytes);
}

inline bool check_kv_loop(size_t cols, size_t c_tile, size_t step_blocks) {
    if (!cols || !c_tile || !step_blocks || cols > size_t(INT32_MAX)) {
        return false;
    }
    const size_t k_max = (cols - 1) / c_tile;
    size_t ic_pad_end, ic_next;
    return add(k_max, 1, ic_pad_end) && product({ic_pad_end, c_tile}, ic_pad_end) &&
           ic_pad_end <= size_t(INT32_MAX) &&
           add(k_max, step_blocks, ic_next) && product({ic_next, c_tile}, ic_next) &&
           ic_next <= size_t(INT32_MAX);
}

inline bool check_ns_mul_div(size_t ns, size_t factor, size_t divisor) {
    if (!ns || !factor || !divisor || ns > size_t(INT32_MAX) || (divisor > 1 && ns % divisor)) {
        return false;
    }
    return ns <= size_t(INT32_MAX) / factor;
}

inline bool check_dequant_blocks(size_t nblocks) {
    return nblocks >= 1 && nblocks <= (size_t(1) << 29);
}

} // namespace ggml_metal_fa
