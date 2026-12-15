#pragma once

// Append after metal_pairwise_matrix_kernels.h. A bounded candidate tile
// duplicates only (key,edge-id), then one stable radix sort groups all directed
// child-leaf cells. Work is O(candidate_count * edges + candidate_count * L^2),
// avoiding a scan of every edge for every Hessian cell.
static const char* CBMMetalPairwiseCandidateSource = R"METAL(
struct PairwiseCandidateParams {
    uint rows, pairs, parent_leaves, candidates;
    uint features, first_candidate, leaf_method, reserved;
};

// Candidate child order is CUDA solver order: 2*parent + predicate. One-hot
// predicates are inverted here; FixSolutionLeavesValuesLayout swaps that last
// bit when a Simple estimator exports the winning solution to model order.
kernel void BuildPairwiseCandidateKeys(const device uchar* bins [[buffer(0)]],
    const device uint* leaf_ids [[buffer(1)]], const device uint* winners [[buffer(2)]],
    const device uint* losers [[buffer(3)]], const device uint* features [[buffer(4)]],
    const device uint* borders [[buffer(5)]], const device uchar* types [[buffer(6)]],
    device uint* keys [[buffer(7)]], device uint* indices [[buffer(8)]],
    device atomic_uint* status [[buffer(9)]], constant PairwiseCandidateParams& p [[buffer(10)]],
    uint item [[thread_position_in_grid]]) {
    if (item >= p.candidates * p.pairs) return;
    const uint candidate = item / p.pairs, edge = item % p.pairs;
    const uint feature = features[p.first_candidate + candidate];
    const uint border = borders[p.first_candidate + candidate];
    const uint type = types[p.first_candidate + candidate];
    keys[item] = 0xffffffffu; indices[item] = edge;
    const uint a = winners[edge], b = losers[edge], leaves = 2 * p.parent_leaves;
    if (a >= p.rows || b >= p.rows || a == b || feature >= p.features || border > 255 || type > 1) {
        atomic_fetch_or_explicit(status + candidate, 1u, memory_order_relaxed); return;
    }
    if (leaf_ids[a] >= p.parent_leaves || leaf_ids[b] >= p.parent_leaves) {
        atomic_fetch_or_explicit(status + candidate, 1u, memory_order_relaxed); return;
    }
    const uint av = bins[feature * p.rows + a], bv = bins[feature * p.rows + b];
    const uint left = 2 * leaf_ids[a] + uint(type ? av != border : av > border);
    const uint right = 2 * leaf_ids[b] + uint(type ? bv != border : bv > border);
    if (left != right) keys[item] = candidate * leaves * leaves + left * leaves + right;
}

// Direct candidate reduction. Every candidate of a level splits the same
// parent leaves, so the edges are sorted by directed parent-leaf pair once per
// level (BuildPairwiseParentKeys + one sort of `pairs` keys) and each
// (candidate, parent pair) group routes its edges to the four child cells while
// it sums them. Edges keep their sorted (edge id) order inside a child cell, so
// the sums match the per-tile key sort they replace up to the last bits of the
// compensated accumulation.
kernel void BuildPairwiseParentKeys(const device uint* leaf_ids [[buffer(0)]],
    const device uint* winners [[buffer(1)]], const device uint* losers [[buffer(2)]],
    device uint* keys [[buffer(3)]], device uint* edge_indices [[buffer(4)]],
    constant PairwiseCandidateParams& p [[buffer(5)]], uint edge [[thread_position_in_grid]]) {
    if (edge >= p.pairs) return;
    edge_indices[edge] = edge;
    keys[edge] = 0xffffffffu;   // invalid edges sort last and fail every candidate
    const uint a = winners[edge], b = losers[edge];
    if (a >= p.rows || b >= p.rows || a == b) return;
    if (leaf_ids[a] >= p.parent_leaves || leaf_ids[b] >= p.parent_leaves) return;
    keys[edge] = leaf_ids[a] * p.parent_leaves + leaf_ids[b];
}

kernel void BuildPairwiseParentOffsets(const device uint* keys [[buffer(0)]],
    device uint* offsets [[buffer(1)]], constant PairwiseCandidateParams& p [[buffer(2)]],
    uint cell [[thread_position_in_grid]]) {
    if (cell > p.parent_leaves * p.parent_leaves) return;
    uint first = 0, last = p.pairs;
    while (first < last) {
        const uint middle = first + (last - first) / 2;
        if (keys[middle] < cell) first = middle + 1;
        else last = middle;
    }
    offsets[cell] = first;
}

// Dispatch candidates * parent_leaves^2 threadgroups of 256 threads.
kernel void ReducePairwiseCandidateCellsDirect(const device uint* offsets [[buffer(0)]],
    const device uint* sorted_edges [[buffer(1)]], const device float4* edges [[buffer(2)]],
    device float4* cells [[buffer(3)]], const device uchar* bins [[buffer(4)]],
    const device uint* winners [[buffer(5)]], const device uint* losers [[buffer(6)]],
    const device uint* features [[buffer(7)]], const device uint* borders [[buffer(8)]],
    const device uchar* types [[buffer(9)]], device atomic_uint* status [[buffer(10)]],
    constant PairwiseCandidateParams& p [[buffer(11)]],
    uint tid [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    const uint parent_cells = p.parent_leaves * p.parent_leaves;
    if (group >= p.candidates * parent_cells) return;
    const uint candidate = group / parent_cells, parent_cell = group % parent_cells;
    const uint left_parent = parent_cell / p.parent_leaves, right_parent = parent_cell % p.parent_leaves;
    const uint leaves = 2 * p.parent_leaves;
    const uint feature = features[p.first_candidate + candidate];
    const uint border = borders[p.first_candidate + candidate];
    const uint type = types[p.first_candidate + candidate];
    const bool valid = feature < p.features && border <= 255 && type <= 1;
    if (!tid && (!valid || offsets[parent_cells] != p.pairs))
        atomic_fetch_or_explicit(status + candidate, 1u, memory_order_relaxed);
    const uint begin = offsets[parent_cell], end = valid ? offsets[parent_cell + 1] : begin;
    float4 high[4], low[4];
    for (uint child = 0; child < 4; ++child) { high[child] = float4(0.0f); low[child] = float4(0.0f); }
    const device uchar* column = bins + ulong(valid ? feature : 0u) * p.rows;
    for (uint index = begin + tid; index < end; index += 256) {
        const uint edge = sorted_edges[index];
        const uint av = column[winners[edge]], bv = column[losers[edge]];
        const uint left = uint(type ? av != border : av > border);
        const uint right = uint(type ? bv != border : bv > border);
        if (left_parent == right_parent && left == right) continue;   // both ends in one child leaf
        const uint child = 2 * left + right;
        PairMatrixAdd4(high[child], low[child], edges[edge]);
    }
    threadgroup float4 high_parts[256], low_parts[256];
    for (uint child = 0; child < 4; ++child) {
        high_parts[tid] = high[child]; low_parts[tid] = low[child];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint width = 128; width; width >>= 1) {
            if (tid < width) {
                float4 h = high_parts[tid], l = low_parts[tid];
                PairMatrixAdd4(h, l, high_parts[tid + width]);
                PairMatrixAdd4(h, l, low_parts[tid + width]);
                high_parts[tid] = h; low_parts[tid] = l;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!tid) {
            const uint cell = candidate * leaves * leaves + (2 * left_parent + child / 2) * leaves
                + 2 * right_parent + child % 2;
            cells[2 * cell] = high_parts[0]; cells[2 * cell + 1] = low_parts[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Histogram reduction ---------------------------------------------------
// The direct reduction above reads every pair once per candidate. For a block
// of consecutive feature columns this path reads every pair once per column
// instead: each pair adds its gradient and mass to per-(column, parent cell)
// histograms keyed by the smaller and the larger of its two bins, and every
// candidate of the column is then read from prefix sums.
//
// Sums are exact 64-bit integers (two's complement; generated pairs can carry
// a negative gradient): the statistics are quantized against the largest
// magnitude, to 2^-37 of it or finer, so the result does not depend on the
// order in which threads add (plain float atomics would).
struct PairwiseHistogramParams {
    uint rows, pairs, parent_leaves, candidates;
    uint features, first_candidate, leaf_method, feature_base;
    uint block_features, bins, quant_bit, reserved;
};
// Histogram kinds, per pair with bins (a, b) of its winner and loser:
//   0: a > b, keyed by b      1: a > b, keyed by a
//   2: a < b, keyed by a      3: a < b, keyed by b      4: a == b
inline ulong PairHistogramQuantize(float value, uint maximum_bits, uint quant_bit) {
    const uint bits = as_type<uint>(value);
    uint exponent = (bits >> 23) & 255u, mantissa = bits & 0x7FFFFFu;
    if (exponent) mantissa |= 0x800000u; else exponent = 1u;
    const uint top = max((maximum_bits >> 23) & 255u, 1u);
    const int shift = int(quant_bit) - 23 - int(top - min(exponent, top));
    const ulong magnitude = shift >= 0 ? ulong(mantissa) << uint(shift)
        : shift < -25 ? 0ul : ulong((mantissa + (1u << uint(-shift - 1))) >> uint(-shift));
    return (bits >> 31) ? ~magnitude + 1ul : magnitude;
}
inline void PairHistogramAdd(device atomic_uint* cell, ulong value) {
    if (!value) return;
    const uint low = uint(value & 0xFFFFFFFFul);
    uint high = uint(value >> 32);
    const uint old = atomic_fetch_add_explicit(cell, low, memory_order_relaxed);
    if (old > ~low) ++high;
    if (high) atomic_fetch_add_explicit(cell + 1, high, memory_order_relaxed);
}
inline ulong PairHistogramRead(const device uint* cell) {
    return ulong(cell[0]) | (ulong(cell[1]) << 32);
}
// value * 2^scale as a compensated (high, low) pair.
inline float2 PairHistogramToFloat(ulong sum, int scale) {
    const bool negative = (sum >> 63) != 0ul;
    const ulong value = negative ? ~sum + 1ul : sum;
    float high = 0.0f, low = 0.0f;
    for (int piece = 3; piece >= 0; --piece) {
        const float term = ldexp(float(uint((value >> uint(16 * piece)) & 0xFFFFul)), 16 * piece + scale);
        const float sum = high + term;
        const float virtual_term = sum - high;
        const float error = (high - (sum - virtual_term)) + (term - virtual_term) + low;
        high = sum + error;
        low = error - (high - sum);
    }
    return negative ? float2(-high, -low) : float2(high, low);
}

kernel void ReducePairwiseEdgeMaximum(const device float4* edges [[buffer(0)]],
    device atomic_uint* maximum [[buffer(1)]], constant PairwiseHistogramParams& p [[buffer(2)]],
    uint edge [[thread_position_in_grid]]) {
    if (edge >= p.pairs) return;
    const float3 value = edges[edge].xyz;
    // Non-negative floats order like their bit patterns; NaN and infinity
    // sort above every finite value and are reported by the candidates.
    const uint bits = max(as_type<uint>(abs(value.x)), max(as_type<uint>(abs(value.y)), as_type<uint>(abs(value.z))));
    if (bits > atomic_load_explicit(maximum, memory_order_relaxed))
        atomic_fetch_max_explicit(maximum, bits, memory_order_relaxed);
}

// Dispatch block_features * pairs threads.
kernel void AccumulatePairwiseHistogram(const device uchar* bins [[buffer(0)]],
    const device uint* leaf_ids [[buffer(1)]], const device uint* winners [[buffer(2)]],
    const device uint* losers [[buffer(3)]], const device float4* edges [[buffer(4)]],
    device atomic_uint* histogram [[buffer(5)]], const device uint* maximum [[buffer(6)]],
    constant PairwiseHistogramParams& p [[buffer(7)]], uint index [[thread_position_in_grid]]) {
    const uint slot = index / p.pairs, edge = index % p.pairs;
    if (slot >= p.block_features) return;
    const float4 statistic = edges[edge];
    const float mass = p.leaf_method == 1 ? statistic.z : statistic.y;
    const ulong gradient_value = PairHistogramQuantize(statistic.x, maximum[0], p.quant_bit);
    const ulong mass_value = PairHistogramQuantize(mass, maximum[0], p.quant_bit);
    if (!gradient_value && !mass_value) return;
    const uint a = winners[edge], b = losers[edge];
    if (a >= p.rows || b >= p.rows) return;
    const uint left_parent = leaf_ids[a], right_parent = leaf_ids[b];
    if (left_parent >= p.parent_leaves || right_parent >= p.parent_leaves) return;
    const uint cells = p.parent_leaves * p.parent_leaves;
    const device uchar* column = bins + ulong(p.feature_base + slot) * p.rows;
    const uint av = min(uint(column[a]), p.bins - 1), bv = min(uint(column[b]), p.bins - 1);
    const ulong base = (ulong(slot) * cells + left_parent * p.parent_leaves + right_parent) * 5ul;
    if (av == bv) {
        device atomic_uint* cell = histogram + ((base + 4ul) * p.bins + av) * 4ul;
        PairHistogramAdd(cell, gradient_value); PairHistogramAdd(cell + 2, mass_value);
        return;
    }
    const uint first_kind = av > bv ? 0u : 2u;            // keyed by the smaller bin
    device atomic_uint* smaller = histogram + ((base + first_kind) * p.bins + min(av, bv)) * 4ul;
    device atomic_uint* larger = histogram + ((base + first_kind + 1ul) * p.bins + max(av, bv)) * 4ul;
    PairHistogramAdd(smaller, gradient_value); PairHistogramAdd(smaller + 2, mass_value);
    PairHistogramAdd(larger, gradient_value); PairHistogramAdd(larger + 2, mass_value);
}

// Dispatch block_features * parent_leaves^2 * 5 threads: running sums over bins.
kernel void PrefixPairwiseHistogram(device uint* histogram [[buffer(0)]],
    constant PairwiseHistogramParams& p [[buffer(1)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.block_features * p.parent_leaves * p.parent_leaves * 5u) return;
    device uint* values = histogram + ulong(row) * p.bins * 4ul;
    ulong gradient = 0ul, mass = 0ul;
    for (uint bin = 0; bin < p.bins; ++bin) {
        gradient += PairHistogramRead(values + 4 * bin);
        mass += PairHistogramRead(values + 4 * bin + 2);
        values[4 * bin] = uint(gradient & 0xFFFFFFFFul); values[4 * bin + 1] = uint(gradient >> 32);
        values[4 * bin + 2] = uint(mass & 0xFFFFFFFFul); values[4 * bin + 3] = uint(mass >> 32);
    }
}

// Dispatch candidates * parent_leaves^2 threads; writes the same child cells
// as ReducePairwiseCandidateCellsDirect.
kernel void ReadPairwiseCandidateCells(const device uint* histogram [[buffer(0)]],
    device float4* cells [[buffer(1)]], const device uint* features [[buffer(2)]],
    const device uint* borders [[buffer(3)]], const device uchar* types [[buffer(4)]],
    device atomic_uint* status [[buffer(5)]], const device uint* maximum [[buffer(6)]],
    constant PairwiseHistogramParams& p [[buffer(7)]], uint index [[thread_position_in_grid]]) {
    const uint parent_cells = p.parent_leaves * p.parent_leaves;
    if (index >= p.candidates * parent_cells) return;
    const uint candidate = index / parent_cells, parent_cell = index % parent_cells;
    const uint left_parent = parent_cell / p.parent_leaves, right_parent = parent_cell % p.parent_leaves;
    const uint leaves = 2 * p.parent_leaves;
    const uint feature = features[p.first_candidate + candidate];
    const uint border = borders[p.first_candidate + candidate];
    const uint type = types[p.first_candidate + candidate];
    const uint top = (maximum[0] >> 23) & 255u;
    const bool valid = feature < p.features && feature >= p.feature_base
        && feature - p.feature_base < p.block_features && border + 1 < p.bins && type <= 1 && top != 255u;
    if (!valid && !parent_cell) atomic_fetch_or_explicit(status + candidate, 1u, memory_order_relaxed);
    ulong sums[4][2];
    for (uint child = 0; child < 4; ++child) { sums[child][0] = 0ul; sums[child][1] = 0ul; }
    if (valid) {
        const device uint* rows = histogram
            + (ulong(feature - p.feature_base) * parent_cells + parent_cell) * 5ul * p.bins * 4ul;
        const uint last = p.bins - 1;
        for (uint part = 0; part < 2; ++part) {
            ulong at[5], before[5], total[5];
            for (uint kind = 0; kind < 5; ++kind) {
                const device uint* row = rows + ulong(kind) * p.bins * 4ul + 2 * part;
                at[kind] = PairHistogramRead(row + 4 * border);
                before[kind] = border ? PairHistogramRead(row + 4 * (border - 1)) : 0ul;
                total[kind] = PairHistogramRead(row + 4 * last);
            }
            if (type == 0) {
                // child bit set = the object's bin is above the border
                sums[0][part] = at[1] + at[3] + at[4];
                sums[1][part] = at[2] - at[3];
                sums[2][part] = at[0] - at[1];
                sums[3][part] = (total[0] - at[0]) + (total[2] - at[2]) + (total[4] - at[4]);
            } else {
                // child bit set = the object's bin differs from the value
                sums[0][part] = at[4] - before[4];
                sums[1][part] = (at[1] - before[1]) + (at[2] - before[2]);
                sums[2][part] = (at[0] - before[0]) + (at[3] - before[3]);
                sums[3][part] = (total[0] + total[2] + total[4]) - sums[0][part] - sums[1][part] - sums[2][part];
            }
        }
        if (left_parent == right_parent) {      // both ends in one child leaf
            sums[0][0] = 0ul; sums[0][1] = 0ul; sums[3][0] = 0ul; sums[3][1] = 0ul;
        }
    }
    const int scale = int(max(top, 1u)) - int(p.quant_bit) - 127;
    for (uint child = 0; child < 4; ++child) {
        const float2 gradient = PairHistogramToFloat(sums[child][0], scale);
        const float2 mass = PairHistogramToFloat(sums[child][1], scale);
        const uint cell = candidate * leaves * leaves + (2 * left_parent + child / 2) * leaves
            + 2 * right_parent + child % 2;
        cells[2 * cell] = float4(gradient.x, mass.x, mass.x, 0.0f);
        cells[2 * cell + 1] = float4(gradient.y, mass.y, mass.y, 0.0f);
    }
}

kernel void BuildPairwiseCandidateOffsets(const device uint* keys [[buffer(0)]],
    device uint* offsets [[buffer(1)]], constant PairwiseCandidateParams& p [[buffer(2)]],
    uint cell [[thread_position_in_grid]]) {
    const uint cells = p.candidates * 4 * p.parent_leaves * p.parent_leaves;
    if (cell > cells) return;
    uint first = 0, last = p.candidates * p.pairs;
    while (first < last) {
        const uint middle = first + (last - first) / 2;
        if (keys[middle] < cell) first = middle + 1;
        else last = middle;
    }
    offsets[cell] = first;
}

kernel void ReducePairwiseCandidateCells(const device uint* offsets [[buffer(0)]],
    const device uint* sorted_edges [[buffer(1)]], const device float4* edges [[buffer(2)]],
    device float4* cells [[buffer(3)]], constant PairwiseCandidateParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]], uint cell [[threadgroup_position_in_grid]]) {
    if (cell >= p.candidates * 4 * p.parent_leaves * p.parent_leaves) return;
    const uint begin = offsets[cell], end = offsets[cell + 1];
    if (begin == end) {
        if (!tid) { cells[2 * cell] = float4(0.0f); cells[2 * cell + 1] = float4(0.0f); }
        return;
    }
    threadgroup float4 high_parts[256], low_parts[256];
    float4 high = float4(0.0f), low = float4(0.0f);
    for (uint index = begin + tid; index < end; index += 256)
        PairMatrixAdd4(high, low, edges[sorted_edges[index]]);
    high_parts[tid] = high; low_parts[tid] = low;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint width = 128; width; width >>= 1) {
        if (tid < width) {
            high = high_parts[tid]; low = low_parts[tid];
            PairMatrixAdd4(high, low, high_parts[tid + width]);
            PairMatrixAdd4(high, low, low_parts[tid + width]);
            high_parts[tid] = high; low_parts[tid] = low;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!tid) { cells[2 * cell] = high_parts[0]; cells[2 * cell + 1] = low_parts[0]; }
}

kernel void AssemblePairwiseCandidateMatrices(const device float4* cells [[buffer(0)]],
    device float* gradients [[buffer(1)]], device float* hessians [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]], constant PairwiseCandidateParams& p [[buffer(4)]],
    uint cell [[thread_position_in_grid]]) {
    const uint leaves = 2 * p.parent_leaves, stride = leaves * leaves;
    if (cell >= p.candidates * stride) return;
    const uint candidate = cell / stride, local = cell % stride;
    const uint row = local / leaves, column = local % leaves;
    const uint mass = p.leaf_method == 1 ? 2 : 1;
    cells += 2 * candidate * stride;
    float4 high = float4(0.0f), low = float4(0.0f);
    if (row != column) {
        // Add the two directed cells in one fixed order for both mirrored
        // entries: the compensated sum depends on its order, and the solver
        // requires an exactly symmetric matrix.
        const uint reverse = column * leaves + row;
        const uint first = min(local, reverse), second = max(local, reverse);
        PairMatrixAdd4(high, low, cells[2 * first]); PairMatrixAdd4(high, low, cells[2 * first + 1]);
        PairMatrixAdd4(high, low, cells[2 * second]); PairMatrixAdd4(high, low, cells[2 * second + 1]);
        hessians[cell] = -(high[mass] + low[mass]);
    } else {
        for (uint other = 0; other < leaves; ++other) {
            if (other == row) continue;
            const uint outgoing = row * leaves + other, incoming = other * leaves + row;
            PairMatrixAdd4(high, low, cells[2 * outgoing]); PairMatrixAdd4(high, low, cells[2 * outgoing + 1]);
            float4 ih = cells[2 * incoming], il = cells[2 * incoming + 1];
            ih.x = -ih.x; il.x = -il.x;
            PairMatrixAdd4(high, low, ih); PairMatrixAdd4(high, low, il);
        }
        gradients[candidate * leaves + row] = high.x + low.x;
        hessians[cell] = high[mass] + low[mass];
        if (!isfinite(gradients[candidate * leaves + row]))
            atomic_fetch_or_explicit(status + candidate, 4u, memory_order_relaxed);
    }
    if (!isfinite(hessians[cell])) atomic_fetch_or_explicit(status + candidate, 4u, memory_order_relaxed);
}
)METAL";
