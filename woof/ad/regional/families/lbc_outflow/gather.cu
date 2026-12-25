// SPDX-License-Identifier: Apache-2.0
// Written by hand for the outflow edge's adjoint: its leaf cotangents added up in one order (handlers.py beside it).
// Lineage of the forward code: gpuwm's own outflow edge (lbc_outflow.cu, Apache-2.0).
//
// Many threads of one launch read the same word: every distance from the edge reads the same first free row, every
// level the same column mass.  The generated adjoint leaves each thread's leaf cotangents on its tape; edge_leaves
// lists them as (key, value), the key naming the input, the word and the entry's own place, so that a sort of the
// keys has one answer; edge_sum_runs adds each word's entries in that order.  No atomic is used and a launch repeats
// to the byte.

// key: input (6 bits), word (36 bits), place in the list (22 bits)
extern "C" __global__
void edge_leaves(const ad::RevNode<double>* __restrict__ nodes, const double* __restrict__ adj,
                 const unsigned int* __restrict__ counts, unsigned int max_nodes, int threads, int room,
                 unsigned int inputs, unsigned long long* __restrict__ key, double* __restrict__ value, int* overflow)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= threads) return;
    const size_t base = (size_t)t*max_nodes;
    int n = 0;
    for (unsigned int i = 0; i < counts[t]; ++i) {
        const ad::RevNode<double>& node = nodes[base + i];
        if (node.p0 != ad::AD_LEAF_TAG || !((inputs >> node.p1) & 1u)) continue;
        const double a = adj[base + i];
        if (a == 0.0) continue;
        if (n == room) { atomicExch(overflow, 1); return; }
        const size_t at = (size_t)t*room + n;
        key[at] = ((unsigned long long)node.p1 << 58) | ((unsigned long long)node.leaf.global_idx << 22) | at;
        value[at] = a;
        ++n;
    }
}

extern "C" __global__
void edge_sum_runs(const unsigned long long* __restrict__ key, const double* __restrict__ value,
                   const int* __restrict__ start, int runs, int total, double* __restrict__ out)
{
    const int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= runs) return;
    const int end = r + 1 < runs ? start[r + 1] : total;
    double sum = 0.0;
    for (int i = start[r]; i < end; ++i) sum += value[key[i] & 0x3FFFFFull];
    out[r] = sum;
}
