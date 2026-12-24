// 0a5d4f9047b3dce4, compute: CS_IrradianceCache_IntegrateIrradianceSH_cb05754f_Wrapped
//
// Native [numthreads(64,1,1)] Wave=NONE replacement for folded Wave64-in-Wave32 stock shader:
//   - Unfolds 2x lane_pairs back to 1 texel/thread on an 8x8 octahedral irradiance probe,
//     removing WaveSize=32 pinning (Alchemist GRF spill cliff) and eliminating ~2x instruction bloat.
//   - Replaces the 7,300-line 6-stage FP16-packed SLM binary tree sum (12 barriers, 705 SLM ops,
//     3,584 B SLM) with WaveActiveSum + a single 896 B SLM wave-partial sum (1 barrier).
//   - Replaces software 16-bit reciprocal integer divisions and redundant legacy 0*NaN guards
//     with native integer division and exact HLSL arithmetic, preserving the 6-neighbor probe
//     blending and 6-tap Lanczos SH deringing windowing bit-faithfully.
//
// Interface matches translated shader PSV0 1:1:
//   b0 space0 (48 B): ud[1].x = table0, ud[1].y = table1, ud[2].x = group_x_base
//   s0 space0; t252 space1 (table_lists); t253 space1 (view_shifts).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

SamplerState samp0 : register(s0, space0);

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint  MAX_BYTE    = 2147483584u;
static const uint  MAX_ELEMENT = 134217727u;
static const float PI_F        = asfloat(0x40490fdbu);
static const float TWO_PI_F    = asfloat(0x40c90fdbu);
static const float QUARTER_PI  = asfloat(0x3f490fdbu);

static const int3 NEIGHBOR_OFF[6] = {
    int3( 1,  0,  0),
    int3(-1,  0,  0),
    int3( 0,  1,  0),
    int3( 0, -1,  0),
    int3( 0,  0,  1),
    int3( 0,  0, -1),
};

static const float WINDOW_W[6] = { 16.7f, 11.3f, 10.0f, 9.0f, 7.0f, 5.6f };

// Padded wave-partial buffers for Wave=NONE (supports SIMD8=8w, SIMD16=4w, SIMD32=2w, SIMD64=1w)
groupshared float g_sh[8][28];
groupshared float g_min[7][8];

uint list_word(uint table_off, uint byte_off)
{
    return table_lists.Load(min(table_off + byte_off, MAX_BYTE));
}

uint view_shift(uint slot)
{
    return view_shifts.Load(min(slot, 2097151u) << 2u);
}

uint shifted_off(uint off, uint sh)
{
    uint s = off + sh;
    return min((s < sh) ? off : s, MAX_BYTE);
}

void decode_cbv(uint e, out uint slot, out uint base)
{
    bool is_heap = (asint(e) < 0);
    slot = min(is_heap ? HEAP_VIEW_SLOT : (e & 0x0FFFFFFFu), NULL_SLOT);
    base = is_heap ? (e << 4u) : 0u;
}

void decode_buf(uint e, out uint slot, out uint base)
{
    bool is_heap = (asint(e) < 0);
    slot = min(is_heap ? HEAP_VIEW_SLOT : (e & 0x0FFFFFFFu), NULL_SLOT);
    base = is_heap ? (e << 4u) : view_shift(e & 0xCFFFFFFFu);
}

uint pack_half2(float lo, float hi)
{
    uint l = f32tof16(clamp(lo, -65504.0f, 65504.0f));
    uint h = f32tof16(clamp(hi, -65504.0f, 65504.0f));
    return l | (h << 16u);
}

// Concentric octahedral square [-1,1]^2 -> unit direction (exact match to stock)
float3 oct_to_dir(float ox, float oy)
{
    float ax = abs(ox);
    float ay = abs(oy);
    float d  = 1.0f - ax - ay;
    float r  = 1.0f - abs(d);
    float phi = (r != 0.0f) ? (QUARTER_PI * ((ay - ax) / r + 1.0f)) : 0.0f;
    float s, c;
    sincos(phi, s, c);
    float rad = r * sqrt(2.0f - r * r);
    float sx  = (ox < 0.0f) ? -abs(c) : abs(c);
    float sy  = (oy < 0.0f) ? -abs(s) : abs(s);
    float sz  = abs(1.0f - r * r);
    return float3(rad * sx, rad * sy, (d < 0.0f) ? -sz : sz);
}

// Unit direction -> concentric octahedral square [-1,1]^2 (exact polynomial from stock)
float2 dir_to_oct(float3 d)
{
    float ax = abs(d.x);
    float ay = abs(d.y);
    float mx = max(ax, ay);
    float mn = min(ax, ay);
    float t  = (mn == 0.0f) ? 0.0f : (mn / (mx + asfloat(0x1f800000u)));
    float p  = t * asfloat(0xbccdf082u) + asfloat(0x3d2ba368u);
    p = p * t + asfloat(0x3db4962eu);
    p = p * t + asfloat(0xbe7d450eu);
    p = p * t + asfloat(0x3bc9c25au);
    p = p * t + asfloat(0x3f22dfbeu);
    float phi = (ax < ay) ? (asfloat(0x3f7fffbcu) - p * t) : (p * t + asfloat(0x36887c4bu));
    float r   = sqrt(max(0.0f, 1.0f - abs(d.z)));
    float u   = r - r * phi;
    float v   = r * phi;
    if (d.z < 0.0f)
    {
        float u2 = 1.0f - v;
        float v2 = 1.0f - u;
        u = u2;
        v = v2;
    }
    return float2((d.x < 0.0f) ? -u : u, (d.y < 0.0f) ? -v : v);
}

// Exact 24-bit LCG hash matching stock lines 394-495 / 1185-1391
float2 hash24_jitter(uint sx, uint sy, uint sz, uint lane_lcg)
{
    uint hx = (sx & 0xFFFFFFu) * 12616645u + 1013904223u;
    uint hy = (sy & 0xFFFFFFu) * 12616645u + 1013904223u;
    uint hz = (sz & 0xFFFFFFu) * 12616645u + 1013904223u;

    uint a = ((hy & 0xFFFFFFu) * (lane_lcg & 0xFFFFFFu)) + hx;
    uint b = ((a  & 0xFFFFFFu) * (hz       & 0xFFFFFFu)) + hy;
    uint c = ((a  & 0xFFFFFFu) * (b        & 0xFFFFFFu)) + hz;
    uint d = ((b  & 0xFFFFFFu) * (c        & 0xFFFFFFu)) + lane_lcg;

    uint a2 = (a >> 12u) ^ a;
    uint b2 = (b >> 12u) ^ b;
    uint c2 = (c >> 12u) ^ c;
    uint d2 = (d >> 12u) ^ d;

    uint r0 = (((b2 & 0xFFFFFFu) * (d2 & 0xFFFFFFu)) + a2);
    uint r1 = (((r0 & 0xFFFFFFu) * (c2 & 0xFFFFFFu)) + b2);
    return float2((float)(r0 & 0xFFFFFFu), (float)(r1 & 0xFFFFFFu)) * asfloat(0x33800000u) - 0.5f;
}

float group_min_64(float v, uint gtid, uint slot)
{
    float wmin = WaveActiveMin(v);
    uint  wlen = WaveGetLaneCount();
    uint  wid  = gtid / wlen;
    uint  nw   = 64u / wlen;
    if (WaveIsFirstLane())
        g_min[slot][wid] = wmin;
    GroupMemoryBarrierWithGroupSync();
    float m = g_min[slot][0];
    [unroll]
    for (uint i = 1u; i < 8u; ++i)
    {
        if (i < nw)
            m = min(m, g_min[slot][i]);
    }
    return m;
}

void lanczos_weights(float w, out float w1, out float w2)
{
    float inv_w = 1.0f / w;
    float a1 = PI_F * inv_w;
    float a2 = TWO_PI_F * inv_w;
    float s1 = abs(sin(a1)) / abs(a1);
    float s2 = abs(sin(a2)) / abs(a2);
    float s1_2 = s1 * s1;
    float s2_2 = s2 * s2;
    w1 = s1_2 * s1_2;
    w2 = s2_2 * s2_2;
}

[numthreads(64, 1, 1)]
void main(uint3 gid_in : SV_GroupID, uint gtid : SV_GroupIndex)
{
    uint gid    = gid_in.x + ud[2].x;
    uint t0_off = (ud[1].x >> 5u) << 2u;
    uint t1_off = (ud[1].y >> 5u) << 2u;

    uint tx = gtid & 7u;
    uint ty = gtid >> 3u;
    float fx = (float)tx + 0.5f;
    float fy = (float)ty + 0.5f;
    uint lane_lcg = gtid * 12616645u + 1013904223u;

    // Group-uniform probe header
    uint slot_t1_0 = min(list_word(t1_off, 0u) & 0xCFFFFFFFu, NULL_SLOT);
    Buffer<float4> buf_t1_0 = ResourceDescriptorHeap[slot_t1_0];
    float2 hdr_f = buf_t1_0[min(gid, MAX_ELEMENT)].xy;
    uint u0 = asuint(hdr_f.x);
    uint u1 = asuint(hdr_f.y);

    uint probe_lin = u0 & 0x0FFFFFFFu;
    uint cascade   = u0 >> 29u;
    uint atlas_x   = u1 & 127u;
    uint atlas_y   = u1 >> 7u;

    // Grid dimensions & cascade bounds from t0+80
    uint s0_80, b0_80;
    decode_buf(list_word(t0_off, 80u), s0_80, b0_80);
    ByteAddressBuffer cb0_80 = ResourceDescriptorHeap[s0_80];
    uint2 grid_dim = cb0_80.Load2(b0_80 + 1420u);
    uint  nx       = max(grid_dim.x, 1u);
    uint  nz       = max(grid_dim.y, 1u);
    uint  nxz      = nx * nz;

    uint gx = probe_lin / nxz;
    uint gy = (probe_lin / nz) % nx;
    uint gz = probe_lin % nz;

    float4 cas_c = asfloat(cb0_80.Load4(shifted_off(1428u + (cascade << 4u), b0_80)));
    float  cas_hz = asfloat(cb0_80.Load(shifted_off(1520u + (cascade << 4u), b0_80)));

    float inv_nx = 1.0f / (float)nx;
    float inv_nz = 1.0f / (float)nz;
    float3 probe_pos = float3(
        (((float)gx + 0.5f) * inv_nx * 2.0f - 1.0f) * cas_c.w + cas_c.x,
        (((float)gy + 0.5f) * inv_nx * 2.0f - 1.0f) * cas_c.w + cas_c.y,
        (((float)gz + 0.5f) * inv_nz * 2.0f - 1.0f) * cas_hz  + cas_c.z
    );

    uint2 w_t1_16 = table_lists.Load2(min(t1_off + 16u, MAX_BYTE));
    uint s1_16, b1_16;
    decode_cbv(w_t1_16.x, s1_16, b1_16);
    ByteAddressBuffer cb1_16 = ResourceDescriptorHeap[s1_16];
    float3 cam_pos = asfloat(cb1_16.Load4(b1_16 + 192u).xyz);

    uint s1_20, b1_20;
    decode_cbv(w_t1_16.y, s1_20, b1_20);
    ByteAddressBuffer cb1_20 = ResourceDescriptorHeap[s1_20];
    float  jitter_s = asfloat(cb1_20.Load4(b1_20).z);
    uint4  c20_304  = cb1_20.Load4(b1_20 + 304u);

    float3 cell_f = floor((probe_pos - 0.25f) - cam_pos);
    float2 jit    = hash24_jitter(asuint(cell_f.x), asuint(cell_f.y), asuint(cell_f.z), lane_lcg);

    float3 dir = oct_to_dir((fx + jitter_s * jit.x) * 0.25f - 1.0f,
                            (fy + jitter_s * jit.y) * 0.25f - 1.0f);

    // Scales from t0+68
    uint s0_68, b0_68;
    decode_buf(list_word(t0_off, 68u), s0_68, b0_68);
    ByteAddressBuffer cb0_68 = ResourceDescriptorHeap[s0_68];
    float2 scales = asfloat(cb0_68.Load2(b0_68 + 8u));
    float  scale_in  = scales.x;
    float  scale_out = scales.y;

    uint base_x = (atlas_x * 10u) | 1u;
    uint base_y = (atlas_y * 10u) | 1u;

    uint slot_rad = min(list_word(t1_off, 8u) & 0xCFFFFFFFu, NULL_SLOT);
    Texture2D<float4> tex_rad = ResourceDescriptorHeap[slot_rad];
    float3 rad = tex_rad.Load(int3(base_x + tx, base_y + ty, 0)).xyz * scale_in;

    // Optional 6-neighbor probe irradiance sharing
    if ((asint(c20_304.x >> 16u)) >= 1)
    {
        uint cascade_stride = cb1_20.Load4(b1_20 + 16u).y;
        uint cascade_base   = cascade * cascade_stride;

        uint slot_flags = min(list_word(t0_off, 88u) & 0xCFFFFFFFu, NULL_SLOT);
        Buffer<float4> buf_flags = ResourceDescriptorHeap[slot_flags];
        uint probe_flags = asuint(buf_flags[min(cascade_base + probe_lin, MAX_ELEMENT)].x);

        if (((probe_flags >> 29u) & 1u) == 0u)
        {
            float3 dir_c = oct_to_dir(fx * 0.25f - 1.0f, fy * 0.25f - 1.0f);

            uint slot_exp = min(list_word(t0_off, 236u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_exp = ResourceDescriptorHeap[slot_exp];
            float  exp_v   = tex_exp.Load(int3(0, 0, 0)).x;
            float4 c20_512 = asfloat(cb1_20.Load4(b1_20 + 512u));
            float  luma_k  = c20_512.z * exp_v + c20_512.w;

            float luma0 = dot(rad, float3(asfloat(0x3e59999au), asfloat(0x3f372474u), asfloat(0x3d93a92au)));
            float w0    = 1.0f / (luma_k * luma0 + 1.0f);
            float3 acc_rad = rad * w0;
            float  acc_w   = w0;

            uint slot_vis = min(list_word(t1_off, 4u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_vis = ResourceDescriptorHeap[slot_vis];

            uint qx = nx >> 2u;
            uint qz = nz >> 2u;
            uint qx_hi = qx * 3u - 1u;
            uint qz_hi = qz * 3u - 1u;
            float2 atlas_center = float2((float)base_x + 4.0f, (float)base_y + 4.0f);
            float2 inv_vis_dim  = asfloat(cb0_80.Load2(b0_80 + 1748u));

            [loop]
            for (int n = 0; n < 6; ++n)
            {
                int3 ng = int3((int)gx, (int)gy, (int)gz) + NEIGHBOR_OFF[n];
                if (ng.x < 0 || ng.y < 0 || ng.z < 0 ||
                    (uint)ng.x >= nx || (uint)ng.y >= nx || (uint)ng.z >= nz)
                    continue;

                if (cascade != 0u)
                {
                    if ((uint)ng.x > qx && (uint)ng.y > qx && (uint)ng.z > qz &&
                        (uint)ng.x < qx_hi && (uint)ng.y < qx_hi && (uint)ng.z < qz_hi)
                        continue;
                }

                uint n_lin   = ((uint)ng.x * nx + (uint)ng.y) * nz + (uint)ng.z;
                uint n_flags = asuint(buf_flags[min(cascade_base + n_lin, MAX_ELEMENT)].x);
                if (n_flags == 0xFFFFFFFFu)
                    continue;
                uint x_flags = n_flags ^ probe_flags;
                if (((n_flags >> 29u) & 1u) != 0u || ((x_flags >> 17u) & 4095u) != 0u)
                    continue;
                if (((x_flags >> 29u) & 4u) != 0u)
                    continue;

                uint n_ax = n_flags & 127u;
                uint n_ay = (n_flags >> 7u) & 1023u;
                uint n_bx = (n_ax * 10u) | 1u;
                uint n_by = (n_ay * 10u) | 1u;

                float3 n_pos = float3(
                    (((float)ng.x + 0.5f) * inv_nx * 2.0f - 1.0f) * cas_c.w + cas_c.x,
                    (((float)ng.y + 0.5f) * inv_nx * 2.0f - 1.0f) * cas_c.w + cas_c.y,
                    (((float)ng.z + 0.5f) * inv_nz * 2.0f - 1.0f) * cas_hz  + cas_c.z
                );
                float3 delta = n_pos - probe_pos;
                float  dist2 = dot(delta, delta);
                float  inv_d = rsqrt(dist2);
                float3 n_to_p_dir = delta * inv_d;

                float2 oct_d = dir_to_oct(n_to_p_dir);
                float2 vis_uv = (atlas_center + oct_d * 4.0f) * inv_vis_dim;
                float  vis_d  = tex_vis.SampleLevel(samp0, vis_uv, 0.0f).x;

                float3 n_rad  = tex_rad.Load(int3(n_bx + tx, n_by + ty, 0)).xyz * scale_in;
                float  n_hitd = abs(tex_vis.Load(int3(n_bx + tx, n_by + ty, 0)).x);

                float3 n_cell = floor((n_pos - 0.25f) - cam_pos);
                float2 n_jit  = hash24_jitter(asuint(n_cell.x), asuint(n_cell.y), asuint(n_cell.z), lane_lcg);
                float3 n_dir  = oct_to_dir((fx + jitter_s * n_jit.x) * 0.25f - 1.0f,
                                           (fy + jitter_s * n_jit.y) * 0.25f - 1.0f);

                float  n_luma = dot(n_rad, float3(asfloat(0x3e59999au), asfloat(0x3f372474u), asfloat(0x3d93a92au)));
                float  nw_base = (1.0f / (1.0f + (float)(NEIGHBOR_OFF[n].x * NEIGHBOR_OFF[n].x + NEIGHBOR_OFF[n].y * NEIGHBOR_OFF[n].y + NEIGHBOR_OFF[n].z * NEIGHBOR_OFF[n].z)))
                               * (1.0f / (luma_k * n_luma + 1.0f));
                float  vis_ok  = (abs(vis_d) > sqrt(dist2)) ? 1.0f : 0.0f;
                float  hit_ok  = (n_hitd > 0.0f) ? 1.0f : 0.0f;
                float  w_vis   = nw_base * vis_ok * hit_ok;

                float3 hit_vec = delta + n_dir * n_hitd;
                float3 hit_dir = hit_vec * rsqrt(dot(hit_vec, hit_vec));
                float  align   = saturate(8.0f * (dot(hit_dir, dir_c) - 0.875f));
                float  w_final = w_vis * align;

                acc_rad += n_rad * w_final;
                acc_w   += w_final;
            }
            rad = acc_rad / acc_w;
        }
    }

    // Project onto L2 Spherical Harmonics (9 RGB bands = 27 floats)
    float3 c_out = rad * scale_out;
    float3 c_pi  = c_out * asfloat(0x3e490fdbu); // * (PI / 16)

    float b_y00  = asfloat(0x3d62dfcfu); // 0.28209479 * (PI/16)
    float b_y1m1 = asfloat(0x3efa2a2cu) * dir.y;
    float b_y10  = asfloat(0x3efa2a2cu) * dir.z;
    float b_y1p1 = asfloat(0x3efa2a2cu) * dir.x;
    float b_y2m2 = asfloat(0x3f8bd89du) * dir.x * dir.y;
    float b_y2m1 = asfloat(0x3f8bd89du) * dir.y * dir.z;
    float b_y20  = asfloat(0x3f723897u) * (dir.z * dir.z) + asfloat(0xbea17b0fu);
    float b_y2p1 = asfloat(0x3f8bd89du) * dir.x * dir.z;
    float b_y2p2 = asfloat(0x3f0bd89du) * (dir.x * dir.x - dir.y * dir.y);

    float sh[27];
    // L0 (0..2)
    sh[ 0] = c_out.x * b_y00;  sh[ 1] = c_out.y * b_y00;  sh[ 2] = c_out.z * b_y00;
    // L1: Y1m1 (3..5), Y10 (6..8), Y1p1 (9..11)
    sh[ 3] = c_pi.x * b_y1m1;  sh[ 4] = c_pi.y * b_y1m1;  sh[ 5] = c_pi.z * b_y1m1;
    sh[ 6] = c_pi.x * b_y10;   sh[ 7] = c_pi.y * b_y10;   sh[ 8] = c_pi.z * b_y10;
    sh[ 9] = c_pi.x * b_y1p1;  sh[10] = c_pi.y * b_y1p1;  sh[11] = c_pi.z * b_y1p1;
    // L2: Y2m2 (12..14), Y2m1 (15..17), Y20 (18..20), Y2p1 (21..23), Y2p2 (24..26)
    sh[12] = c_pi.x * b_y2m2;  sh[13] = c_pi.y * b_y2m2;  sh[14] = c_pi.z * b_y2m2;
    sh[15] = c_pi.x * b_y2m1;  sh[16] = c_pi.y * b_y2m1;  sh[17] = c_pi.z * b_y2m1;
    sh[18] = c_pi.x * b_y20;   sh[19] = c_pi.y * b_y20;   sh[20] = c_pi.z * b_y20;
    sh[21] = c_pi.x * b_y2p1;  sh[22] = c_pi.y * b_y2p1;  sh[23] = c_pi.z * b_y2p1;
    sh[24] = c_pi.x * b_y2p2;  sh[25] = c_pi.y * b_y2p2;  sh[26] = c_pi.z * b_y2p2;

    // Wave=NONE 64-thread reduction (1 barrier, 896 B SLM vs 12 barriers & 3,584 B stock!)
    uint wlen = WaveGetLaneCount();
    uint wid  = gtid / wlen;
    uint nw   = 64u / wlen;

    [unroll]
    for (uint c = 0u; c < 27u; ++c)
    {
        float ws = WaveActiveSum(sh[c]);
        if (WaveIsFirstLane())
            g_sh[wid][c] = ws;
    }
    GroupMemoryBarrierWithGroupSync();

    float dering = asfloat(c20_304.y);
    if (dering <= 0.0f && gtid != 0u)
        return;

    // Sum wave partials (1..8 waves)
    float total[27];
    [unroll]
    for (uint c = 0u; c < 27u; ++c)
    {
        float s = g_sh[0][c];
        [unroll]
        for (uint w = 1u; w < 8u; ++w)
        {
            if (w < nw)
                s += g_sh[w][c];
        }
        total[c] = s;
    }

    // Optional Lanczos SH deringing windowing (eliminates negative irradiance lobes)
    if (dering > 0.0f)
    {
        float r_y00  = asfloat(0x3f62dfcfu);
        float r_y1m1 = asfloat(0x3f82fc67u) * dir.y;
        float r_y10  = asfloat(0x3f82fc67u) * dir.z;
        float r_y1p1 = asfloat(0x3f82fc67u) * dir.x;
        float r_y2m2 = asfloat(0x3f5bab79u) * dir.x * dir.y;
        float r_y2m1 = asfloat(0x3f5bab79u) * dir.y * dir.z;
        float r_y20  = asfloat(0x3f3e3d6fu) * (dir.z * dir.z) + asfloat(0xbe7da73eu);
        float r_y2p1 = asfloat(0x3f5bab79u) * dir.x * dir.z;
        float r_y2p2 = asfloat(0x3edbab79u) * (dir.x * dir.x - dir.y * dir.y);

        float3 L0 = float3(total[0], total[1], total[2]) * r_y00;
        float3 L1 = float3(total[3], total[4], total[5]) * r_y1m1
                  + float3(total[6], total[7], total[8]) * r_y10
                  + float3(total[9], total[10], total[11]) * r_y1p1;
        float3 L2 = float3(total[12], total[13], total[14]) * r_y2m2
                  + float3(total[15], total[16], total[17]) * r_y2m1
                  + float3(total[18], total[19], total[20]) * r_y20
                  + float3(total[21], total[22], total[23]) * r_y2p1
                  + float3(total[24], total[25], total[26]) * r_y2p2;

        float3 ir0   = L0 + L1 + L2;
        float  min_v = group_min_64(min(min(ir0.x, ir0.y), ir0.z), gtid, 0u);

        if (min_v < 0.0f)
        {
            float prev_min = min_v;
            float cur_min  = min_v;
            int   hit_k    = -1;

            [loop]
            for (int k = 0; k < 6; ++k)
            {
                float w1, w2;
                lanczos_weights(WINDOW_W[k], w1, w2);
                float3 ir = L0 + L1 * w1 + L2 * w2;
                prev_min = cur_min;
                cur_min  = group_min_64(min(min(ir.x, ir.y), ir.z), gtid, (uint)(k + 1));
                hit_k    = k;
                if (cur_min >= 0.0f)
                    break;
            }

            if (gtid == 0u && hit_k >= 0)
            {
                float w_use = WINDOW_W[hit_k];
                if (hit_k >= 1 && prev_min < 0.0f && cur_min > 0.0f)
                {
                    float frac = cur_min / (abs(prev_min) + cur_min);
                    w_use = lerp(WINDOW_W[hit_k], WINDOW_W[hit_k - 1], frac);
                }
                float w1_f, w2_f;
                lanczos_weights(w_use, w1_f, w2_f);
                float blend = saturate(dering);
                float s1 = lerp(1.0f, w1_f, blend);
                float s2 = lerp(1.0f, w2_f, blend);

                [unroll]
                for (uint i = 3u; i < 12u; ++i)
                    total[i] *= s1;
                [unroll]
                for (uint j = 12u; j < 27u; ++j)
                    total[j] *= s2;
            }
        }
    }

    if (gtid != 0u)
        return;

    // Pack 27 SH floats + 0.0 into 14 half2 dwords (56 bytes) in exact RAGE layout:
    //   half4[0]: (R_Y00,  G_Y00,  B_Y00,  R_Y1p1)
    //   half4[1]: (R_Y1m1, G_Y1m1, B_Y1m1, G_Y1p1)
    //   half4[2]: (R_Y10,  G_Y10,  B_Y10,  B_Y1p1)
    //   half4[3]: (R_Y2p1, G_Y2p1, B_Y2p1, R_Y2p2)
    //   half4[4]: (R_Y2m1, G_Y2m1, B_Y2m1, G_Y2p2)
    //   half4[5]: (R_Y2m2, G_Y2m2, B_Y2m2, B_Y2p2)
    //   half4[6]: (R_Y20,  G_Y20,  B_Y20,  0.0)
    uint4 out0 = uint4(
        pack_half2(total[ 0], total[ 1]),
        pack_half2(total[ 2], total[ 9]),
        pack_half2(total[ 3], total[ 4]),
        pack_half2(total[ 5], total[10])
    );
    uint4 out1 = uint4(
        pack_half2(total[ 6], total[ 7]),
        pack_half2(total[ 8], total[11]),
        pack_half2(total[21], total[22]),
        pack_half2(total[23], total[24])
    );
    uint4 out2 = uint4(
        pack_half2(total[15], total[16]),
        pack_half2(total[17], total[25]),
        pack_half2(total[12], total[13]),
        pack_half2(total[14], total[26])
    );
    uint2 out3 = uint2(
        pack_half2(total[18], total[19]),
        pack_half2(total[20], 0.0f)
    );

    uint w12    = list_word(t1_off, 12u);
    uint slot12 = min(w12 & 0xCFFFFFFFu, NULL_SLOT);
    uint sh12   = (asint(w12) < 0) ? 0u : view_shift(slot12);
    uint base12 = u1 * 56u;

    RWByteAddressBuffer uav_sh = ResourceDescriptorHeap[slot12];
    uav_sh.Store4(shifted_off(base12,       sh12), out0);
    uav_sh.Store4(shifted_off(base12 + 16u, sh12), out1);
    uav_sh.Store4(shifted_off(base12 + 32u, sh12), out2);
    uav_sh.Store2(shifted_off(base12 + 48u, sh12), out3);
}
