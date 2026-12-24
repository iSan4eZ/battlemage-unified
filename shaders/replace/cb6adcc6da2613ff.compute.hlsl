// cb6adcc6da2613ff, compute: CS_ScreenProbes_EvaluateRayRequests_RayBinning_19e9e6fd_Wrapped
//
// Wave-size-agnostic (Wave=NONE) replacement targeting Intel Arc A580 93.5% L3 atomic stall:
//   - Replaces per-lane global InterlockedAdd(..., 1) on ray bin counters (base_bin | octant,
//     where base_bin is group-uniform and octant is 0..7) with a converged wave-uniform
//     bitmask reduction (WaveActiveBitOr + firstbitlow + WaveActiveCountBits), cutting global
//     binning atomics 4x-32x with zero SLM and zero barriers.
//   - Replaces the 80-instruction software reciprocal division with native integer division on
//     group-uniform probe coordinates.
//   - Wave-reduces probe motion speed atomic (skipping zero sums) and eliminates redundant
//     t252/t253 descriptor re-fetches and legacy 0*NaN guards.
//
// Interface matches translated shader PSV0 1:1:
//   b0 space0 (32 B): ud[1].x = table0, ud[1].y = table1, ud[1].z = group_x_base
//   s0, s1 space0; t252 space1 (table_lists); t253 space1 (view_shifts);
//   t255 space1 (view_strides, declared only under -DLARP_COMMITTED_GUARD via intel_table_atomics.hlsli).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

SamplerState samp0 : register(s0, space0);
SamplerState samp1 : register(s1, space0);

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
#include "intel_table_atomics.hlsli"

static const uint MAX_BYTE    = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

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

float mul_legacy(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

void uav_atomic_add(uint slot, uint off, uint addend)
{
    uint prev;
#ifdef LARP_COMMITTED_GUARD
    intel_table_atomic_add(slot, off, addend, prev);
#else
    RWByteAddressBuffer uav = ResourceDescriptorHeap[slot];
    uav.InterlockedAdd(off, addend, prev);
#endif
}

[numthreads(32, 1, 1)]
void main(uint3 gid_in : SV_GroupID, uint gtid : SV_GroupIndex)
{
    uint gid        = gid_in.x + ud[1].z;
    uint global_tid = (gid << 5u) + gtid;
    uint probe_idx  = global_tid >> 7u;

    uint t0_off = (ud[1].x >> 5u) << 2u;
    uint t1_off = (ud[1].y >> 5u) << 2u;

    // Group-uniform probe bounds check
    uint s0_112, b0_112;
    decode_buf(list_word(t0_off, 112u), s0_112, b0_112);
    ByteAddressBuffer cb0_112 = ResourceDescriptorHeap[s0_112];
    uint2 dim0 = cb0_112.Load2(b0_112 + 1796u);

    uint s1_64, b1_64;
    decode_cbv(list_word(t1_off, 64u), s1_64, b1_64);
    ByteAddressBuffer cb1_64 = ResourceDescriptorHeap[s1_64];
    uint4 c64_496 = cb1_64.Load4(b1_64 + 496u);

    uint max_probes = (dim0.x * dim0.y) * c64_496.y;
    if (probe_idx >= max_probes)
        return;

    // Probe header (group-uniform: 128 rays per probe, 32 threads per group)
    uint s1_16, b1_16;
    decode_buf(list_word(t1_off, 16u), s1_16, b1_16);
    ByteAddressBuffer probe_buf = ResourceDescriptorHeap[s1_16];
    uint3 hdr = probe_buf.Load3(shifted_off(probe_idx * 12u, b1_16));
    float probe_z = asfloat(hdr.y);
    if (!(0.0f <= probe_z))
        return;

    // Per-thread ray request
    uint slot_req = min(list_word(t1_off, 52u) & 0xCFFFFFFFu, NULL_SLOT);
    RWBuffer<float4> uav_req = ResourceDescriptorHeap[slot_req];
    uint elem_tid = min(global_tid, MAX_ELEMENT);
    uint ray_req = asuint(uav_req[elem_tid].x);
    if (asint(ray_req) < 0)
        return;

    uint probe_x     = hdr.x & 8191u;
    uint probe_y     = (hdr.x >> 13u) & 8191u;
    uint ray_u_int   = ray_req & 8191u;
    uint ray_v_int   = (ray_req >> 13u) & 8191u;
    uint octant      = (ray_req >> 26u) & 7u;
    uint req_sign    = ray_req >> 31u;
    uint ray_in_prb  = global_tid & 127u;

    float ray_u_norm = (float)ray_u_int * asfloat(0x39000400u); // 1/8191
    float ray_v_norm = (float)ray_v_int * asfloat(0x39000400u);

    // Probe info + count
    uint slot_t1_0 = min(list_word(t1_off, 0u) & 0xCFFFFFFFu, NULL_SLOT);
    Buffer<float4> buf_t1_0 = ResourceDescriptorHeap[slot_t1_0];
    uint probe_info = asuint(buf_t1_0[probe_idx].x);

    uint2 w_t1_8 = table_lists.Load2(min(t1_off + 8u, MAX_BYTE));
    uint slot_t1_8 = min(w_t1_8.x & 0xCFFFFFFFu, NULL_SLOT);
    Buffer<float4> buf_t1_8 = ResourceDescriptorHeap[slot_t1_8];
    uint probe_count = asuint(buf_t1_8[probe_info >> 8u].x);

    // Camera inverse-projection rows from t1+12
    uint s1_12, b1_12;
    decode_buf(w_t1_8.y, s1_12, b1_12);
    ByteAddressBuffer cb1_12 = ResourceDescriptorHeap[s1_12];
    float3 r16 = asfloat(cb1_12.Load4(b1_12 + 16u).xyz);
    float3 r28 = asfloat(cb1_12.Load4(b1_12 + 28u).xyz);
    float3 r40 = asfloat(cb1_12.Load4(b1_12 + 40u).xyz);
    float4 r68 = asfloat(cb1_12.Load4(b1_12 + 68u)); // .xy = res, .zw = inv_res

    float ndc_x = (((float)probe_x + 0.5f) * r68.z) * 2.0f - 1.0f;
    float ndc_y = (((float)probe_y + 0.5f) * r68.w) * -2.0f + 1.0f;

    float3 ray_dir_cam = float3(
        r16.x * ndc_x + r16.y * ndc_y + r16.z,
        r28.x * ndc_x + r28.y * ndc_y + r28.z,
        r40.x * ndc_x + r40.y * ndc_y + r40.z
    );
    float3 start_pos = ray_dir_cam * probe_z; // (x=%205, y=%204, z=%203)

    float ratio = (probe_count != 0u) ? ((float)(probe_info & 255u) / (float)probe_count) : 1.0f;

    bool bit26     = ((hdr.x >> 26u) & 1u) != 0u;
    bool gt119     = ray_in_prb > 119u;
    bool gt31      = ray_in_prb > 31u;
    bool skip_flag = bit26 && gt119;

    uint out_flag = req_sign;
    if (gt31 && !skip_flag)
    {
        uint c448 = cb1_64.Load4(b1_64 + 448u).x;
        uint lim = (uint)(ratio * (float)min(c448, probe_count));
        out_flag = ((ray_in_prb - 32u) <= lim) ? req_sign : 1u;
    }

    uint   hit_flag = 0u;
    float3 end_pos  = start_pos; // (x, y, z)

    if (out_flag == 0u && !skip_flag)
    {
        // Concentric octahedral decode -> unit direction
        float ox = ray_u_norm * 2.0f - 1.0f;
        float oy = ray_v_norm * 2.0f - 1.0f;
        float abs_ox = abs(ox);
        float abs_oy = abs(oy);
        float d1 = 1.0f - (abs_ox + abs_oy);
        float r = 1.0f - abs(d1);
        float phi = (r != 0.0f) ? (asfloat(0x3f490fdbu) * ((abs_oy - abs_ox) / r + 1.0f)) : 0.0f;
        float s_phi, c_phi;
        sincos(phi, s_phi, c_phi);
        float radial = r * sqrt(2.0f - r * r);
        float dx_s = (ox < 0.0f) ? -abs(c_phi) : abs(c_phi);
        float dy_s = (oy < 0.0f) ? -abs(s_phi) : abs(s_phi);
        float dz_abs = abs(1.0f - r * r);
        float3 dir = float3(radial * dx_s, radial * dy_s, (d1 < 0.0f) ? -dz_abs : dz_abs);

        uint4 c64_160 = cb1_64.Load4(b1_64 + 160u);
        uint4 c64_304 = cb1_64.Load4(b1_64 + 304u);
        uint4 c64_480 = cb1_64.Load4(b1_64 + 480u);
        uint4 c64_32  = cb1_64.Load4(b1_64 + 32u);

        int   steps      = asint(c64_304.w);
        float inv_steps  = 1.0f / (float)steps;
        float thick_mul  = asfloat(c64_304.z);

        uint s1_60, b1_60;
        decode_cbv(list_word(t1_off, 60u), s1_60, b1_60);
        ByteAddressBuffer cb1_60 = ResourceDescriptorHeap[s1_60];
        float  c60_80y = asfloat(cb1_60.Load4(b1_60 + 80u).y);
        float4 m0      = asfloat(cb1_60.Load4(b1_60 + 352u));
        float4 m1      = asfloat(cb1_60.Load4(b1_60 + 368u));
        float4 m2      = asfloat(cb1_60.Load4(b1_60 + 384u));
        float4 m3      = asfloat(cb1_60.Load4(b1_60 + 400u));

        float scale_z = max(1.0f, (asfloat(c64_480.x) * probe_z) / c60_80y);
        float ray_len = min(min(probe_z, asfloat(c64_160.z) * scale_z), asfloat(c64_160.w));
        float3 ray_end = start_pos + dir * ray_len;

        float4 clip0 = m0 * start_pos.x + m1 * start_pos.y + m2 * start_pos.z + m3;
        float4 clip1 = m0 * ray_end.x   + m1 * ray_end.y   + m2 * ray_end.z   + m3;
        float3 ndc0  = clip0.xyz / clip0.w;
        float3 ndc1  = clip1.xyz / clip1.w;

        float2 uv0 = float2(ndc0.x * 0.5f + 0.5f, -ndc0.y * 0.5f + 0.5f);
        float  z0  = ndc0.z;

        float2 d_ndc = ndc1.xy - ndc0.xy;
        float  d_z   = ndc1.z  - ndc0.z;
        float  max_d = max(abs(d_ndc.x), abs(d_ndc.y));
        float  sel_n = (max_d == abs(d_ndc.x)) ? ndc0.x : ndc0.y;
        float  clip_t = min(1.0f, (1.0f - abs(sel_n)) / max_d);

        float2 duv = float2(0.5f * d_ndc.x * clip_t, -0.5f * d_ndc.y * clip_t);
        float  dz  = d_z * clip_t;
        float  thickness = (thick_mul * abs(dz)) * inv_steps;

        float t_hit        = 1.0f;
        float first_behind = 0.0f;
        float found        = 0.0f;

        if (steps > 1)
        {
            // Exact 24-bit LCG jitter
            uint a = (c64_32.z & 0xFFFFFFu);
            uint b = (ray_in_prb * 12616645u + 1013904223u);
            uint c = (a * 12616645u + 1013904223u);
            uint d = ((c & 0xFFFFFFu) * 3110692u + b);
            uint e = ((d & 0xFFFFFFu) * 3110692u + c);
            uint f = ((d & 0xFFFFFFu) * (e & 0xFFFFFFu) + 1026520868u);
            uint e2 = (e >> 12u) ^ e;
            uint f2 = (f >> 12u) ^ f;
            uint d2 = (d >> 12u) ^ d;
            uint h24 = (((e2 & 0xFFFFFFu) * (f2 & 0xFFFFFFu)) + d2) & 0xFFFFFFu;

            float t = ((float)h24 * asfloat(0x33800000u)) * inv_steps + inv_steps;

            uint slot_hiz = min(list_word(t1_off, 28u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_hiz = ResourceDescriptorHeap[slot_hiz];

            float sd0 = tex_hiz.SampleLevel(samp0, uv0 + duv * t, 0.0f).x;
            float diff = (z0 + dz * t) - sd0;
            if (diff < 0.0f)
                first_behind = t;

            if (abs(thickness + diff) < thickness)
            {
                float denom = max(asfloat(0x38d1b717u), -diff);
                t_hit = t - inv_steps * saturate((-diff) / denom);
                found = 1.0f;
            }
            else
            {
                float prev_diff = diff;
                bool  hit_loop  = false;
                int   limit     = steps - 1;
                [loop]
                for (int i = 1; i < limit; ++i)
                {
                    t += inv_steps;
                    float sd = tex_hiz.SampleLevel(samp0, uv0 + duv * t, 0.0f).x;
                    diff = (z0 + dz * t) - sd;
                    if (diff < 0.0f && first_behind == 0.0f)
                        first_behind = t;
                    if (abs(thickness + diff) < thickness)
                    {
                        hit_loop = true;
                        break;
                    }
                    prev_diff = diff;
                }
                if (hit_loop)
                {
                    float denom = max(asfloat(0x38d1b717u), prev_diff - diff);
                    t_hit = t - inv_steps * saturate((-diff) / denom);
                    found = 1.0f;
                }
                else
                {
                    t_hit = 1.0f;
                    found = 0.0f;
                }
            }
        }

        float  t_sat = saturate(t_hit);
        float2 uv    = uv0 + duv * t_sat;
        float  rz    = z0  + dz  * t_sat;

        uint slot_dep = min(list_word(t1_off, 36u) & 0xCFFFFFFFu, NULL_SLOT);
        Texture2D<float4> tex_dep = ResourceDescriptorHeap[slot_dep];
        float4 g = tex_dep.GatherRed(samp0, uv);
        float  min_d = min(min(g.x, g.y), min(g.z, g.w));

        float valid = min(found, (abs(min_d - rz) < thickness) ? 1.0f : 0.0f);

        float2 final_uv = uv;
        float  final_d  = min_d;
        if (!(valid > 0.0f))
        {
            if (first_behind > 0.0f)
            {
                float t_fb = max(0.0f, first_behind - 2.0f * inv_steps);
                final_uv = uv0 + duv * t_fb;
                final_d  = z0  + dz  * t_fb;
            }
            else
            {
                final_d = rz;
            }
        }

        float2 proj_z = asfloat(cb1_12.Load2(b1_12 + 8u));
        float  z_num  = proj_z.x;
        float  z_bias = proj_z.y + 1.0f;
        float  lin_z  = z_num / (z_bias - final_d);

        if (valid == 0.0f)
        {
            float hx = final_uv.x * 2.0f - 1.0f;
            float hy = (1.0f - final_uv.y) * 2.0f - 1.0f;
            float3 hdir = float3(
                r16.x * hx + r16.y * hy + r16.z,
                r28.x * hx + r28.y * hy + r28.z,
                r40.x * hx + r40.y * hy + r40.z
            );
            end_pos = float3(
                mul_legacy(hdir.x, lin_z),
                mul_legacy(hdir.y, lin_z),
                mul_legacy(hdir.z, lin_z)
            );
        }

        // Velocity reprojection
        uint slot_vel = min(list_word(t0_off, 260u) & 0xCFFFFFFFu, NULL_SLOT);
        Texture2D<float4> tex_vel = ResourceDescriptorHeap[slot_vel];
        float2 vel = tex_vel.SampleLevel(samp0, final_uv, 0.0f).xy;
        float2 duv_vel = float2(r68.z * vel.x, r68.w * vel.y);
        float2 prev_uv = final_uv + duv_vel;

        bool prev_ok = (prev_uv.x >= 0.0f && prev_uv.x <= 1.0f && prev_uv.y >= 0.0f && prev_uv.y <= 1.0f);
        if (prev_ok)
        {
            float px_ndc = prev_uv.x * 2.0f - 1.0f;
            float py_ndc = prev_uv.y * -2.0f + 1.0f;

            uint slot_pdep = min(list_word(t1_off, 20u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_pdep = ResourceDescriptorHeap[slot_pdep];
            float4 pg = tex_pdep.GatherRed(samp0, prev_uv);
            float  max_pg = max(max(abs(pg.x), abs(pg.y)), max(abs(pg.z), abs(pg.w)));

            float3 pr0 = asfloat(cb1_64.Load4(b1_64 + 336u).xyz);
            float3 pr1 = asfloat(cb1_64.Load4(b1_64 + 352u).xyz);
            float3 pr2 = asfloat(cb1_64.Load4(b1_64 + 368u).xyz);
            float3 pr3 = asfloat(cb1_64.Load4(b1_64 + 384u).xyz);

            float3 pdir = float3(
                pr0.x * px_ndc + pr0.y * py_ndc + pr0.z,
                pr1.x * px_ndc + pr1.y * py_ndc + pr1.z,
                pr2.x * px_ndc + pr2.y * py_ndc + pr2.z
            );
            float3 delta = (start_pos - pdir * max_pg) + pr3;
            float  dlen  = saturate(length(delta));
            float  zrel  = saturate(8.0f * (abs(max_pg - lin_z) / max(asfloat(0x3727c5acu), max_pg)));
            prev_ok = (min(dlen, zrel) < 0.5f);
        }

        bool is_hit = (valid == 1.0f) && prev_ok && (c64_32.x != 0u);
        if (is_hit)
        {
            int2 pix = int2((int)(r68.x * final_uv.x), (int)(r68.y * final_uv.y));
            uint slot_nrm = min(list_word(t1_off, 24u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_nrm = ResourceDescriptorHeap[slot_nrm];
            float3 nraw = tex_nrm.Load(int3(pix, 0)).xyz;
            uint nb = (uint)(nraw.x * 255.0f) | ((uint)(nraw.y * 255.0f) << 8u) | ((uint)(nraw.z * 255.0f) << 16u);
            float2 nuv = float2((float)(nb & 4095u), (float)((nb >> 12u) & 4095u)) * asfloat(0x39800801u) * 2.0f - 1.0f;
            float  nz = 1.0f - abs(nuv.x) - abs(nuv.y);
            float  nt = saturate(-nz);
            float  nx = nuv.x + ((nuv.x >= 0.0f) ? -nt : nt);
            float  ny = nuv.y + ((nuv.y >= 0.0f) ? -nt : nt);
            float  inv_nl = rsqrt(nx * nx + ny * ny + nz * nz);
            float  ndotd = (nx * dir.x + ny * dir.y + nz * dir.z) * inv_nl;
            is_hit = !(ndotd > 0.0f);
        }

        if (is_hit)
        {
            hit_flag = 1u;

            int2 pix = int2((int)(r68.x * final_uv.x), (int)(r68.y * final_uv.y));
            uint c64_320y = cb1_64.Load4(b1_64 + 320u).y;

            uint s0_152, b0_152;
            decode_buf(list_word(t0_off, 152u), s0_152, b0_152);
            ByteAddressBuffer cb0_152 = ResourceDescriptorHeap[s0_152];
            float col_scale0 = asfloat(cb0_152.Load(b0_152));

            uint slot_col = min(list_word(t1_off, 32u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_col = ResourceDescriptorHeap[slot_col];
            float3 hit_col = tex_col.SampleLevel(samp1, prev_uv, 0.0f).xyz * col_scale0;

            float pndc_x = ((float)pix.x + 0.5f) * (r68.z + r68.z) - 1.0f;
            float pndc_y = ((float)pix.y + 0.5f) * -(r68.w + r68.w) + 1.0f;
            float3 pview = float3(
                r16.x * pndc_x + r16.y * pndc_y + r16.z,
                r28.x * pndc_x + r28.y * pndc_y + r28.z,
                r40.x * pndc_x + r40.y * pndc_y + r40.z
            );

            float hit_d;
            if ((c64_320y & 1u) != 0u)
            {
                uint slot_d = min(list_word(t0_off, 376u) & 0xCFFFFFFFu, NULL_SLOT);
                Texture2D<float4> tex_d = ResourceDescriptorHeap[slot_d];
                hit_d = asfloat(asuint(tex_d.Load(int3(pix, 0)).x) & 0x7FFFFFFFu);
            }
            else
            {
                uint slot_d = min(list_word(t0_off, 344u) & 0xCFFFFFFFu, NULL_SLOT);
                Texture2D<float4> tex_d = ResourceDescriptorHeap[slot_d];
                hit_d = tex_d.Load(int3(pix, 0)).x;
            }

            uint s0_124, b0_124;
            decode_buf(list_word(t0_off, 124u), s0_124, b0_124);
            ByteAddressBuffer cb0_124 = ResourceDescriptorHeap[s0_124];
            uint flags_124 = cb0_124.Load(b0_124 + 1804u);

            uint slot_mat = min(list_word(t0_off, 232u) & 0xCFFFFFFFu, NULL_SLOT);
            Texture2D<float4> tex_mat = ResourceDescriptorHeap[slot_mat];
            uint mat_raw = asuint(tex_mat.Load(int3(pix, 0)).y);
            uint mat_cls = mat_raw & 7u;

            float mat_val = 0.0f;
            if ((flags_124 & 0x200000u) != 0u)
            {
                if (mat_cls == 2u)
                {
                    uint slot_280 = min(list_word(t0_off, 280u) & 0xCFFFFFFFu, NULL_SLOT);
                    Texture2D<float4> tex_280 = ResourceDescriptorHeap[slot_280];
                    uint b7 = ((uint)(255.0f * tex_280.Load(int3(pix, 0)).w) >> 7u) & 1u;
                    mat_val = (float)b7;
                }
                else if (mat_cls == 0u || (mat_raw & 3u) == 1u)
                {
                    uint slot_380 = min(list_word(t0_off, 380u) & 0xCFFFFFFFu, NULL_SLOT);
                    Texture2D<float4> tex_380 = ResourceDescriptorHeap[slot_380];
                    float2 zw = tex_380.Load(int3(pix, 0)).zw;
                    uint mid = (uint)(255.0f * zw.x) | ((uint)(255.0f * zw.y) << 8u);

                    uint s0_196, b0_196;
                    decode_buf(list_word(t0_off, 196u), s0_196, b0_196);
                    ByteAddressBuffer buf_196 = ResourceDescriptorHeap[s0_196];
                    uint sub_id = buf_196.Load(shifted_off(mid * 48u + 12u, b0_196)) >> 16u;

                    uint s0_32, b0_32;
                    decode_buf(list_word(t0_off, 32u), s0_32, b0_32);
                    ByteAddressBuffer buf_32 = ResourceDescriptorHeap[s0_32];
                    uint byte_v = buf_32.Load(shifted_off(sub_id * 32u + 24u, b0_32)) & 255u;
                    mat_val = (float)byte_v * asfloat(0x3b808081u);
                }
            }

            uint final_cls = (0.0f >= mat_val) ? mat_cls : 2u;
            if ((hdr.z >> 24u) != final_cls)
            {
                float4 rp0 = asfloat(cb1_60.Load4(b1_60 + 416u));
                float4 rp1 = asfloat(cb1_60.Load4(b1_60 + 432u));
                float4 rp2 = asfloat(cb1_60.Load4(b1_60 + 448u));
                float4 rp3 = asfloat(cb1_60.Load4(b1_60 + 464u));

                float inv_hd = 1.0f / (z_bias - hit_d);
                float hz = (z_num == 0.0f) ? 0.0f : (z_num * inv_hd);
                float3 hp = float3(
                    (pview.x == 0.0f) ? 0.0f : (hz * pview.x),
                    (pview.y == 0.0f) ? 0.0f : (hz * pview.y),
                    (pview.z == 0.0f) ? 0.0f : (hz * pview.z)
                );
                float3 rw = float3(
                    ((rp0.x == 0.0f) ? 0.0f : rp0.x * hp.x) + rp1.x * hp.y + rp2.x * hp.z + rp3.x,
                    ((rp0.y == 0.0f) ? 0.0f : rp0.y * hp.x) + rp1.y * hp.y + rp2.y * hp.z + rp3.y,
                    ((rp0.w == 0.0f) ? 0.0f : rp0.w * hp.x) + rp1.w * hp.y + rp2.w * hp.z + rp3.w
                );
                float inv_rw = 1.0f / rw.z;
                float rx = mul_legacy(rw.x, inv_rw);
                float ry = mul_legacy(rw.y, inv_rw);
                float mx = (-0.5f * rx + (final_uv.x - 0.5f)) + duv_vel.x;
                float my = ( 0.5f * ry + (final_uv.y - 0.5f)) + duv_vel.y;
                uint  speed_u8 = (uint)(255.0f * saturate(16.0f * sqrt(mx * mx + my * my)));

                // Atomic #1: probe_idx is group-uniform -> wave-reduce & skip zero adds
                uint wave_spd = WaveActiveSum(speed_u8);
                if (wave_spd != 0u && WaveIsFirstLane())
                {
                    uint w56 = list_word(t1_off, 56u);
                    uint slot56 = min(w56 & 0xCFFFFFFFu, NULL_SLOT);
                    uint sh56 = (asint(w56) < 0) ? 0u : view_shift(slot56);
                    uav_atomic_add(slot56, shifted_off(probe_idx * 4u, sh56), wave_spd);
                }
            }

            // Pack RGB9E5 and store hit radiance
            uint s0_92, b0_92;
            decode_buf(list_word(t0_off, 92u), s0_92, b0_92);
            ByteAddressBuffer cb0_92 = ResourceDescriptorHeap[s0_92];
            float col_scale1 = asfloat(cb0_92.Load(b0_92 + 4u));

            float3 c = clamp(hit_col * col_scale1, 0.0f, 65408.0f);
            float  cmax = max(max(asfloat(0x37800000u), c.x), max(c.y, c.z));
            uint   ebits = (asuint(cmax) + 125845504u) & 2139095040u;
            float  ef = asfloat(ebits);
            uint   r9 = asuint(ef + c.x) & 511u;
            uint   g9 = asuint(ef + c.y);
            uint   b9 = asuint(ef + c.z);
            uint   rgb9e5 = ((ebits << 4u) + 268435456u) | (b9 << 18u) | (g9 << 9u) | r9;

            uint slot_48 = min(list_word(t1_off, 48u) & 0xCFFFFFFFu, NULL_SLOT);
            RWBuffer<float4> uav_48 = ResourceDescriptorHeap[slot_48];
            uav_48[elem_tid] = float4(asfloat(rgb9e5), 0.0f, 0.0f, 0.0f);
        }
    }

    // Write ray trace distance & updated ray request header
    float3 dpos = end_pos - start_pos;
    float  dist = sqrt(dot(dpos, dpos));
    if ((asuint(dist) & 0x7FFFFFFFu) == 0x7FC00000u)
        dist = 0.0f;

    uint packed_req = ray_u_int | (ray_v_int << 13u) | (octant << 26u);
    if (hit_flag != 0u)
        packed_req |= 0x40000000u;
    if (out_flag != 0u)
        packed_req |= 0x80000000u;

    uint slot_44 = min(list_word(t1_off, 44u) & 0xCFFFFFFFu, NULL_SLOT);
    RWBuffer<float4> uav_44 = ResourceDescriptorHeap[slot_44];
    uav_44[elem_tid] = float4(dist, dist, dist, dist);
    uav_req[elem_tid] = float4(asfloat(packed_req), asfloat(packed_req), asfloat(packed_req), asfloat(packed_req));

    if ((hit_flag | out_flag) != 0u)
        return;

    // Atomic #2 (Ray Binning): base_bin is 100% group-uniform, octant is strictly 0..7!
    // Converged wave-uniform bitmask reduction cuts global L3 atomics 4x-32x with 0 barriers & 0 SLM.
    uint tile_sz = max(cb1_64.Load4(b1_64 + 64u).z, 1u);
    uint stride  = cb1_64.Load4(b1_64 + 144u).x;
    uint bx      = (probe_x / tile_sz) >> 4u;
    uint by      = (probe_y / tile_sz) >> 4u;
    uint base_bin = (by * stride + bx) << 3u;

    uint w40    = list_word(t1_off, 40u);
    uint slot40 = min(w40 & 0xCFFFFFFFu, NULL_SLOT);
    uint sh40   = (asint(w40) < 0) ? 0u : view_shift(slot40);

    uint rem = WaveActiveBitOr(1u << octant);
    [loop]
    while (rem != 0u)
    {
        uint k = firstbitlow(rem);
        rem &= rem - 1u;
        uint cnt = WaveActiveCountBits(octant == k);
        if (WaveIsFirstLane())
        {
            uint off40 = shifted_off((base_bin | k) * 4u, sh40);
            uav_atomic_add(slot40, off40, cnt);
        }
    }
}
