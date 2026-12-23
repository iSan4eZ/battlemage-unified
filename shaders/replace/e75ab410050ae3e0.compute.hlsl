#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
#ifdef LARP_COMMITTED_GUARD
ByteAddressBuffer view_strides : register(t255, space1);
#define LARP_HAS_VIEW_STRIDES
#endif
#include "intel_table_atomics.hlsli"

static const uint MAX_BYTE = 2147483584u;

uint list_word(uint table, uint byte_off) {
    return table_lists.Load(min(((table + byte_off) >> 5u) << 2u, MAX_BYTE));
}

uint raw_shift(uint e) {
    if ((e >> 31u) != 0u) return e << 4u;
    return view_shifts.Load(min(e & 0xcfffffffu, 2097151u) << 2u);
}

uint uav_shift(uint e) {
    if ((e >> 31u) != 0u) return 0u;
    return view_shifts.Load(min(e & 0xcfffffffu, 2097151u) << 2u);
}

uint shifted(uint sh, uint off) {
    uint a = off + sh;
    return min(a < sh ? off : a, MAX_BYTE);
}

uint mad24(uint a, uint b, uint c) {
    return (a & 0x00ffffffu) * (b & 0x00ffffffu) + c;
}

uint atomic_add_uav(uint e, uint byte_off, uint val) {
    uint prev = 0u;
#ifdef LARP_COMMITTED_GUARD
    intel_table_atomic_add(min(e & 0xcfffffffu, NULL_SLOT), byte_off, val, prev);
#else
    RWByteAddressBuffer u = ResourceDescriptorHeap[min(e & 0xcfffffffu, NULL_SLOT)];
    u.InterlockedAdd(byte_off, val, prev);
#endif
    return prev;
}

void atomic_min_uav(uint e, uint byte_off, uint val) {
    uint orig;
#ifdef LARP_COMMITTED_GUARD
    intel_table_atomic_min(min(e & 0xcfffffffu, NULL_SLOT), byte_off, val, orig);
#else
    RWByteAddressBuffer u = ResourceDescriptorHeap[min(e & 0xcfffffffu, NULL_SLOT)];
    u.InterlockedMin(byte_off, val, orig);
#endif
}

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    uint table0 = ud[1].x;
    uint root_idx = ud[1].y;
    uint tid = (group.x << 6u) + thread;

    uint e_cb = list_word(table0, 160u);
    bool cb_heap = (e_cb >> 31u) != 0u;
    ByteAddressBuffer cb = ResourceDescriptorHeap[min(cb_heap ? HEAP_VIEW_SLOT : (e_cb & 0x0fffffffu), NULL_SLOT)];
    uint cb_base = cb_heap ? (e_cb << 4u) : 0u;

    uint4 cb0 = cb.Load4(cb_base + 0u);
    if (tid >= cb0.w) return;

    uint4 cb1 = cb.Load4(cb_base + 16u);
    uint4 cb2 = cb.Load4(cb_base + 32u);
    uint4 cb3 = cb.Load4(cb_base + 48u);

    uint e_s0 = list_word(table0, 0u);
    bool s0_heap = (e_s0 >> 31u) != 0u;
    ByteAddressBuffer s0_buf = ResourceDescriptorHeap[min(s0_heap ? HEAP_VIEW_SLOT : (e_s0 & 0x0fffffffu), NULL_SLOT)];
    uint s0_sh = raw_shift(e_s0);
    uint s0_base = root_idx * 80u;

    float3 bmin = asfloat(s0_buf.Load3(shifted(s0_sh, s0_base + 0u)));
    float3 bmax = asfloat(s0_buf.Load3(shifted(s0_sh, s0_base + 16u)));
    float3 axis0 = asfloat(s0_buf.Load3(shifted(s0_sh, s0_base + 32u)));
    float3 axis1 = asfloat(s0_buf.Load3(shifted(s0_sh, s0_base + 48u)));
    float3 axis2 = asfloat(s0_buf.Load3(shifted(s0_sh, s0_base + 64u)));

    uint e_s1 = list_word(table0, 32u);
    bool s1_heap = (e_s1 >> 31u) != 0u;
    ByteAddressBuffer s1_buf = ResourceDescriptorHeap[min(s1_heap ? HEAP_VIEW_SLOT : (e_s1 & 0x0fffffffu), NULL_SLOT)];
    uint s1_sh = raw_shift(e_s1);
    uint3 w = s1_buf.Load3(shifted(s1_sh, tid * 16u));

    uint s30 = 0x00c083c5u;
    uint seed_a = 0x3c6ef35fu + ((group.y + 0xea2cc3e2u) & 0x00ffffffu) * s30;
    uint seed_b = 0x3c6ef35fu + (cb2.w & 0x00ffffffu) * s30;
    uint v19 = mad24(tid, s30, 0x3c6ef35fu);

    uint r0 = mad24(seed_b, v19, seed_a);
    uint r1 = mad24(r0, v19, seed_b);
    uint r2 = mad24(r0, r1, v19);
    r0 ^= r0 >> 12u;
    r1 ^= r1 >> 12u;
    r2 ^= r2 >> 12u;
    r0 = mad24(r1, r2, r0);
    r1 = mad24(r0, r2, r1);
    r2 = mad24(r0, r1, r2);

    float u0 = float(r0 & 0x00ffffffu) * asfloat(0x33800000u);
    float u1 = float(r1 & 0x00ffffffu) * asfloat(0x33800000u);
    float u2 = float(r2 & 0x00ffffffu) * asfloat(0x33800000u);
    float3 q = mad(float3(u0, u1, u2), bmax - bmin, bmin);
    float3 pos = mad(axis2, q.z, mad(axis1, q.y, axis0 * q.x));

    float f16_inv = asfloat(0x37800080u);
    float f8_inv = asfloat(0x3b808081u);
    float wx = float(w.x & 0xffffu) * f16_inv;
    float wy = float(w.x >> 16u) * f16_inv;
    float wz = float(w.y & 0xffffu) * f16_inv;
    float wa = float((w.z >> 24u) & 0xffu) * f8_inv;

    float3 box_org = mad(asfloat(cb1.xyz), float3(wx, wy, wz), asfloat(cb0.xyz));
    float3 lo = float3(asfloat(cb2.x) + box_org.x, asfloat(cb2.y) + box_org.y, mad(asfloat(cb2.z), wa, box_org.z));
    float3 hi = float3(asfloat(cb3.x) + box_org.x, asfloat(cb3.y) + box_org.y, mad(asfloat(cb3.z), wa, box_org.z));

    bool hit = (pos.x > lo.x) && (pos.y > lo.y) && (pos.z > lo.z) &&
               (pos.x < hi.x) && (pos.y < hi.y) && (pos.z < hi.z);

    uint wave_count = WaveActiveCountBits(hit);
    if (wave_count == 0u) return;

    uint prefix = WavePrefixCountBits(hit);
    uint base = 0u;
    if (WaveIsFirstLane()) {
        uint e_u6 = list_word(table0, 128u);
        base = atomic_add_uav(e_u6, shifted(uav_shift(e_u6), 0u), wave_count);
        uint e_u7 = list_word(table0, 96u);
        uint u7_sh = uav_shift(e_u7);
        uint bucket_off = cb1.w * 8u;
        atomic_min_uav(e_u7, shifted(u7_sh, bucket_off), base);
        atomic_add_uav(e_u7, shifted(u7_sh, bucket_off + 4u), wave_count);
    }
    uint slot = WaveReadLaneFirst(base) + prefix;
    if (!hit || slot >= 2048u) return;

    float3 rgb = saturate(float3(float(w.z & 0xffu), float((w.z >> 8u) & 0xffu), float((w.z >> 16u) & 0xffu)) * f8_inv);

    uint k = 0x915f77f5u;
    uint h_tid = tid * k + 0x3c6ef35fu;
    uint h_s6 = cb2.w * k + 0x3c6ef35fu;
    uint h_s7 = group.y * k;
    uint t0 = h_s6 * h_tid + h_s7 + 0x56a963f6u;
    uint t1 = t0 * h_tid + h_s6;
    uint t2 = t0 * t1 + h_tid;
    uint out_seed = ((t0 >> 16u) ^ t0) + (((t1 >> 16u) ^ t1) * ((t2 >> 16u) ^ t2));

    uint seed_c = 0x3c6ef35fu + (0x2076cb4du & 0x00ffffffu) * s30;
    uint p0 = mad24(seed_b, v19, seed_c);
    uint p1 = mad24(p0, v19, seed_b);
    uint p2 = mad24(p0, p1, v19);
    p0 ^= p0 >> 12u;
    p1 ^= p1 >> 12u;
    p2 ^= p2 >> 12u;
    p0 = mad24(p1, p2, p0);
    p1 = mad24(p0, p2, p1);
    p2 = mad24(p0, p1, p2);

    float da = mad(asfloat(0x34000000u), float(p0 & 0x00ffffffu), -1.0f);
    float db = mad(asfloat(0x34000000u), float(p1 & 0x00ffffffu), -1.0f);
    float dc = float(p2 & 0x00ffffffu) * asfloat(0x33800000u);

    float rad, ang;
    if (abs(da) > abs(db)) {
        rad = da;
        ang = (db == 0.0f) ? 0.0f : (asfloat(0x3f490fdbu) * (db / da));
    } else {
        rad = db;
        float ratio = (db == 0.0f || da == 0.0f) ? 0.0f : (da / db);
        ang = mad(ratio, asfloat(0xbf490fdbu), asfloat(0x3fc90fdbu));
    }
    float sn, cs;
    sincos(ang, sn, cs);
    float dx = rad * cs * 0.5f;
    float dy = rad * sn * 0.5f;
    float dz = sqrt(max(0.0f, mad(-dx, dx, mad(-dy, dy, 1.0f))));

    float s4 = asfloat(cb.Load(cb_base + 64u));
    float s11 = asfloat(cb3.w);
    float scale = mad(dc, s4 - s11, s11);

    uint r8 = uint(clamp(round(rgb.x * 255.0f), 0.0f, 255.0f));
    uint g8 = uint(clamp(round(rgb.y * 255.0f), 0.0f, 255.0f));
    uint b8 = uint(clamp(round(rgb.z * 255.0f), 0.0f, 255.0f));
    uint packed_rgba = r8 | (g8 << 8u) | (b8 << 16u) | 0xff000000u;

    uint e_u8 = list_word(table0, 64u);
    RWByteAddressBuffer u8 = ResourceDescriptorHeap[min(e_u8 & 0xcfffffffu, NULL_SLOT)];
    uint u8_sh = uav_shift(e_u8);
    uint dst = slot * 48u;

    u8.Store3(shifted(u8_sh, dst + 0u), asuint(pos));
    u8.Store(shifted(u8_sh, dst + 12u), packed_rgba);
    u8.Store4(shifted(u8_sh, dst + 16u), asuint(float4(dx, dy, dz, scale)));
    u8.Store(shifted(u8_sh, dst + 32u), out_seed);
    u8.Store3(shifted(u8_sh, dst + 36u), uint3(0u, 0u, 0u));
}
