import Foundation
import Metal
import MetalKit
import simd

/// Embedded Metal source (compiled at runtime: `swift build` does not produce a metallib).
enum AcousticWaveSimulationSource {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct Cell { float solid; float sigma; float beta; float pad; };

    struct SimParams {
        int nx; int ny; int nz;
        float lambda; float dt;
        float srcAmp; float srcSigma;
        int s0x; int s0y; int s0z;
        int s1x; int s1y; int s1z;
        int probeX; int probeY; int probeZ; int probeIndex;
        float energyDecay;
        float bx0; float bx1; float by0; float by1; float bz0; float bz1;
        int sourceCount;
    };

    inline float faceUpdate(device const Cell* cells, device const float* p, int m, int pl, bool hasM, bool hasP,
                            float uOld, constant SimParams& prm, float domM, float domP) {
        bool mAir = hasM && cells[m].solid < 0.5;
        bool pAir = hasP && cells[pl].solid < 0.5;
        if (mAir && pAir) {
            float a = 0.25 * (cells[m].sigma + cells[pl].sigma) * prm.dt;
            return ((1.0 - a) * uOld - prm.lambda * (p[pl] - p[m])) / (1.0 + a);
        }
        if (mAir) { return (hasP ? cells[pl].beta : domP) * p[m]; }     // wall on the + side
        if (pAir) { return -(hasM ? cells[m].beta : domM) * p[pl]; }    // wall on the - side
        return 0.0;
    }

    kernel void update_velocity(device const Cell* cells [[buffer(0)]],
                                device const float* p [[buffer(1)]],
                                device float* ux [[buffer(2)]],
                                device float* uy [[buffer(3)]],
                                device float* uz [[buffer(4)]],
                                constant SimParams& prm [[buffer(5)]],
                                uint3 gid [[thread_position_in_grid]]) {
        int i = int(gid.x), j = int(gid.y), k = int(gid.z);
        int nx = prm.nx, ny = prm.ny, nz = prm.nz;
        if (i <= nx && j < ny && k < nz) {
            int u = i + (nx + 1) * (j + ny * k);
            int m = (i > 0) ? (i - 1) + nx * (j + ny * k) : 0;
            int q = (i < nx) ? i + nx * (j + ny * k) : 0;
            ux[u] = faceUpdate(cells, p, m, q, i > 0, i < nx, ux[u], prm, prm.bx0, prm.bx1);
        }
        if (i < nx && j <= ny && k < nz) {
            int u = i + nx * (j + (ny + 1) * k);
            int m = (j > 0) ? i + nx * ((j - 1) + ny * k) : 0;
            int q = (j < ny) ? i + nx * (j + ny * k) : 0;
            uy[u] = faceUpdate(cells, p, m, q, j > 0, j < ny, uy[u], prm, prm.by0, prm.by1);
        }
        if (i < nx && j < ny && k <= nz) {
            int u = i + nx * (j + ny * k);
            int m = (k > 0) ? i + nx * (j + ny * (k - 1)) : 0;
            int q = (k < nz) ? i + nx * (j + ny * k) : 0;
            uz[u] = faceUpdate(cells, p, m, q, k > 0, k < nz, uz[u], prm, prm.bz0, prm.bz1);
        }
    }

    kernel void update_pressure(device const Cell* cells [[buffer(0)]],
                                device float* p [[buffer(1)]],
                                device const float* ux [[buffer(2)]],
                                device const float* uy [[buffer(3)]],
                                device const float* uz [[buffer(4)]],
                                device float* energy [[buffer(5)]],
                                device float* probe [[buffer(6)]],
                                constant SimParams& prm [[buffer(7)]],
                                uint3 gid [[thread_position_in_grid]]) {
        int i = int(gid.x), j = int(gid.y), k = int(gid.z);
        int nx = prm.nx, ny = prm.ny, nz = prm.nz;
        if (i >= nx || j >= ny || k >= nz) return;
        int idx = i + nx * (j + ny * k);
        if (cells[idx].solid > 0.5) { p[idx] = 0.0; return; }
        float div = (ux[(i + 1) + (nx + 1) * (j + ny * k)] - ux[i + (nx + 1) * (j + ny * k)])
                  + (uy[i + nx * ((j + 1) + (ny + 1) * k)] - uy[i + nx * (j + (ny + 1) * k)])
                  + (uz[i + nx * (j + ny * (k + 1))] - uz[idx]);
        float pn = p[idx] - prm.lambda * div;
        if (prm.srcAmp != 0.0) {
            float s2 = 2.0 * prm.srcSigma * prm.srcSigma;
            float d0 = float((i - prm.s0x) * (i - prm.s0x) + (j - prm.s0y) * (j - prm.s0y) + (k - prm.s0z) * (k - prm.s0z));
            pn += prm.srcAmp * exp(-d0 / s2);
            if (prm.sourceCount > 1) {
                float d1 = float((i - prm.s1x) * (i - prm.s1x) + (j - prm.s1y) * (j - prm.s1y) + (k - prm.s1z) * (k - prm.s1z));
                pn += prm.srcAmp * exp(-d1 / s2);
            }
        }
        p[idx] = pn;
        energy[idx] = energy[idx] * prm.energyDecay + pn * pn * (1.0 - prm.energyDecay);
        if (prm.probeIndex >= 0 && i == prm.probeX && j == prm.probeY && k == prm.probeZ) { probe[prm.probeIndex] = pn; }
    }

    struct DisplayParams {
        int nx; int ny; int nz; int mode;       // mode 0: live pressure, 1: sound-level map
        int plane; int slice;                   // plane 0: top (z = slice), 1: side (y = slice)
        float gain; float energyGain;
        float roomA; float roomB;               // metres along the two plane axes
        float dbRange; float dx;
        float viewW; float viewH;
    };

    struct VOut { float4 position [[position]]; float2 uv; };

    vertex VOut wave_vertex(uint vid [[vertex_id]]) {
        float2 p = float2((vid << 1) & 2, vid & 2);
        VOut o;
        o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
        o.uv = float2(p.x, 1.0 - p.y);
        return o;
    }

    inline int sliceIndex(constant DisplayParams& d, int a, int b) {
        return d.plane == 0 ? a + d.nx * (b + d.ny * d.slice) : a + d.nx * (d.slice + d.ny * b);
    }

    float sampleSlice(device const float* f, constant DisplayParams& d, float2 g) {
        float2 q = g - 0.5;
        int2 i0 = int2(floor(q));
        float2 w = q - float2(i0);
        int maxA = d.nx - 1;
        int maxB = (d.plane == 0 ? d.ny : d.nz) - 1;
        int a0 = clamp(i0.x, 0, maxA), a1 = clamp(i0.x + 1, 0, maxA);
        int b0 = clamp(i0.y, 0, maxB), b1 = clamp(i0.y + 1, 0, maxB);
        float top = mix(f[sliceIndex(d, a0, b0)], f[sliceIndex(d, a1, b0)], w.x);
        float bot = mix(f[sliceIndex(d, a0, b1)], f[sliceIndex(d, a1, b1)], w.x);
        return mix(top, bot, w.y);
    }

    inline Cell cellAt(device const Cell* cells, constant DisplayParams& d, float2 g) {
        int maxB = (d.plane == 0 ? d.ny : d.nz) - 1;
        int a = clamp(int(g.x), 0, d.nx - 1);
        int b = clamp(int(g.y), 0, maxB);
        return cells[sliceIndex(d, a, b)];
    }

    float3 srgb2lin(float3 c) { return pow(c, float3(2.2)); }

    float3 levelColor(float t) {
        float3 bg = srgb2lin(float3(11.0, 14.0, 20.0) / 255.0);
        float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
        float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
        float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
        float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
        float3 c = mix(bg, blue, smoothstep(0.0, 0.25, t));
        c = mix(c, cyan, smoothstep(0.25, 0.5, t));
        c = mix(c, amber, smoothstep(0.5, 0.75, t));
        c = mix(c, crimson, smoothstep(0.75, 1.0, t));
        return c * (1.0 + 0.8 * max(t - 0.9, 0.0) * 10.0);
    }

    fragment float4 wave_fragment(VOut in [[stage_in]],
                                  device const float* p [[buffer(0)]],
                                  device const float* energy [[buffer(1)]],
                                  device const Cell* cells [[buffer(2)]],
                                  constant DisplayParams& d [[buffer(3)]]) {
        float planeB = d.plane == 0 ? float(d.ny) : float(d.nz);
        float2 g = float2(in.uv.x * float(d.nx), (d.plane == 0 ? in.uv.y : 1.0 - in.uv.y) * planeB);
        float3 bg = srgb2lin(float3(11.0, 14.0, 20.0) / 255.0);
        float3 col = bg;
        Cell c = cellAt(cells, d, g);
        bool solid = c.solid > 0.5;
        if (!solid) {
            if (d.mode == 0) {
                float v = clamp(sampleSlice(p, d, g) * d.gain, -1.5, 1.5);
                float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
                float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
                float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
                float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
                if (v >= 0.0) {
                    col = mix(bg, amber, smoothstep(0.0, 0.55, v));
                    col = mix(col, crimson, smoothstep(0.55, 1.0, v));
                    col *= 1.0 + 0.9 * max(v - 0.8, 0.0);
                } else {
                    float a = -v;
                    col = mix(bg, blue, smoothstep(0.0, 0.5, a));
                    col = mix(col, cyan, smoothstep(0.5, 1.0, a));
                    col *= 1.0 + 0.9 * max(a - 0.8, 0.0);
                }
            } else {
                float e = max(sampleSlice(energy, d, g), 0.0) * d.energyGain;     // 1.0 = loudest point in the room
                float db = 10.0 * log10(max(e, 1e-8));
                col = levelColor(clamp(1.0 + db / d.dbRange, 0.0, 1.0));
            }
            if (c.sigma > 300.0) col = mix(col, srgb2lin(float3(0.10, 0.65, 0.55)), 0.35);   // porous absorber
        } else {
            col = srgb2lin(float3(0.22, 0.26, 0.34));
        }
        // faint 0.5 m grid
        float2 room = float2(in.uv.x * d.roomA, in.uv.y * d.roomB);
        float2 f = fract(room / 0.5);
        float2 dist = min(f, 1.0 - f) * 0.5;
        float pixelM = d.roomA / max(d.viewW, 1.0);
        float line = 1.0 - smoothstep(0.0, 1.3 * pixelM, min(dist.x, dist.y));
        if (!solid) col += srgb2lin(float3(0.25, 0.45, 0.65)) * line * 0.07;
        // crisp edges of obstacles
        bool edge = false;
        for (int k = 0; k < 4; k++) {
            float2 o = k == 0 ? float2(1, 0) : (k == 1 ? float2(-1, 0) : (k == 2 ? float2(0, 1) : float2(0, -1)));
            Cell n = cellAt(cells, d, g + o * 1.2);
            if ((n.solid > 0.5) != solid) edge = true;
        }
        if (edge) col = srgb2lin(float3(0.62, 0.72, 0.85));
        return float4(col, 1.0);
    }

    // ===================== 3-D scene renderer =====================

    struct Scene3DParams {
        float4 camPos; float4 camRight; float4 camUp; float4 camFwd;
        float4 room;          // L, W, H, cell size
        float4 s0; float4 s1; float4 lis;   // speaker 0, speaker 1, listener (xyz)
        float4 dims;          // nx, ny, nz, 0
        float tanHalf; float aspect; float gain; float energyGain;
        int mode; int maxSteps; float dbRange; float density;
        float surfaceMix; float viewW; float viewH; float pad;
    };

    float hash12(float2 p) {
        float3 p3 = fract(float3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
    }
    float vnoise(float2 p) {
        float2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = hash12(i), b = hash12(i + float2(1, 0)), c = hash12(i + float2(0, 1)), d = hash12(i + float2(1, 1));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }
    float fbm(float2 p) {
        float v = 0.0, a = 0.5;
        for (int i = 0; i < 4; i++) { v += a * vnoise(p); p = p * 2.03 + 11.7; a *= 0.5; }
        return v;
    }

    float3 aces(float3 x) {
        x *= 0.78;
        return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    }

    float2 boxRange(float3 ro, float3 rd, float3 bmin, float3 bmax) {
        float3 d = select(rd, float3(1e-6), abs(rd) < 1e-6);
        float3 inv = 1.0 / d;
        float3 t0 = (bmin - ro) * inv, t1 = (bmax - ro) * inv;
        float3 tmin = min(t0, t1), tmax = max(t0, t1);
        return float2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
    }

    bool boxHit(float3 ro, float3 rd, float3 c, float3 he, thread float &t, thread float3 &n) {
        float2 r = boxRange(ro, rd, c - he, c + he);
        if (r.y < max(r.x, 0.0)) return false;
        t = r.x > 0.0 ? r.x : r.y;
        float3 q = (ro + rd * t - c) / he;
        float3 a = abs(q);
        if (a.x > a.y && a.x > a.z) n = float3(sign(q.x), 0, 0);
        else if (a.y > a.z) n = float3(0, sign(q.y), 0);
        else n = float3(0, 0, sign(q.z));
        return true;
    }

    // Box with a local frame (columns = local axes in world space), used for the tilted laptop lid.
    bool boxHitFrame(float3 ro, float3 rd, float3 c, float3 he, float3x3 frame, thread float &t, thread float3 &n) {
        float3x3 inv = transpose(frame);
        float3 lo = inv * (ro - c), ld = inv * rd;
        float2 r = boxRange(lo, ld, -he, he);
        if (r.y < max(r.x, 0.0)) return false;
        t = r.x > 0.0 ? r.x : r.y;
        float3 q = (lo + ld * t) / he;
        float3 a = abs(q);
        float3 ln;
        if (a.x > a.y && a.x > a.z) ln = float3(sign(q.x), 0, 0);
        else if (a.y > a.z) ln = float3(0, sign(q.y), 0);
        else ln = float3(0, 0, sign(q.z));
        n = frame * ln;
        return true;
    }

    bool sphereHit(float3 ro, float3 rd, float3 c, float r, thread float &t, thread float3 &n) {
        float3 oc = ro - c;
        float b = dot(oc, rd);
        float disc = b * b - (dot(oc, oc) - r * r);
        if (disc < 0.0) return false;
        t = -b - sqrt(disc);
        if (t < 0.0) return false;
        n = normalize(ro + rd * t - c);
        return true;
    }

    float3 signedColor(float v) {
        float3 bg = srgb2lin(float3(11.0, 14.0, 20.0) / 255.0);
        float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
        float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
        float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
        float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
        float3 col;
        if (v >= 0.0) {
            col = mix(bg, amber, smoothstep(0.0, 0.55, v));
            col = mix(col, crimson, smoothstep(0.55, 1.0, v));
        } else {
            float a = -v;
            col = mix(bg, blue, smoothstep(0.0, 0.5, a));
            col = mix(col, cyan, smoothstep(0.5, 1.0, a));
        }
        return col;
    }

    struct FieldSample { float3 rgb; float vol; float surf; };

    FieldSample fieldAt(texture3d<float> fieldTex, texture3d<float> energyTex, sampler s, float3 uvw, constant Scene3DParams& P) {
        FieldSample f;
        if (P.mode == 0) {
            float v = clamp(fieldTex.sample(s, uvw).r * P.gain, -1.5, 1.5);
            f.rgb = signedColor(v) * (1.0 + 0.9 * max(abs(v) - 0.8, 0.0));
            f.vol = smoothstep(0.12, 0.95, abs(v)) * 0.75;
            f.surf = smoothstep(0.02, 0.35, abs(v));
        } else {
            float e = max(energyTex.sample(s, uvw).r, 0.0) * P.energyGain;
            float db = 10.0 * log10(max(e, 1e-8));
            float t = clamp(1.0 + db / P.dbRange, 0.0, 1.0);
            f.rgb = levelColor(t);
            f.vol = smoothstep(0.90, 1.0, t) * 0.55;
            f.surf = smoothstep(0.0, 0.10, t);
        }
        return f;
    }

    float occupancy(texture3d<float> matTex, sampler s, float3 uvw) { return matTex.sample(s, uvw).r; }

    float3 occupancyNormal(texture3d<float> matTex, sampler s, float3 uvw, float3 texel) {
        float dx = matTex.sample(s, uvw + float3(texel.x, 0, 0)).r - matTex.sample(s, uvw - float3(texel.x, 0, 0)).r;
        float dy = matTex.sample(s, uvw + float3(0, texel.y, 0)).r - matTex.sample(s, uvw - float3(0, texel.y, 0)).r;
        float dz = matTex.sample(s, uvw + float3(0, 0, texel.z)).r - matTex.sample(s, uvw - float3(0, 0, texel.z)).r;
        float3 g = float3(dx, dy, dz);
        float l = length(g);
        return l > 1e-4 ? -g / l : float3(0, 0, 1);
    }

    // ---- lighting helpers ----
    constant float3 kKeyDir = float3(0.30, -0.35, 0.89);          // normalised below
    float3 keyDir() { return normalize(kKeyDir); }
    float3 keyColor() { return float3(1.00, 0.90, 0.76) * 2.3; }
    float3 fillColor() { return float3(0.45, 0.58, 0.85) * 0.42; }
    float3 fillDir() { return normalize(float3(-0.55, 0.45, 0.35)); }
    float3 ambientColor(float3 n) { return mix(float3(0.07, 0.06, 0.055), float3(0.24, 0.28, 0.37), 0.5 + 0.5 * n.z) * 0.75; }
    float3 envColor(float3 d) { return mix(float3(0.06, 0.055, 0.05), float3(0.34, 0.37, 0.45), smoothstep(-0.25, 0.85, d.z)) * 0.8; }

    float3 shadePBR(float3 n, float3 v, float3 albedo, float specAmt, float shininess, float shadow, float ao) {
        float3 L = keyDir();
        float diff = max(dot(n, L), 0.0);
        float3 hv = normalize(L + v);
        float spec = pow(max(dot(n, hv), 0.0), shininess) * specAmt * (shininess + 8.0) * 0.04;
        float fd = max(dot(n, fillDir()), 0.0);
        float3 c = albedo * (keyColor() * diff * shadow + fillColor() * fd * (0.5 + 0.5 * ao) + ambientColor(n) * ao);
        c += keyColor() * spec * shadow;
        return c;
    }

    float softShadow(texture3d<float> matTex, sampler lin, float3 p, float3 n, float3 room, constant Scene3DParams& P) {
        float3 L = keyDir();
        float s = 1.0;
        if (dot(n, L) <= 0.0) return 0.0;
        for (int k = 1; k <= 18; k++) {
            float3 sp = p + n * 0.025 + L * (0.17 * float(k));
            if (any(sp < float3(0.0)) || any(sp > room)) break;
            float o = matTex.sample(lin, sp / room).r;
            s *= 1.0 - 0.30 * smoothstep(0.15, 0.7, o);
        }
        // speakers and listener cast shadows too
        float t; float3 nn;
        float3 q = p + n * 0.03;
        if (boxHit(q, L, P.s0.xyz, float3(0.13, 0.11, 0.21), t, nn) && t > 0.0) s *= 0.55;
        if (boxHit(q, L, P.s1.xyz, float3(0.13, 0.11, 0.21), t, nn) && t > 0.0) s *= 0.55;
        if (sphereHit(q, L, P.lis.xyz, 0.075, t, nn)) s *= 0.7;
        return clamp(s, 0.18, 1.0);
    }

    // ---- procedural materials ----
    struct Surf { float3 albedo; float3 normal; float spec; float shin; float alpha; };

    Surf surfaceMaterial(int id, float3 pos, float3 n, float3 v) {
        Surf m;
        m.normal = n; m.spec = 0.05; m.shin = 20.0; m.alpha = 1.0;
        float3 an = abs(n);
        float2 uv = an.z > 0.6 ? pos.xy : (an.x > an.y ? pos.yz : pos.xz);
        if (id == 1) {            // wood desk
            float g = fbm(float2(pos.x * 3.0, pos.y * 40.0 + pos.z * 40.0));
            float rings = 0.5 + 0.5 * sin((pos.y + pos.z) * 90.0 + g * 8.0);
            m.albedo = mix(float3(0.20, 0.105, 0.045), float3(0.34, 0.19, 0.085), rings * 0.6 + g * 0.4);
            m.spec = 0.35; m.shin = 48.0;
        } else if (id == 2) {     // glass
            m.albedo = float3(0.55, 0.72, 0.85); m.spec = 1.0; m.shin = 160.0; m.alpha = 0.22;
        } else if (id == 3) {     // acoustic panel / cloud: woven fabric
            float weave = 0.5 + 0.5 * sin(uv.x * 900.0) * sin(uv.y * 900.0);
            float tone = 0.88 + 0.12 * weave + (fbm(uv * 55.0) - 0.5) * 0.12;
            m.albedo = float3(0.05, 0.34, 0.33) * tone;
            m.normal = normalize(n + 0.05 * float3(sin(uv.x * 900.0), sin(uv.y * 900.0), 0.0) * (1.0 - an.z * 0.0));
            m.spec = 0.05; m.shin = 8.0;
        } else if (id == 4) {     // bass trap: beige wrapped fabric with seams
            float seam = smoothstep(0.012, 0.0, abs(fract(pos.z / 0.62) - 0.5) - 0.482);
            float weave = 0.5 + 0.5 * sin(uv.x * 700.0) * sin(uv.y * 700.0);
            m.albedo = float3(0.46, 0.38, 0.26) * (0.9 + 0.1 * weave) * (1.0 - 0.45 * seam);
            m.spec = 0.04; m.shin = 6.0;
        } else if (id == 5) {     // curtain: pleats
            float fold = sin((pos.x + pos.y) * 38.0);
            m.normal = normalize(n + float3(0.55 * cos((pos.x + pos.y) * 38.0), 0.55 * cos((pos.x + pos.y) * 38.0), 0.0) * 0.6);
            m.albedo = float3(0.36, 0.055, 0.09) * (0.72 + 0.28 * (0.5 + 0.5 * fold)) * (0.85 + 0.3 * fbm(float2((pos.x + pos.y) * 20.0, pos.z * 3.0)));
            m.spec = 0.18; m.shin = 14.0;
        } else {                  // sofa: fabric with tufting
            float f = fbm(uv * 60.0);
            float2 cell = fract(uv * 5.0) - 0.5;
            float tuft = smoothstep(0.09, 0.02, length(cell));
            m.albedo = float3(0.15, 0.20, 0.34) * (0.85 + 0.3 * f) * (1.0 - 0.35 * tuft);
            m.spec = 0.08; m.shin = 10.0;
        }
        return m;
    }

    // ---- scene objects (speakers, stands, laptop) ----
    struct ObjHit { bool hit; float t; float3 color; };

    ObjHit hitSpeaker(float3 ro, float3 rd, float3 c) {
        ObjHit h; h.hit = false; h.t = 1e9; h.color = float3(0.0);
        float t; float3 n;
        float3 he = float3(0.13, 0.11, 0.21);
        if (boxHit(ro, rd, c, he, t, n)) {
            h.hit = true; h.t = t;
            float3 p = ro + rd * t;
            float3 q = (p - c) / he;
            // bevelled edges: distance to the nearest edge on this face
            float3 tq = float3(1.0) - abs(q);
            float edge = 1e9;
            if (abs(n.x) > 0.5) edge = min(tq.y, tq.z); else if (abs(n.y) > 0.5) edge = min(tq.x, tq.z); else edge = min(tq.x, tq.y);
            float3 nn = n;
            if (edge < 0.10) { float3 sgn = sign(q); float k = (0.10 - edge) / 0.10; nn = normalize(n + k * 0.9 * float3(abs(n.x) > 0.5 ? 0.0 : sgn.x, abs(n.y) > 0.5 ? 0.0 : sgn.y, abs(n.z) > 0.5 ? 0.0 : sgn.z)); }
            float3 base = float3(0.030, 0.028, 0.026) * (0.8 + 0.4 * fbm(float2(p.y * 25.0, p.z * 4.0)));   // black veneer
            float spec = 0.45; float shin = 60.0;
            if (n.x > 0.9) {
                float2 qq = float2(p.y - c.y, p.z - c.z);
                base = float3(0.012, 0.012, 0.014);
                float wf = length(qq - float2(0.0, -0.065));
                float tw = length(qq - float2(0.0, 0.125));
                if (wf < 0.092) {
                    float ring = smoothstep(0.092, 0.084, wf) * smoothstep(0.070, 0.078, wf);
                    float cone = smoothstep(0.070, 0.0, wf);
                    base = mix(float3(0.020), float3(0.065, 0.066, 0.07), cone * 0.7 + 0.3 * (0.5 + 0.5 * sin(wf * 400.0)) * smoothstep(0.07, 0.03, wf));
                    base = mix(base, float3(0.11, 0.11, 0.12), ring);
                    if (wf < 0.028) base = float3(0.09, 0.09, 0.10);                        // dust cap
                    spec = 0.5; shin = 40.0;
                }
                if (tw < 0.032) {
                    float rim = smoothstep(0.032, 0.026, tw) * smoothstep(0.020, 0.026, tw);
                    base = mix(float3(0.62, 0.63, 0.68), float3(0.15), rim);
                    if (tw < 0.019) base = float3(0.78, 0.80, 0.86);
                    spec = 1.0; shin = 120.0;
                }
                float port = length(qq - float2(0.0, -0.165));
                if (port < 0.022) base = float3(0.002);
            }
            float3 v = -rd;
            h.color = shadePBR(nn, v, base, spec, shin, 1.0, 0.9) + float3(0.012);
        }
        // stand pole and base plate
        float zs = c.z - he.z;
        if (zs > 0.05) {
            if (boxHit(ro, rd, float3(c.x, c.y, zs * 0.5), float3(0.02, 0.02, zs * 0.5), t, n) && t < h.t) {
                h.hit = true; h.t = t;
                h.color = shadePBR(n, -rd, float3(0.05, 0.055, 0.065), 0.8, 50.0, 1.0, 0.7);
            }
            if (boxHit(ro, rd, float3(c.x, c.y, 0.008), float3(0.11, 0.11, 0.008), t, n) && t < h.t) {
                h.hit = true; h.t = t;
                h.color = shadePBR(n, -rd, float3(0.04, 0.045, 0.05), 0.8, 50.0, 1.0, 0.8);
            }
        }
        return h;
    }

    ObjHit hitLaptop(float3 ro, float3 rd, float3 c, float time) {
        ObjHit h; h.hit = false; h.t = 1e9; h.color = float3(0.0);
        float t; float3 n;
        // aluminium base, hinge towards the speakers (-x), screen leaning back and facing the listener (+x)
        if (boxHit(ro, rd, c + float3(0, 0, -0.012), float3(0.115, 0.155, 0.007), t, n)) {
            h.hit = true; h.t = t;
            float3 p = ro + rd * t;
            float3 albedo = float3(0.62, 0.64, 0.68);
            // keyboard deck
            if (n.z > 0.5) {
                float2 kq = float2(p.x - c.x, p.y - c.y);
                float key = step(abs(kq.x + 0.01), 0.07) * step(abs(kq.y), 0.135);
                float2 kg = fract(float2(kq.y / 0.0185, kq.x / 0.0185));
                float keys = smoothstep(0.08, 0.14, min(min(kg.x, 1.0 - kg.x), min(kg.y, 1.0 - kg.y)));
                albedo = mix(albedo, float3(0.03, 0.03, 0.035) * (0.7 + 0.3 * keys), key);
                float trackpad = step(abs(kq.x - 0.075), 0.032) * step(abs(kq.y), 0.055);
                albedo = mix(albedo, float3(0.55, 0.57, 0.6), trackpad);
            }
            h.color = shadePBR(n, -rd, albedo, 0.9, 70.0, 1.0, 0.9);
        }
        float tilt = 1.75;     // radians from the base plane
        float3 hinge = c + float3(-0.112, 0.0, -0.005);
        float3 ax = float3(sin(tilt - 1.5708), 0.0, cos(tilt - 1.5708));   // lid "up" direction in the x-z plane
        // lid frame: local x = across (world y), local y = lid thickness (normal), local z = lid up
        float3 lx = float3(0.0, 1.0, 0.0);
        float3 lz = normalize(float3(-0.30, 0.0, 0.954));
        float3 ly = normalize(cross(lz, lx));    // normal pointing to the +x side after normalisation sign fix
        if (ly.x < 0.0) ly = -ly;
        float3x3 frame = float3x3(lx, ly, lz);
        float3 lidC = hinge + lz * 0.105 + ly * 0.004;
        if (boxHitFrame(ro, rd, lidC, float3(0.155, 0.004, 0.105), frame, t, n) && t < h.t) {
            h.hit = true; h.t = t;
            float3 p = ro + rd * t;
            float3 local = transpose(frame) * (p - lidC);
            float3 col;
            if (dot(n, ly) > 0.5) {      // the screen
                float2 sq = float2(local.x / 0.145, local.z / 0.095);
                float bezel = step(max(abs(sq.x), abs(sq.y)), 1.0);
                float3 screen = float3(0.02, 0.05, 0.10);
                // live waveform
                float wave = 0.45 * sin(sq.x * 9.0 + time * 3.0) * exp(-abs(sq.x) * 0.8);
                float line = smoothstep(0.07, 0.0, abs(sq.y - wave));
                screen += float3(0.05, 0.55, 0.85) * line * 1.2 + float3(0.02, 0.06, 0.14) * (0.6 + 0.4 * sq.y);
                col = mix(float3(0.01), screen, bezel) * 1.7;
            } else {
                col = shadePBR(n, -rd, float3(0.60, 0.62, 0.66), 0.9, 70.0, 1.0, 0.9);
            }
            h.color = col;
        }
        // stand
        float zs = c.z - 0.02;
        if (zs > 0.05 && boxHit(ro, rd, float3(c.x, c.y, zs * 0.5), float3(0.012, 0.012, zs * 0.5), t, n) && t < h.t) {
            h.hit = true; h.t = t;
            h.color = shadePBR(n, -rd, float3(0.50, 0.52, 0.56), 0.8, 60.0, 1.0, 0.8);
        }
        return h;
    }

    // ---- surface of the room (the face the ray leaves through) ----
    float3 roomSurface(float3 pe, int face, float3 nIn, float3 rd, float3 room, texture3d<float> matTex, sampler lin,
                       constant Scene3DParams& P, float3 reflOrigin) {
        float3 col;
        float3 v = -rd;
        float shadow = softShadow(matTex, lin, pe, nIn, room, P);
        float edge = 1e9;
        for (int a = 0; a < 3; a++) {
            if ((face / 2) != a) { edge = min(edge, min(pe[a], room[a] - pe[a])); }
        }
        float ao = 0.55 + 0.45 * smoothstep(0.0, 0.5, edge);
        ao *= 1.0 - 0.38 * matTex.sample(lin, (pe + nIn * 0.12) / room).r;
        ao *= 1.0 - 0.18 * matTex.sample(lin, (pe + nIn * 0.32) / room).r;
        float3 albedo; float spec = 0.04; float shin = 20.0;
        float3 nn = nIn;
        if (face == 4) {          // wooden plank floor
            float plankW = 0.15;
            float idx = floor(pe.y / plankW);
            float r = hash12(float2(idx, 7.0));
            float seg = floor((pe.x + r * 1.3) / 1.3);
            float r2 = hash12(float2(idx, seg));
            float grain = fbm(float2(pe.x * 5.0, pe.y * 90.0 + r * 40.0));
            float streak = 0.5 + 0.5 * sin(pe.y * 260.0 + grain * 9.0);
            albedo = mix(float3(0.075, 0.042, 0.022), float3(0.20, 0.115, 0.058), clamp(r2 * 0.55 + grain * 0.5 + streak * 0.12, 0.0, 1.0));
            float seamY = smoothstep(0.0035, 0.0, abs(fract(pe.y / plankW) - 0.5) - 0.497);
            float seamX = smoothstep(0.004, 0.0, abs(fract((pe.x + r * 1.3) / 1.3) - 0.5) - 0.497);
            albedo *= 1.0 - 0.7 * max(seamX, seamY);
            spec = 0.9; shin = 55.0;
            nn = normalize(nIn + float3((grain - 0.5) * 0.04, (streak - 0.5) * 0.03, 0.0));
        } else if (face == 5) {   // ceiling
            albedo = float3(0.62, 0.63, 0.66) * (0.95 + 0.1 * fbm(pe.xy * 40.0));
        } else {                  // plastered walls with skirting board and picture rail
            float h = pe.z;
            float plaster = 0.94 + 0.12 * fbm(float2((face < 2 ? pe.y : pe.x) * 34.0, pe.z * 34.0));
            albedo = float3(0.50, 0.52, 0.56) * plaster;
            if (h < 0.11) { albedo = float3(0.72, 0.72, 0.70); spec = 0.35; shin = 30.0; }
            float cap = smoothstep(0.010, 0.0, abs(h - 0.11) - 0.0);
            albedo *= 1.0 - 0.35 * cap;
            if (h > room.z - 0.06) { albedo = float3(0.72, 0.72, 0.70); }
        }
        col = shadePBR(nn, v, albedo, spec, shin, shadow, ao);
        // glossy floor: Fresnel reflection of the room and of the speakers / laptop
        if (face == 4) {
            float fres = 0.05 + 0.95 * pow(1.0 - max(dot(nn, v), 0.0), 5.0);
            float3 rdir = reflect(rd, nn);
            float3 refl = envColor(rdir);
            float tBest = 1e9;
            ObjHit a = hitSpeaker(reflOrigin, rdir, P.s0.xyz);
            ObjHit b = hitSpeaker(reflOrigin, rdir, P.s1.xyz);
            ObjHit l = hitLaptop(reflOrigin, rdir, P.lis.xyz, 0.0);
            if (a.hit && a.t < tBest) { tBest = a.t; refl = a.color; }
            if (b.hit && b.t < tBest) { tBest = b.t; refl = b.color; }
            if (l.hit && l.t < tBest) { tBest = l.t; refl = l.color; }
            col = mix(col, refl, clamp(fres * 0.9 + 0.04, 0.0, 0.75));
        }
        // faint measurement grid (every 0.5 m)
        float2 sc = face < 2 ? pe.yz : (face < 4 ? pe.xz : pe.xy);
        float2 g = sc / 0.5;
        float2 w = fwidth(g) * 1.2 + 1e-4;
        float2 ln = 1.0 - smoothstep(float2(0.0), w, abs(fract(g - 0.5) - 0.5));
        col += float3(0.10, 0.17, 0.25) * max(ln.x, ln.y) * 0.22;
        return col;
    }

    fragment float4 scene3d_fragment(VOut in [[stage_in]],
                                     texture3d<float> fieldTex [[texture(0)]],
                                     texture3d<float> energyTex [[texture(1)]],
                                     texture3d<float> matTex [[texture(2)]],
                                     constant Scene3DParams& P [[buffer(0)]]) {
        constexpr sampler lin(filter::linear, address::clamp_to_edge, coord::normalized);
        constexpr sampler nn(filter::nearest, address::clamp_to_edge, coord::normalized);
        float2 pix = in.position.xy;
        float2 ndc = float2(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
        float3 ro = P.camPos.xyz;
        float3 rd = normalize(P.camFwd.xyz + P.camRight.xyz * (ndc.x * P.aspect * P.tanHalf) + P.camUp.xyz * (ndc.y * P.tanHalf));
        float3 room = P.room.xyz;
        float cell = P.room.w;
        float3 texel = 1.0 / P.dims.xyz;
        float3 L = keyDir();
        float time = P.pad;

        // Studio backdrop
        float2 vc = in.uv - 0.5;
        float3 bgCol = mix(float3(0.040, 0.046, 0.062), float3(0.008, 0.009, 0.014), clamp(dot(vc, vc) * 2.4, 0.0, 1.0));

        float wallT = 0.13;
        float2 rOuter = boxRange(ro, rd, float3(-wallT, -wallT, -0.09), room + float3(wallT, wallT, 0.0));
        float2 rr = boxRange(ro, rd, float3(0.0), room);
        if (rr.y < max(rr.x, 0.0)) {
            // Cut-away wall thickness: rays that only graze the shell show the plaster section.
            if (rOuter.y >= max(rOuter.x, 0.0)) {
                float3 pq = ro + rd * max(rOuter.x, 0.0);
                float3 inner = float3(0.0);
                float3 nOuter = float3(0, 0, 1);
                float3 lo = float3(-wallT, -wallT, -0.09), hi = room + float3(wallT, wallT, 0.0);
                float dd[6] = { pq.x - lo.x, hi.x - pq.x, pq.y - lo.y, hi.y - pq.y, pq.z - lo.z, hi.z - pq.z };
                int f = 0; float dm = dd[0];
                for (int k = 1; k < 6; k++) { if (dd[k] < dm) { dm = dd[k]; f = k; } }
                nOuter = f == 0 ? float3(-1,0,0) : (f == 1 ? float3(1,0,0) : (f == 2 ? float3(0,-1,0) : (f == 3 ? float3(0,1,0) : (f == 4 ? float3(0,0,-1) : float3(0,0,1)))));
                float3 sec = float3(0.78, 0.77, 0.73) * (0.35 + 0.8 * max(dot(nOuter, L), 0.0) + 0.25 * (0.5 + 0.5 * nOuter.z));
                return float4(aces(sec), 1.0);
            }
            return float4(bgCol, 1.0);
        }
        float tIn = max(rr.x, 0.0), tOut = rr.y;

        // ---- objects ----
        float tObj = 1e9; float3 objCol = float3(0.0); bool objHit = false;
        {
            ObjHit a = hitSpeaker(ro, rd, P.s0.xyz);
            ObjHit b = hitSpeaker(ro, rd, P.s1.xyz);
            ObjHit l = hitLaptop(ro, rd, P.lis.xyz, time);
            if (a.hit && a.t < tObj) { tObj = a.t; objCol = a.color; objHit = true; }
            if (b.hit && b.t < tObj) { tObj = b.t; objCol = b.color; objHit = true; }
            if (l.hit && l.t < tObj) { tObj = l.t; objCol = l.color; objHit = true; }
        }

        // ---- room surface behind everything ----
        float3 pe = ro + rd * tOut;
        float dists[6] = { pe.x, room.x - pe.x, pe.y, room.y - pe.y, pe.z, room.z - pe.z };
        int face = 0; float dmin = dists[0];
        for (int k = 1; k < 6; k++) { if (dists[k] < dmin) { dmin = dists[k]; face = k; } }
        float3 nIn = face == 0 ? float3(1, 0, 0) : (face == 1 ? float3(-1, 0, 0) : (face == 2 ? float3(0, 1, 0) : (face == 3 ? float3(0, -1, 0) : (face == 4 ? float3(0, 0, 1) : float3(0, 0, -1)))));
        float3 surf = roomSurface(pe, face, nIn, rd, room, matTex, lin, P, pe + nIn * 0.01);
        {
            float3 uvw = (pe + nIn * (cell * 0.75)) / room;
            FieldSample f = fieldAt(fieldTex, energyTex, lin, uvw, P);
            float k = P.surfaceMix * f.surf;
            // tint the lit material with the field colour so grain, plaster and shadows stay visible under the heat map
            float lum = dot(surf, float3(0.30, 0.59, 0.11));
            float3 painted = f.rgb * (0.50 + 1.55 * lum) + surf * 0.10;
            surf = mix(surf, painted, k * 0.92);
        }

        // ---- volume march ----
        float tEnd = objHit ? min(tObj, tOut) : tOut;
        float3 col = float3(0.0);
        float T = 1.0;
        bool solidHit = false;
        bool wasSolid = false;
        if (tEnd > tIn) {
            int n = clamp(int(ceil((tEnd - tIn) / (0.75 * cell))), 24, P.maxSteps);
            float stepLen = (tEnd - tIn) / float(n);
            float jitter = hash12(pix + P.pad);
            for (int i = 0; i < n; i++) {
                float t = tIn + (float(i) + jitter) * stepLen;
                float3 pos = ro + rd * t;
                float3 uvw = pos / room;
                float occ = matTex.sample(lin, uvw).r;
                if (occ > 0.3) {
                    float tLo = t - stepLen, tHi = t;
                    for (int b = 0; b < 5; b++) {
                        float tm = 0.5 * (tLo + tHi);
                        if (matTex.sample(lin, (ro + rd * tm) / room).r > 0.3) { tHi = tm; } else { tLo = tm; }
                    }
                    float3 hp = ro + rd * tHi;
                    uvw = hp / room;
                    float3 nrm = occupancyNormal(matTex, lin, uvw, texel * 1.6);
                    int id = int(matTex.sample(nn, uvw).g * 255.0 + 0.5);
                    if (id == 0) {
                        float3 offs[6] = { float3(texel.x,0,0), float3(-texel.x,0,0), float3(0,texel.y,0), float3(0,-texel.y,0), float3(0,0,texel.z), float3(0,0,-texel.z) };
                        for (int q = 0; q < 6; q++) { id = max(id, int(matTex.sample(nn, uvw + offs[q]).g * 255.0 + 0.5)); }
                    }
                    Surf m = surfaceMaterial(id, hp, nrm, -rd);
                    float sh = softShadow(matTex, lin, hp, m.normal, room, P);
                    float aoI = 0.65 + 0.35 * (1.0 - matTex.sample(lin, (hp + m.normal * 0.1) / room).r);
                    float3 sc2 = shadePBR(m.normal, -rd, m.albedo, m.spec, m.shin, sh, aoI);
                    if (id == 2) {   // glass: Fresnel reflection of the room
                        float fres = 0.04 + 0.96 * pow(1.0 - max(dot(m.normal, -rd), 0.0), 5.0);
                        sc2 = mix(sc2, envColor(reflect(rd, m.normal)) * 1.6, clamp(fres + 0.15, 0.0, 0.9));
                    }
                    float ghost = 1.0 - smoothstep(0.15, 0.9, tHi - tIn);
                    if (ghost > 0.05 && !wasSolid) {
                        float a = mix(m.alpha > 0.5 ? 1.0 : 0.5, 0.30, ghost);
                        sc2 = mix(sc2, sc2 * 1.9 + float3(0.05, 0.07, 0.09), ghost);
                        col += T * a * sc2;
                        T *= (1.0 - a);
                        wasSolid = true;
                        continue;
                    }
                    if (wasSolid) { continue; }
                    float a = m.alpha < 0.5 ? 0.55 : 1.0;
                    col += T * a * sc2;
                    T *= (1.0 - a);
                    if (T < 0.03) { solidHit = true; break; }
                    continue;
                }
                wasSolid = false;
                FieldSample f = fieldAt(fieldTex, energyTex, lin, uvw, P);
                float a = 1.0 - exp(-f.vol * P.density * stepLen * 3.2);
                col += T * a * f.rgb;
                T *= (1.0 - a);
                if (T < 0.02) break;
            }
        }
        if (!solidHit && T > 0.02) {
            float3 behind = objHit && tObj <= tOut ? objCol : surf;
            col += T * behind;
        }
        // finishing: gentle bloom-like lift on bright field colours, tone map, vignette, dither
        col *= 1.0 - 0.30 * clamp(dot(vc, vc) * 1.6, 0.0, 1.0);
        col = aces(col * 1.05);
        col += (hash12(pix * 1.7) - 0.5) / 255.0;
        return float4(max(col, 0.0), 1.0);
    }
    """
}

struct SimParams {
    var nx: Int32 = 0, ny: Int32 = 0, nz: Int32 = 0
    var lambda: Float = SimConstants.courant
    var dt: Float = 0
    var srcAmp: Float = 0
    var srcSigma: Float = 1.0
    var s0x: Int32 = 0, s0y: Int32 = 0, s0z: Int32 = 0
    var s1x: Int32 = 0, s1y: Int32 = 0, s1z: Int32 = 0
    var probeX: Int32 = 0, probeY: Int32 = 0, probeZ: Int32 = 0, probeIndex: Int32 = -1
    var energyDecay: Float = 0.9995
    var bx0: Float = 0, bx1: Float = 0, by0: Float = 0, by1: Float = 0, bz0: Float = 0, bz1: Float = 0
    var sourceCount: Int32 = 1
}

struct DisplayParams {
    var nx: Int32 = 0, ny: Int32 = 0, nz: Int32 = 0, mode: Int32 = 0
    var plane: Int32 = 0, slice: Int32 = 0
    var gain: Float = 1, energyGain: Float = 1
    var roomA: Float = 1, roomB: Float = 1
    var dbRange: Float = 40, dx: Float = 0.04
    var viewW: Float = 1, viewH: Float = 1
}

/// Compiled compute/render pipelines shared by the live view and offline simulations.
final class FDTDPipelines {
    let velocity: MTLComputePipelineState
    let pressure: MTLComputePipelineState
    let render: MTLRenderPipelineState
    let render3D: MTLRenderPipelineState

    init(device: MTLDevice) throws {
        let library = try device.makeLibrary(source: AcousticWaveSimulationSource.source, options: nil)
        velocity = try device.makeComputePipelineState(function: library.makeFunction(name: "update_velocity")!)
        pressure = try device.makeComputePipelineState(function: library.makeFunction(name: "update_pressure")!)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "wave_vertex")
        desc.fragmentFunction = library.makeFunction(name: "wave_fragment")
        desc.colorAttachments[0].pixelFormat = .rgba16Float
        render = try device.makeRenderPipelineState(descriptor: desc)
        let d3 = MTLRenderPipelineDescriptor()
        d3.vertexFunction = library.makeFunction(name: "wave_vertex")
        d3.fragmentFunction = library.makeFunction(name: "scene3d_fragment")
        d3.colorAttachments[0].pixelFormat = .rgba16Float
        render3D = try device.makeRenderPipelineState(descriptor: d3)
    }
}

struct Scene3DParams {
    var camPos = SIMD4<Float>(), camRight = SIMD4<Float>(), camUp = SIMD4<Float>(), camFwd = SIMD4<Float>()
    var room = SIMD4<Float>()
    var s0 = SIMD4<Float>(), s1 = SIMD4<Float>(), lis = SIMD4<Float>()
    var dims = SIMD4<Float>()
    var tanHalf: Float = 0.3, aspect: Float = 1, gain: Float = 1, energyGain: Float = 1
    var mode: Int32 = 0, maxSteps: Int32 = 160, dbRange: Float = 40, density: Float = 1
    var surfaceMix: Float = 0.85, viewW: Float = 1, viewH: Float = 1, pad: Float = 0
}

/// GPU buffers and stepping for one voxelised room.
final class FDTDEngine3D {
    let device: MTLDevice
    let pipelines: FDTDPipelines
    let grid: SimGrid3D
    let cells: MTLBuffer, p: MTLBuffer, ux: MTLBuffer, uy: MTLBuffer, uz: MTLBuffer, energy: MTLBuffer, probe: MTLBuffer
    let probeCapacity: Int
    private(set) var stepCount = 0

    init?(device: MTLDevice, pipelines: FDTDPipelines, grid: SimGrid3D, probeCapacity: Int = 1) {
        self.device = device
        self.pipelines = pipelines
        self.grid = grid
        self.probeCapacity = max(1, probeCapacity)
        let f = MemoryLayout<Float>.stride
        let n = grid.cellCount
        guard let c = device.makeBuffer(length: n * MemoryLayout<SimCell>.stride, options: .storageModeShared),
              let p = device.makeBuffer(length: n * f, options: .storageModeShared),
              let ux = device.makeBuffer(length: (grid.nx + 1) * grid.ny * grid.nz * f, options: .storageModeShared),
              let uy = device.makeBuffer(length: grid.nx * (grid.ny + 1) * grid.nz * f, options: .storageModeShared),
              let uz = device.makeBuffer(length: grid.nx * grid.ny * (grid.nz + 1) * f, options: .storageModeShared),
              let e = device.makeBuffer(length: n * f, options: .storageModeShared),
              let pr = device.makeBuffer(length: self.probeCapacity * f, options: .storageModeShared) else { return nil }
        (cells, self.p, self.ux, self.uy, self.uz, energy, probe) = (c, p, ux, uy, uz, e, pr)
        grid.cells.withUnsafeBytes { memcpy(c.contents(), $0.baseAddress!, $0.count) }
        reset()
    }

    func reset() {
        for b in [p, ux, uy, uz, energy, probe] { memset(b.contents(), 0, b.length) }
        stepCount = 0
    }

    /// Encodes `count` leapfrog steps. `source` returns the per-step injection amplitude.
    func encode(steps count: Int, into cmd: MTLCommandBuffer, sources: [SIMD3<Int>], probeCell: SIMD3<Int>?,
                source: (Int) -> Float) {
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        let tg = MTLSize(width: 8, height: 8, depth: 4)
        let faces = MTLSize(width: grid.nx + 1, height: grid.ny + 1, depth: grid.nz + 1)
        let cellsSize = MTLSize(width: grid.nx, height: grid.ny, depth: grid.nz)
        let fb = grid.faceBeta
        for _ in 0..<count {
            var prm = SimParams()
            prm.nx = Int32(grid.nx); prm.ny = Int32(grid.ny); prm.nz = Int32(grid.nz)
            prm.dt = Float(grid.dt)
            prm.srcAmp = source(stepCount)
            if let s = sources.first { prm.s0x = Int32(s.x); prm.s0y = Int32(s.y); prm.s0z = Int32(s.z) }
            if sources.count > 1 { prm.s1x = Int32(sources[1].x); prm.s1y = Int32(sources[1].y); prm.s1z = Int32(sources[1].z) }
            prm.sourceCount = Int32(sources.count)
            if let pc = probeCell, stepCount < probeCapacity {
                prm.probeX = Int32(pc.x); prm.probeY = Int32(pc.y); prm.probeZ = Int32(pc.z); prm.probeIndex = Int32(stepCount)
            }
            prm.bx0 = fb[0]; prm.bx1 = fb[1]; prm.by0 = fb[2]; prm.by1 = fb[3]; prm.bz0 = fb[4]; prm.bz1 = fb[5]
            enc.setComputePipelineState(pipelines.velocity)
            enc.setBuffer(cells, offset: 0, index: 0)
            enc.setBuffer(p, offset: 0, index: 1)
            enc.setBuffer(ux, offset: 0, index: 2)
            enc.setBuffer(uy, offset: 0, index: 3)
            enc.setBuffer(uz, offset: 0, index: 4)
            enc.setBytes(&prm, length: MemoryLayout<SimParams>.stride, index: 5)
            enc.dispatchThreads(faces, threadsPerThreadgroup: tg)
            enc.setComputePipelineState(pipelines.pressure)
            enc.setBuffer(cells, offset: 0, index: 0)
            enc.setBuffer(p, offset: 0, index: 1)
            enc.setBuffer(ux, offset: 0, index: 2)
            enc.setBuffer(uy, offset: 0, index: 3)
            enc.setBuffer(uz, offset: 0, index: 4)
            enc.setBuffer(energy, offset: 0, index: 5)
            enc.setBuffer(probe, offset: 0, index: 6)
            enc.setBytes(&prm, length: MemoryLayout<SimParams>.stride, index: 7)
            enc.dispatchThreads(cellsSize, threadsPerThreadgroup: tg)
            stepCount += 1
        }
        enc.endEncoding()
    }
}

/// Excitation signals. Both are zero-mean so a closed rigid room never accumulates static pressure.
public enum WaveExcitation: Equatable {
    /// Periodic Ricker wavelets (≈ 280 Hz) so wavefronts and reflections are visible.
    case pulses
    /// Continuous sine at a room-mode frequency to reveal standing-wave antinodes and nodes.
    case tone(Double)
}

public enum WaveDisplayMode: Int { case live = 0, levelMap = 1 }
/// `.volume` is the 3-D perspective view; `.top` / `.side` are flat slices through the room.
public enum WaveSliceMode: Int { case top = 0, side = 1, volume = 2 }

enum SimSource {
    /// Ricker wavelet value at time t (centre frequency f0, delayed by 1.3/f0).
    static func ricker(t: Double, f0: Double) -> Double {
        let a = Double.pi * f0 * (t - 1.3 / f0)
        return (1 - 2 * a * a) * exp(-a * a)
    }

    static func amplitude(_ e: WaveExcitation, step: Int, dt: Double) -> Float {
        let t = Double(step) * dt
        switch e {
        case .tone(let f):
            let ramp = min(1, t / 0.05)
            return Float(0.05 * ramp * sin(2 * Double.pi * f * t))
        case .pulses:
            return Float(0.4 * ricker(t: t.truncatingRemainder(dividingBy: 0.5), f0: 280))
        }
    }
}

/// Live 3-D room acoustics on the GPU: staggered pressure/velocity FDTD with real wall admittance and
/// porous absorbers, rendered either as a ray-marched 3-D scene or as a slice through the room.
public final class WaveSimulationController: NSObject, MTKViewDelegate {
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipelines: FDTDPipelines
    private var engine: FDTDEngine3D
    private var fieldTex: MTLTexture!, energyTex: MTLTexture!, matTex: MTLTexture!

    public private(set) var grid: SimGrid3D
    public var scene: SimScene { didSet { sceneChanged(old: oldValue) } }
    /// Statistical absorption of the room's surfaces (derived from the measured RT60 when available).
    public var baseAlpha: Double { didSet { if abs(baseAlpha - oldValue) > 1e-4 { rebuild() } } }
    public var excitation: WaveExcitation = .pulses { didSet { if excitation != oldValue { resetField() } } }
    public var displayMode: WaveDisplayMode = .live
    public var sliceMode: WaveSliceMode = .volume
    /// Slice position: fraction of room height (top view) or width (side view), 0...1.
    public var sliceFraction = 0.5
    public var isPaused = false
    public var stepsPerFrame = 80
    public var brightness: Float = 1
    public var dbRange: Float = 24
    /// 3-D view: opacity of the sound-field volume, and how strongly the field paints the room surfaces.
    public var volumeDensity: Float = 1
    public var surfaceMix: Float = 0.80
    /// Drawable resolution relative to points (capped by the screen's backing scale).
    public var renderQuality: CGFloat = 1.5
    public var camera: OrbitCamera
    /// GPU time of the last offscreen snapshot, in milliseconds (diagnostics).
    public private(set) var lastSnapshotGPUMilliseconds = 0.0
    private var autoGain: Float = 2, autoEnergyGain: Float = 4
    private var holdP: Float = 0, holdE: Float = 0
    private var frameCount = 0
    private var lastViewSize = CGSize(width: 1, height: 1)

    /// Seconds of simulated time per second of wall-clock time at 60 fps.
    public var timeScale: Double { Double(stepsPerFrame) * 60 * grid.dt }

    public init?(scene: SimScene, baseAlpha: Double = 0.12) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let pipelines = try? FDTDPipelines(device: device) else { return nil }
        let g = SimGrid3D(scene: scene, baseAlpha: baseAlpha)
        guard let engine = FDTDEngine3D(device: device, pipelines: pipelines, grid: g) else { return nil }
        self.device = device; self.queue = queue; self.pipelines = pipelines
        self.scene = scene; self.baseAlpha = baseAlpha; self.grid = g; self.engine = engine
        self.camera = .defaultCamera(room: scene.room)
        super.init()
        makeVolumeTextures()
    }

    private func sceneChanged(old: SimScene) {
        let resized = old.length != scene.length || old.width != scene.width || old.height != scene.height
        if resized { camera = .defaultCamera(room: scene.room) }
        if old.items != scene.items || resized { rebuild() }
    }

    private func rebuild() {
        grid = SimGrid3D(scene: scene, baseAlpha: baseAlpha)
        if let e = FDTDEngine3D(device: device, pipelines: pipelines, grid: grid) { engine = e }
        makeVolumeTextures()
        resetGain()
    }

    private func makeVolumeTextures() {
        let g = grid
        func desc(_ f: MTLPixelFormat, _ storage: MTLStorageMode) -> MTLTextureDescriptor {
            let d = MTLTextureDescriptor()
            d.textureType = .type3D; d.pixelFormat = f
            d.width = g.nx; d.height = g.ny; d.depth = g.nz
            d.usage = .shaderRead; d.storageMode = storage
            return d
        }
        fieldTex = device.makeTexture(descriptor: desc(.r32Float, .private))
        energyTex = device.makeTexture(descriptor: desc(.r32Float, .private))
        matTex = device.makeTexture(descriptor: desc(.rgba8Unorm, .shared))
        let bytes = g.materialVolume()
        bytes.withUnsafeBytes {
            matTex.replace(region: MTLRegionMake3D(0, 0, 0, g.nx, g.ny, g.nz), mipmapLevel: 0, slice: 0,
                           withBytes: $0.baseAddress!, bytesPerRow: g.nx * 4, bytesPerImage: g.nx * g.ny * 4)
        }
    }

    public func resetField() {
        engine.reset()
        resetGain()
    }

    private func resetGain() { autoGain = 20; autoEnergyGain = 20; holdP = 0; holdE = 0 }

    public func resetCamera() { camera = .defaultCamera(room: scene.room) }

    // MARK: Geometry for the SwiftUI overlay

    /// Aspect ratio (width/height) of the visible slice; the 3-D view fills its container.
    public var aspectRatio: Double? {
        switch sliceMode {
        case .top: return scene.length / scene.width
        case .side: return scene.length / scene.height
        case .volume: return nil
        }
    }

    /// Slice view: room x/y (top) or x/z (side) → normalised view coordinates.
    public func normalizedPoint(forRoom p: SIMD2<Double>) -> SIMD2<Double> {
        sliceMode == .top ? SIMD2(p.x / scene.length, p.y / scene.width) : SIMD2(p.x / scene.length, 1 - p.y / scene.height)
    }

    public func roomPoint(forNormalized n: SIMD2<Double>) -> SIMD2<Double> {
        sliceMode == .top ? SIMD2(n.x * scene.length, n.y * scene.width) : SIMD2(n.x * scene.length, (1 - n.y) * scene.height)
    }

    /// Height (top view) or y position (side view) of the slice plane in metres.
    public var slicePosition: Double { sliceMode == .top ? sliceFraction * scene.height : sliceFraction * scene.width }

    // 3-D camera helpers

    public func project(_ p: SIMD3<Double>, viewSize: CGSize) -> CGPoint? {
        guard viewSize.width > 1, viewSize.height > 1,
              let n = camera.project(p, aspect: Double(viewSize.width / viewSize.height)) else { return nil }
        return CGPoint(x: n.x * viewSize.width, y: n.y * viewSize.height)
    }

    private func viewRay(_ n: SIMD2<Double>, _ size: CGSize) -> (origin: SIMD3<Double>, direction: SIMD3<Double>) {
        camera.ray(forNormalized: n, aspect: Double(max(size.width, 1) / max(size.height, 1)))
    }

    public func pick(normalized n: SIMD2<Double>, viewSize: CGSize) -> PickResult {
        let r = viewRay(n, viewSize)
        return RoomPicking.pick(origin: r.origin, direction: r.direction, scene: scene)
    }

    public func groundPoint(normalized n: SIMD2<Double>, viewSize: CGSize, height: Double) -> SIMD2<Double>? {
        let r = viewRay(n, viewSize)
        return RoomPicking.groundPoint(origin: r.origin, direction: r.direction, height: height)
    }

    // MARK: MTKViewDelegate

    public func configure(_ view: MTKView) {
        view.device = device
        view.delegate = self
        view.colorPixelFormat = .rgba16Float
        view.framebufferOnly = true
        view.autoResizeDrawable = false
        view.preferredFramesPerSecond = 60
        view.clearColor = MTLClearColor(red: 0.003, green: 0.004, blue: 0.007, alpha: 1)
        if let layer = view.layer as? CAMetalLayer {
            layer.wantsExtendedDynamicRangeContent = true
            layer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)
        }
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    private var sourceCells: [SIMD3<Int>] {
        scene.speakers.map { grid.cell(for: SIMD3($0.x, $0.y, scene.speakerHeight)) }
    }

    private func scene3DParams(size: CGSize) -> Scene3DParams {
        var P = Scene3DParams()
        func v4(_ v: SIMD3<Double>, _ w: Double = 0) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
        let c = camera
        P.camPos = v4(c.position); P.camRight = v4(c.right); P.camUp = v4(c.up); P.camFwd = v4(c.forward)
        P.room = SIMD4(Float(scene.length), Float(scene.width), Float(scene.height), Float(grid.dx))
        P.s0 = v4(SIMD3(scene.speakers[0].x, scene.speakers[0].y, scene.speakerHeight))
        P.s1 = v4(SIMD3(scene.speakers[min(1, scene.speakers.count - 1)].x, scene.speakers[min(1, scene.speakers.count - 1)].y, scene.speakerHeight))
        P.lis = v4(SIMD3(scene.listener.x, scene.listener.y, scene.listenerHeight))
        P.dims = SIMD4(Float(grid.nx), Float(grid.ny), Float(grid.nz), 0)
        P.tanHalf = Float(c.tanHalf)
        P.aspect = Float(size.width / max(size.height, 1))
        P.gain = autoGain * brightness
        P.energyGain = autoEnergyGain * brightness
        P.mode = Int32(displayMode.rawValue)
        P.maxSteps = 170
        P.dbRange = dbRange
        P.density = volumeDensity
        P.surfaceMix = surfaceMix
        P.viewW = Float(size.width); P.viewH = Float(size.height)
        P.pad = Float(frameCount % 8) * 0.37
        return P
    }

    private func encodeVolumeUpload(into cmd: MTLCommandBuffer) {
        guard let blit = cmd.makeBlitCommandEncoder() else { return }
        let g = grid
        let size = MTLSize(width: g.nx, height: g.ny, depth: g.nz)
        for (buf, tex) in [(engine.p, fieldTex!), (engine.energy, energyTex!)] {
            blit.copy(from: buf, sourceOffset: 0, sourceBytesPerRow: g.nx * 4, sourceBytesPerImage: g.nx * g.ny * 4,
                      sourceSize: size, to: tex, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        }
        blit.endEncoding()
    }

    private func encodeScene3D(_ enc: MTLRenderCommandEncoder, size: CGSize) {
        enc.setRenderPipelineState(pipelines.render3D)
        var P = scene3DParams(size: size)
        enc.setFragmentTexture(fieldTex, index: 0)
        enc.setFragmentTexture(energyTex, index: 1)
        enc.setFragmentTexture(matTex, index: 2)
        enc.setFragmentBytes(&P, length: MemoryLayout<Scene3DParams>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    public func draw(in view: MTKView) {
        // Keep the drawable at a fixed multiple of the view size (render cost is per pixel).
        let scale = min(view.window?.backingScaleFactor ?? 2, renderQuality)
        let want = CGSize(width: max(view.bounds.width * scale, 16), height: max(view.bounds.height * scale, 16))
        if abs(want.width - view.drawableSize.width) > 1 || abs(want.height - view.drawableSize.height) > 1 { view.drawableSize = want }
        lastViewSize = view.bounds.size
        guard let drawable = view.currentDrawable, let pass = view.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer() else { return }
        if !isPaused {
            let exc = excitation, dt = grid.dt
            engine.encode(steps: stepsPerFrame, into: cmd, sources: sourceCells, probeCell: nil) { SimSource.amplitude(exc, step: $0, dt: dt) }
        }
        pass.colorAttachments[0].loadAction = .clear
        if sliceMode == .volume {
            encodeVolumeUpload(into: cmd)
            if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
                encodeScene3D(enc, size: view.drawableSize)
                enc.endEncoding()
            }
        } else if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
            enc.setRenderPipelineState(pipelines.render)
            var d = DisplayParams()
            d.nx = Int32(grid.nx); d.ny = Int32(grid.ny); d.nz = Int32(grid.nz)
            d.mode = Int32(displayMode.rawValue)
            d.plane = Int32(sliceMode.rawValue)
            let count = sliceMode == .top ? grid.nz : grid.ny
            d.slice = Int32(min(max(Int(sliceFraction * Double(count)), 0), count - 1))
            d.gain = autoGain * brightness
            d.energyGain = autoEnergyGain * brightness
            d.roomA = Float(scene.length)
            d.roomB = Float(sliceMode == .top ? scene.width : scene.height)
            d.dbRange = dbRange; d.dx = Float(grid.dx)
            d.viewW = Float(view.drawableSize.width); d.viewH = Float(view.drawableSize.height)
            enc.setFragmentBuffer(engine.p, offset: 0, index: 0)
            enc.setFragmentBuffer(engine.energy, offset: 0, index: 1)
            enc.setFragmentBuffer(engine.cells, offset: 0, index: 2)
            enc.setFragmentBytes(&d, length: MemoryLayout<DisplayParams>.stride, index: 3)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }
        cmd.present(drawable)
        frameCount += 1
        if frameCount % 5 == 0 {
            let exclude = sourceCells
            cmd.addCompletedHandler { [weak self] _ in self?.updateAutoGain(exclude: exclude) }
        }
        cmd.commit()
    }

    /// Renders the 3-D view offscreen (after optionally running the simulation) and returns it as an image.
    public func renderSnapshot(width: Int, height: Int, simulateSteps: Int = 0) -> CGImage? {
        guard let cmd = queue.makeCommandBuffer() else { return nil }
        if simulateSteps > 0 {
            let exc = excitation, dt = grid.dt
            engine.encode(steps: simulateSteps, into: cmd, sources: sourceCells, probeCell: nil) { SimSource.amplitude(exc, step: $0, dt: dt) }
        }
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        td.usage = [.renderTarget, .shaderRead]
        td.storageMode = .shared
        guard let target = device.makeTexture(descriptor: td) else { return nil }
        // Auto-gain from the current field so snapshots are exposed sensibly without a display loop.
        cmd.commit(); cmd.waitUntilCompleted()
        updateAutoGain(exclude: sourceCells, synchronous: true)
        guard let cmd2 = queue.makeCommandBuffer() else { return nil }
        encodeVolumeUpload(into: cmd2)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        if let enc = cmd2.makeRenderCommandEncoder(descriptor: pass) {
            encodeScene3D(enc, size: CGSize(width: width, height: height))
            enc.endEncoding()
        }
        cmd2.commit(); cmd2.waitUntilCompleted()
        lastSnapshotGPUMilliseconds = (cmd2.gpuEndTime - cmd2.gpuStartTime) * 1000
        var halves = [UInt16](repeating: 0, count: width * height * 4)
        halves.withUnsafeMutableBytes { target.getBytes($0.baseAddress!, bytesPerRow: width * 8, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0) }
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            for c in 0..<3 {
                let lin = Double(Float16(bitPattern: halves[i * 4 + c]))
                let v = lin <= 0.0031308 ? 12.92 * lin : 1.055 * pow(lin, 1 / 2.4) - 0.055
                bytes[i * 4 + c] = UInt8(max(0, min(255, (v * 255).rounded())))
            }
        }
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// Keeps the colour scale sensible: peak-hold with slow release, ignoring the hot spots at the speakers.
    private func updateAutoGain(exclude: [SIMD3<Int>], synchronous: Bool = false) {
        let g = grid
        let p = engine.p.contents().bindMemory(to: Float.self, capacity: g.cellCount)
        let e = engine.energy.contents().bindMemory(to: Float.self, capacity: g.cellCount)
        var maxP: Float = 1e-6, maxE: Float = 1e-9
        for k in 0..<g.nz {
            for j in 0..<g.ny {
                for i in 0..<g.nx {
                    if exclude.contains(where: { abs($0.x - i) < 5 && abs($0.y - j) < 5 && abs($0.z - k) < 5 }) { continue }
                    let idx = g.index(i, j, k)
                    maxP = max(maxP, abs(p[idx]))
                    maxE = max(maxE, e[idx])
                }
            }
        }
        let apply = { [weak self] in
            guard let self else { return }
            self.holdP = max(maxP, self.holdP * 0.97)
            self.holdE = max(maxE, self.holdE * 0.97)
            let tp = min(max(0.9 / self.holdP, 1e-4), 1e5)
            let te = min(max(1 / self.holdE, 1e-4), 1e12)
            if synchronous { self.autoGain = tp; self.autoEnergyGain = te; return }
            self.autoGain = tp < self.autoGain ? tp : min(tp, self.autoGain * 1.6)
            self.autoEnergyGain = te < self.autoEnergyGain ? te : min(te, self.autoEnergyGain * 1.6)
        }
        if synchronous { apply() } else { DispatchQueue.main.async(execute: apply) }
    }

    // MARK: Offline simulation of the response at the listener

    /// Runs a broadband pulse through `scene` and returns the simulated response at the listener (relative dB).
    /// Blocks until the GPU is done: call it off the main thread.
    public func simulateResponse(scene: SimScene, baseAlpha: Double, seconds: Double = 0.7) -> FrequencyResponse? {
        let g = SimGrid3D(scene: scene, baseAlpha: baseAlpha)
        let steps = Int(seconds / g.dt)
        guard let eng = FDTDEngine3D(device: device, pipelines: pipelines, grid: g, probeCapacity: steps),
              let q = device.makeCommandQueue() else { return nil }
        let sources = scene.speakers.map { g.cell(for: SIMD3($0.x, $0.y, scene.speakerHeight)) }
        let probe = g.cell(for: SIMD3(scene.listener.x, scene.listener.y, scene.listenerHeight))
        let dt = g.dt
        var injected = [Float](repeating: 0, count: steps)
        var done = 0
        while done < steps {
            let chunk = min(1500, steps - done)
            guard let cmd = q.makeCommandBuffer() else { return nil }
            let base = done
            eng.encode(steps: chunk, into: cmd, sources: sources, probeCell: probe) { step in
                let s = Float(SimSource.ricker(t: Double(step) * dt, f0: 180))
                if step < injected.count { injected[step] = s }
                return s * 0.4
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            done = base + chunk
        }
        let samples = Array(UnsafeBufferPointer(start: eng.probe.contents().bindMemory(to: Float.self, capacity: steps), count: steps))
        return SimResponse.compute(probe: samples, source: injected, dt: dt)
    }

    /// Runs steps synchronously on the live engine and reports the pressure range (tests/diagnostics).
    public func runForTesting(steps: Int) -> (maxAbs: Float, hasNaN: Bool) {
        guard let cmd = queue.makeCommandBuffer() else { return (0, false) }
        let exc = excitation, dt = grid.dt
        engine.encode(steps: steps, into: cmd, sources: sourceCells, probeCell: nil) { SimSource.amplitude(exc, step: $0, dt: dt) }
        cmd.commit()
        cmd.waitUntilCompleted()
        let p = engine.p.contents().bindMemory(to: Float.self, capacity: grid.cellCount)
        var m: Float = 0
        var nan = false
        for i in 0..<grid.cellCount { if p[i].isNaN { nan = true } else { m = max(m, abs(p[i])) } }
        return (m, nan)
    }

    /// Runs the engine for `steps` with the CPU-reference source and returns the final pressure field (GPU/CPU comparison).
    func runPressureField(grid g: SimGrid3D, steps: Int, sources: [SIMD3<Int>], amplitude: @escaping (Int) -> Float) -> [Float]? {
        guard let eng = FDTDEngine3D(device: device, pipelines: pipelines, grid: g), let cmd = queue.makeCommandBuffer() else { return nil }
        eng.encode(steps: steps, into: cmd, sources: sources, probeCell: nil, source: amplitude)
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: eng.p.contents().bindMemory(to: Float.self, capacity: g.cellCount), count: g.cellCount))
    }
}

/// Turns the probe signal of an offline run into a response curve, dividing out the source wavelet.
public enum SimResponse {
    public static func compute(probe: [Float], source: [Float], dt: Double) -> FrequencyResponse {
        let n = probe.count
        guard n > 64 else { return FrequencyResponse(db: [Double](repeating: 0, count: FrequencyGrid.count)) }
        let fs = 1 / dt
        let size = DSPMath.nextPowerOfTwo(max(1 << 15, n * 2))
        func spectrum(_ x: [Float], taper: Bool) -> [Double] {
            var d = x.map { Double($0) }
            if taper {
                let start = Int(Double(n) * 0.6)
                for i in start..<n { d[i] *= 0.5 * (1 + cos(Double.pi * Double(i - start) / Double(n - start))) }
            }
            let (re, im) = FFT.shared(size: size).forward(d)
            return (0...(size / 2)).map { re[$0] * re[$0] + im[$0] * im[$0] }
        }
        let ps = spectrum(probe, taper: true)
        let qs = spectrum(source, taper: false)
        let qMax = qs.max() ?? 1
        let ratio = zip(ps, qs).map { $1 > qMax * 1e-4 ? $0 / $1 : 0 }
        var power = ResponseAnalyzer.mapToGrid(bins: ratio.map { max($0, 1e-30) }, binHz: fs / Double(size))
        // Reference: mean level 60–300 Hz.
        let lo = FrequencyGrid.index(nearest: 60), hi = FrequencyGrid.index(nearest: 300)
        let ref = power[lo...hi].map { Num.db(power: $0) }.reduce(0, +) / Double(hi - lo + 1)
        power = power.map { $0 * pow(10, -ref / 10) }
        // Outside the wavelet's band the ratio is meaningless: hold the edge values.
        var db = power.map { Num.db(power: $0) }
        let first = FrequencyGrid.index(nearest: 28), last = FrequencyGrid.index(nearest: 420)
        for i in 0..<first { db[i] = db[first] }
        for i in (last + 1)..<db.count { db[i] = db[last] }
        return FrequencyResponse(db: db)
    }
}
