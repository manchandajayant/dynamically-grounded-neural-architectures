// One CUDA block per trial. Time in ms. Each thread owns one oscillator.
struct V {
    float x, y, z;
    __device__ V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ V operator*(float s) const { return {s * x, s * y, s * z}; }
};
__device__ inline float soft(float x) { return x > 16.f ? x : log1pf(expf(x)); }
__device__ inline V rhs(V u, float c, float a) {
    float X = .007f * soft(150.134f * u.x + .476f), Y = .016f * soft(62.873f * u.y - .481f),
          Z = .012f * soft(87 * u.z + .781f);
    return {.1f * (-u.x + 8.949f * X - 7.4f * Y - 2.952f * Z + .048f * c + a),
            .1f * (-u.y + 9.123f * X - 7.386f * Y - 3.072f * Z + .055f * c),
            .02f * (-u.z + 8.935f * X - 4 * Y - Z + .068f * c - .1f)};
}
__device__ inline V vjp(V u, V g, float &dc, float &da) {
    float x = .1f * g.x, y = .1f * g.y, z = .02f * g.z;
    dc += .048f * x + .055f * y + .068f * z;
    da += x;
    return {-x + (8.949f * x + 9.123f * y + 8.935f * z) * (.007f * 150.134f) /
                     (1 + expf(-150.134f * u.x - .476f)),
            -y + (-7.4f * x - 7.386f * y - 4 * z) * (.016f * 62.873f) /
                     (1 + expf(-62.873f * u.y + .481f)),
            -z + (-2.952f * x - 3.072f * y - z) * (.012f * 87) / (1 + expf(-87 * u.z - .781f))};
}
__device__ inline V rk(V s, float c, float a) {
    V k1 = rhs(s, c, a), k2 = rhs(s + k1 * .5f, c, a), k3 = rhs(s + k2 * .5f, c, a),
      k4 = rhs(s + k3, c, a);
    return s + (k1 + k2 * 2 + k3 * 2 + k4) * (1.f / 6);
}
__device__ inline V reverse_rk(V s, float c, float a, V g, float &dc, float &da) {
    V u = s + rhs(s, c, a) * .5f, v = s + rhs(u, c, a) * .5f, w = s + rhs(v, c, a);
    V h4 = vjp(w, g * (1.f / 6), dc, da);
    V h3 = vjp(v, g * (1.f / 3) + h4, dc, da);
    V h2 = vjp(u, g * (1.f / 3) + h3 * .5f, dc, da);
    V h1 = vjp(s, g * (1.f / 6) + h2 * .5f, dc, da);
    return g + h1 + h2 + h3 + h4;
}
__device__ inline float inner(const float *w, const float *v) {
    float total = 0;
#pragma unroll 8
    for (int j = 0; j < 64; j++)
        total += w[j * 64] * v[j];
    return total;
}
// Each oscillator receives velocity feedback on x and position feedback on c.
// c follows an exponential step with its local target held constant for 1 ms.
extern "C" __global__ void forward64(int T, float beta, const float *clicks, const float *wi,
                                     const float *wt, const float *ui, const float *ut,
                                     const float *bias, float *tape, float *out) {
    int b = blockIdx.x, i = threadIdx.x;
    __shared__ float vs[64], xs[64], w[4096], u[4096];
    for (int j = 0; j < 64; j++) {
        w[j * 64 + i] = wt[j * 64 + i];
        u[j * 64 + i] = ut[j * 64 + i];
    }
    V s = {0, 0, 0};
    float v = 0, c = .22f;
    for (int k = 0; k < T; k++) {
        int pos = b * T + k;
        vs[i] = v;
        xs[i] = s.x;
        __syncthreads();
        float a = .004f * tanhf(clicks[pos] * wi[i] + inner(w + i, vs));
        float q = 1.f / (1 + expf(-(bias[i] + clicks[pos] * ui[i] + inner(u + i, xs))));
        __syncthreads();
        V n = rk(s, c, a);
        float *r = tape + pos * 7 * 64 + i;
        r[0] = s.x;
        r[64] = s.y;
        r[128] = s.z;
        r[192] = c;
        r[256] = a;
        r[320] = q;
        r[384] = v;
        float *o = out + pos * 192 + i;
        o[0] = n.x;
        o[64] = n.y;
        o[128] = n.z;
        c += beta * (q - c);
        v = 10 * (n.x - s.x);
        s = n;
    }
}

extern "C" __global__ void backward64(int T, float beta, const float *wr, const float *ur,
                                      const float *tape, const float *dout, const float *ddrive,
                                      float *daout, float *dqout) {
    int b = blockIdx.x, i = threadIdx.x;
    __shared__ float as[64], qs[64], w[4096], u[4096];
    for (int j = 0; j < 64; j++) {
        w[j * 64 + i] = wr[j * 64 + i];
        u[j * 64 + i] = ur[j * 64 + i];
    }
    V g = {0, 0, 0};
    float gv = 0, gc = 0;
    for (int k = T - 1; k >= 0; k--) {
        int pos = b * T + k;
        const float *r = tape + pos * 7 * 64 + i, *d = dout + pos * 192 + i;
        g = g + V{d[0] + 10 * gv, d[64], d[128]};
        float dc = 0, da = 0, q = r[320], t = r[256] * 250;
        g = reverse_rk({r[0], r[64], r[128]}, r[192], r[256], g, dc, da);
        g.x -= 10 * gv;
        daout[pos * 64 + i] = as[i] = da * .004f * (1 - t * t);
        dqout[pos * 64 + i] = qs[i] = gc * beta * q * (1 - q);
        // The returned c is the pre-step state. Its loss enters after
        // differentiating the update from c[k] to c[k+1].
        gc = gc * (1 - beta) + dc + ddrive[pos * 64 + i];
        __syncthreads();
        gv = inner(w + i, as);
        g.x += inner(u + i, qs);
        __syncthreads();
    }
}
