/* Hand-written GRU step for the inference profile. Analysis prototype: not shipped.
 *
 * Same computation as onnxruntime's GRU node with linear_before_reset = 1, for K members of L layers of H units:
 *   z = logistic(Wz x + Rz h + bz)         r = logistic(Wr x + Rr h + br)
 *   n = tanh(Wh x + r * (Rh h + bRh) + bWh)         h' = (1 - z) * n + z * h
 * logistic and tanh are MLAS's rational approximations (the constants of MlasComputeLogistic / MlasComputeTanh), so
 * only the summation order differs from onnxruntime. All state lives here; step() takes no arguments, so the ctypes
 * call stays as cheap as a call can be. Weights are column-major copies, read four columns at a time. */
#include <stdlib.h>
#include <string.h>

#define MAX_MEMBERS 16
#define MAX_LAYERS 4
#define MAX_H 512

typedef struct {
    int n_in;
    float *W, *R;                       /* (3H, n_in), (3H, H), column-major */
    float *bias;                        /* 3H gate biases: Wb + Rb for z and r, Wb for h */
    float *bias_rh;                     /* H: Rb of the h gate, inside r * (...) */
    float *h;
} layer_t;

static int K, L, H, N;
static layer_t layers[MAX_MEMBERS][MAX_LAYERS];
static float *head_w[MAX_MEMBERS], *head_b[MAX_MEMBERS];   /* (2, H) row-major, 2 */
static const float *mean, *inv_or_std;
static float clip_value;
static float *in_row, *out_row;
static float x_norm[1024];

static inline void gaxpy(int m, int n, const float *restrict A, const float *restrict x, float *restrict y) {
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const float *restrict a0 = A + (long)j * m, *restrict a1 = a0 + m, *restrict a2 = a1 + m, *restrict a3 = a2 + m;
        const float x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
        for (int i = 0; i < m; i++)
            y[i] += a0[i] * x0 + a1[i] * x1 + a2[i] * x2 + a3[i] * x3;
    }
    for (; j < n; j++) {
        const float *restrict a = A + (long)j * m;
        const float xj = x[j];
        for (int i = 0; i < m; i++)
            y[i] += a[i] * xj;
    }
}

static inline void logistic(int n, const float *restrict x, float *restrict y) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        v = v < -18.0f ? -18.0f : (v > 18.0f ? 18.0f : v);
        const float s = v * v;
        float p = 4.37031012579801e-11f;
        p = p * s + 1.15627324459942e-07f;
        p = p * s + 6.08574864600143e-05f;
        p = p * s + 8.51377133304701e-03f;
        p = p * s + 2.48287947061529e-01f;
        p = p * v;
        float q = 6.10247389755681e-13f;
        q = q * s + 5.76102136993427e-09f;
        q = q * s + 6.29106785017040e-06f;
        q = q * s + 1.70198817374094e-03f;
        q = q * s + 1.16817656904453e-01f;
        q = q * s + 9.93151921023180e-01f;
        y[i] = p / q + 0.5f;
    }
}

static inline void hyperbolic(int n, const float *restrict x, float *restrict y) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        v = v < -9.0f ? -9.0f : (v > 9.0f ? 9.0f : v);
        const float s = v * v;
        float p = -2.76076847742355e-16f;
        p = p * s + 2.00018790482477e-13f;
        p = p * s - 8.60467152213735e-11f;
        p = p * s + 5.12229709037114e-08f;
        p = p * s + 1.48572235717979e-05f;
        p = p * s + 6.37261928875436e-04f;
        p = p * s + 4.89352455891786e-03f;
        p = p * v;
        float q = 1.19825839466702e-06f;
        q = q * s + 1.18534705686654e-04f;
        q = q * s + 2.26843463243900e-03f;
        q = q * s + 4.89352518554385e-03f;
        y[i] = p / q;
    }
}

static void layer_step(const layer_t *restrict l, const float *restrict x) {
    float a[3 * MAX_H] __attribute__((aligned(64)));
    float b[3 * MAX_H] __attribute__((aligned(64)));
    float z[MAX_H] __attribute__((aligned(64)));
    float r[MAX_H] __attribute__((aligned(64)));
    float n[MAX_H] __attribute__((aligned(64)));
    float *restrict h = l->h;
    const int H2 = 2 * H, H3 = 3 * H;
    memcpy(a, l->bias, H3 * sizeof(float));
    memset(b, 0, H3 * sizeof(float));
    gaxpy(H3, l->n_in, l->W, x, a);
    gaxpy(H3, H, l->R, h, b);
    for (int i = 0; i < H2; i++)
        a[i] += b[i];
    logistic(H, a, z);
    logistic(H, a + H, r);
    for (int i = 0; i < H; i++)
        a[H2 + i] += r[i] * (b[H2 + i] + l->bias_rh[i]);
    hyperbolic(H, a + H2, n);
    for (int i = 0; i < H; i++)
        h[i] = (1.0f - z[i]) * n[i] + z[i] * h[i];
}

void gru_setup(int members, int n_layers, int hidden, int n_features, const float *m, const float *s, float clip,
               float *features, float *prediction) {
    K = members; L = n_layers; H = hidden; N = n_features;
    mean = m; inv_or_std = s; clip_value = clip; in_row = features; out_row = prediction;
}

void gru_layer(int member, int layer, int n_in, float *W, float *R, float *bias, float *bias_rh, float *h) {
    layers[member][layer] = (layer_t){n_in, W, R, bias, bias_rh, h};
}

void gru_head(int member, float *w, float *b) {
    head_w[member] = w; head_b[member] = b;
}

void gru_reset(void) {
    for (int k = 0; k < K; k++)
        for (int l = 0; l < L; l++)
            memset(layers[k][l].h, 0, H * sizeof(float));
}

void gru_step(void) {
    for (int i = 0; i < N; i++) {
        const float v = (in_row[i] - mean[i]) / inv_or_std[i];
        x_norm[i] = v < -clip_value ? -clip_value : (v > clip_value ? clip_value : v);
    }
    float sum[2] = {0.0f, 0.0f};
    for (int k = 0; k < K; k++) {
        const float *x = x_norm;
        for (int l = 0; l < L; l++) {
            layer_step(&layers[k][l], x);
            x = layers[k][l].h;
        }
        float p0 = 0.0f, p1 = 0.0f;
        for (int i = 0; i < H; i++) {
            p0 += head_w[k][i] * x[i];
            p1 += head_w[k][H + i] * x[i];
        }
        sum[0] += p0 + head_b[k][0];
        sum[1] += p1 + head_b[k][1];
    }
    out_row[0] = sum[0] / (float)K;
    out_row[1] = sum[1] / (float)K;
}
