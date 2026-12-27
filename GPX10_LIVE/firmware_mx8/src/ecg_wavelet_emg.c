/**
 * @file    ecg_wavelet_emg.c
 * @brief   [emg-db6] Streaming db6 wavelet EMG denoiser (see ecg_wavelet_emg.h).
 *          Mirrors gpx_compile/analysis/wavelet_emg_model.py loop for loop.
 */
#include <string.h>
#include <math.h>
#include "ecg_wavelet_emg.h"

#ifdef USE_DB4_FAST
/* [v4-db4] 8-tap db4 (N=32, H=8, R=8 -> 125 ms delay, ~41% fewer MACs/sample than db6) */
#define WL 8U
static const float LO[WL] = {
    2.303778133089e-01f, 7.148465705529e-01f, 6.308807679299e-01f, -2.798376941686e-02f,
    -1.870348117191e-01f, 3.084138183556e-02f, 3.288301166689e-02f, -1.059740178507e-02f };
static const float HI[WL] = {
    -1.059740178507e-02f, -3.288301166689e-02f, 3.084138183556e-02f, 1.870348117191e-01f,
    -2.798376941686e-02f, -6.308807679299e-01f, 7.148465705529e-01f, -2.303778133089e-01f };

#define K_SIG   0.85f
#define UNIV    2.6327688f            /* sqrt(2 ln 32) */
#define PROT    6U                    /* +-47 ms around a QRS slope peak */
#define QRS_DECAY (1.0f - 1.0f / 256.0f)
#else
#define WL 12U
static const float LO[WL] = {
    1.115407433501e-01f, 4.946238903985e-01f, 7.511339080211e-01f, 3.152503517092e-01f,
    -2.262646939654e-01f, -1.297668675673e-01f, 9.750160558732e-02f, 2.752286553031e-02f,
    -3.158203931749e-02f, 5.538422011615e-04f, 4.777257510946e-03f, -1.077301085308e-03f };
static const float HI[WL] = {
    -1.077301085308e-03f, -4.777257510946e-03f, 5.538422011615e-04f, 3.158203931749e-02f,
    2.752286553031e-02f, -9.750160558732e-02f, -1.297668675673e-01f, 2.262646939654e-01f,
    3.152503517092e-01f, -7.511339080211e-01f, 4.946238903985e-01f, -1.115407433501e-01f };

#define K_SIG   0.9f
#define UNIV    3.3302184f            /* sqrt(2 ln 256) */
#define PROT    7U                    /* +-55 ms around a QRS slope peak */
#define QRS_DECAY (1.0f - 1.0f / 256.0f)
#endif

static void dwt(const float *x, uint32_t n, float *a, float *d)
{
    for (uint32_t k = 0U; k < n / 2U; ++k) {
        float sa = 0.0f, sd = 0.0f;
        uint32_t i = 2U * k;
        for (uint32_t j = 0U; j < WL; ++j) {
            float v = x[i]; sa += LO[j] * v; sd += HI[j] * v;
            if (++i == n) i = 0U;
        }
        a[k] = sa; d[k] = sd;
    }
}

static void idwt(const float *a, const float *d, uint32_t n, float *x)
{
    memset(x, 0, n * sizeof(float));
    for (uint32_t k = 0U; k < n / 2U; ++k) {
        uint32_t i = 2U * k;
        for (uint32_t j = 0U; j < WL; ++j) {
            x[i] += a[k] * LO[j] + d[k] * HI[j];
            if (++i == n) i = 0U;
        }
    }
}

/* median of |v| (n <= 48), by insertion sort on a copy */
static float med_abs(const float *v, uint32_t n)
{
    float t[48];
    for (uint32_t i = 0U; i < n; ++i) {
        float x = fabsf(v[i]);
        uint32_t j = i;
        while (j > 0U && t[j - 1U] > x) { t[j] = t[j - 1U]; --j; }
        t[j] = x;
    }
    return (n & 1U) ? t[n / 2U] : 0.5f * (t[n / 2U - 1U] + t[n / 2U]);
}

static void garrote(float *d, uint32_t n, float th)
{
    float t2 = th * th;
    for (uint32_t i = 0U; i < n; ++i) d[i] = (fabsf(d[i]) > th) ? (d[i] - t2 / d[i]) : 0.0f;
}

void ecg_wavelet_reset(ecg_wavelet_t *w)
{
    memset(w, 0, sizeof(*w));
    w->last_q = 0xFFFFFF00UL;
}

static void block(ecg_wavelet_t *w)
{
    static float x[ECG_WAVELET_N], a1[ECG_WAVELET_N / 2U], d1[ECG_WAVELET_N / 2U],
                 a2[ECG_WAVELET_N / 4U], d2[ECG_WAVELET_N / 4U], r1[ECG_WAVELET_N / 2U], r[ECG_WAVELET_N];
    float mu = 0.0f;
    for (uint32_t i = 0U; i < ECG_WAVELET_N; ++i) mu += w->win[i];
    mu /= (float)ECG_WAVELET_N;
    for (uint32_t i = 0U; i < ECG_WAVELET_N; ++i) x[i] = w->win[i] - mu;
    dwt(x, ECG_WAVELET_N, a1, d1);
    dwt(a1, ECG_WAVELET_N / 2U, a2, d2);
    float s1 = med_abs(d1, ECG_WAVELET_N / 2U) / 0.6745f;
    float s2 = med_abs(d2, ECG_WAVELET_N / 4U) / 0.6745f;
    if (!w->have_sig) { w->sig[0] = s1; w->sig[1] = s2; w->have_sig = 1U; }
    else { w->sig[0] = K_SIG * w->sig[0] + (1.0f - K_SIG) * s1; w->sig[1] = K_SIG * w->sig[1] + (1.0f - K_SIG) * s2; }
    garrote(d1, ECG_WAVELET_N / 2U, UNIV * w->sig[0]);
    garrote(d2, ECG_WAVELET_N / 4U, UNIV * w->sig[1]);
    idwt(a2, d2, ECG_WAVELET_N / 2U, r1);
    idwt(r1, d1, ECG_WAVELET_N, r);
    uint32_t e = w->t + 1U;              /* window = samples e-N .. e-1 */
    for (uint32_t k = 0U; k < ECG_WAVELET_HOP; ++k) {
        uint32_t s = e - ECG_WAVELET_RIGHT - ECG_WAVELET_HOP + k;
        w->den[s % ECG_WAVELET_RING] = r[ECG_WAVELET_N - ECG_WAVELET_RIGHT - ECG_WAVELET_HOP + k] + mu;
    }
}

float ecg_wavelet_step(ecg_wavelet_t *w, float y, float *bypass)
{
    if (!w->started) { w->started = 1U; w->t = 0U; w->x1 = y; }
    else w->t++;
    uint32_t t = w->t;
    w->raw[t % ECG_WAVELET_RING] = y;

    /* QRS protection: slope peak above half the decaying slope maximum, refractory 26 samples */
    float dx = fabsf(y - w->x1); w->x1 = y;
    w->thr_q *= QRS_DECAY;
    if (dx > 0.5f * w->thr_q && (t - w->last_q) > 26U) {
        w->last_q = t; w->prot_until = t + PROT;
        for (uint32_t k = 1U; k <= PROT; ++k) w->prot[(t - k) % ECG_WAVELET_RING] = 1U;
    }
    if (dx > w->thr_q) w->thr_q = dx;
    w->prot[t % ECG_WAVELET_RING] = (uint8_t)(t <= w->prot_until);

    w->win[w->fill++] = y;
    if (w->fill == ECG_WAVELET_N) {
        block(w);
        memmove(w->win, w->win + ECG_WAVELET_HOP, (ECG_WAVELET_N - ECG_WAVELET_HOP) * sizeof(float));
        w->fill = ECG_WAVELET_N - ECG_WAVELET_HOP;
    }

    if (t < ECG_WAVELET_DELAY) { *bypass = w->raw[0]; return w->raw[0]; }
    uint32_t s = (t - ECG_WAVELET_DELAY) % ECG_WAVELET_RING;
    *bypass = w->raw[s];
    if (t < ECG_WAVELET_N || w->prot[s]) return w->raw[s];   /* the first block covers samples >= N-R-H */
    return w->den[s];
}

/* [emg-db6] Boot self-test: 512 samples of sine + QRS-like spikes + LCG noise through a fresh denoiser.
 * gpx_compile/analysis/wavelet_emg_model.py --selftest prints the same three numbers. */
void ecg_wavelet_selftest(float out[3])
{
    static ecg_wavelet_t w;
    ecg_wavelet_reset(&w);
    uint32_t st = 12345U;
    float acc = 0.0f, s200 = 0.0f, s400 = 0.0f;
    for (uint32_t n = 0U; n < 512U; ++n) {
        st = st * 1664525U + 1013904223U;
        float noise = ((float)((st >> 16) & 0xFFFFU) / 65536.0f - 0.5f) * 1600.0f;
        uint32_t ph = n % 100U;
        float spike = (ph < 6U) ? 8000.0f * (1.0f - fabsf((float)ph - 2.5f) / 3.5f) : 0.0f;
        float x = 3000.0f * sinf(6.2831853f * 1.2f * (float)n / 128.0f) + spike + noise;
        float byp;
        float y = ecg_wavelet_step(&w, x, &byp);
        if (n >= 150U) acc += (y - byp) * (y - byp);
        if (n == 200U) s200 = y;
        if (n == 400U) s400 = y;
    }
    out[0] = sqrtf(acc / 362.0f); out[1] = s200; out[2] = s400;
}
