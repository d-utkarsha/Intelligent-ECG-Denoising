/**
 * @file    v4_mlp_classifier.c
 * @brief   Pure-C Cortex-M4F implementation of v4_mlp_dsp40 (4,836 params, 4,736 MACs).
 *          Drop-in replacement for mx8_noise_classifier.c:
 *            - Zero dependency on proprietary gc_model.o
 *            - Zero MX8 sampling pause (100% unbroken 128 Hz ECG!)
 *            - 40 physics-informed features: FFT band ratios, PLI sharpness,
 *              spectral shape, robust derivatives, 6x0.5s burst ratios, 2-level db4 DWT
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "mx8_noise_classifier.h"
#include "gpx10_v4_mlp_weights.h"
#include "ecg_hardware_io.h"

#define V4_FFT_N   384U
#define V4_SUB_N   128U
#define V4_HALF_N  (V4_FFT_N / 2U)
#define V4_FS      128.0f
#define TWO_PI     6.283185307f

/* db4 low-pass & high-pass analysis taps (8 taps) */
static const float DB4_LO[8] = {
    -0.0105974018f,  0.0328830117f,  0.0308413818f, -0.1870348117f,
    -0.0279837694f,  0.6308807679f,  0.7148465706f,  0.2303778133f
};
static const float DB4_HI[8] = {
    -0.2303778133f,  0.7148465706f, -0.6308807679f, -0.0279837694f,
     0.1870348117f,  0.0308413818f, -0.0328830117f, -0.0105974018f
};

static mx8_result_t s_last;
static float s_x[MX8_WIN_LEN];
static float s_sr[3][V4_SUB_N];
static float s_si[3][V4_SUB_N];
static float s_psd[V4_HALF_N + 1U];
static float s_logp[V4_HALF_N + 1U];
static float s_tmp[MX8_WIN_LEN];
/* Boot-precomputed LUTs: zero cosf/sinf calls inside mx8_classify() */
static float s_hann[MX8_WIN_LEN];
static float s_w128_r[V4_SUB_N / 2U];
static float s_w128_i[V4_SUB_N / 2U];
static float s_tw1_r[V4_HALF_N + 1U];
static float s_tw1_i[V4_HALF_N + 1U];
static float s_tw2_r[V4_HALF_N + 1U];
static float s_tw2_i[V4_HALF_N + 1U];
static float s_inv_logn;
static uint8_t s_lut_ready = 0U;

/* Cortex-M4F DWT cycle counter */
#define CYCCNT (*(volatile uint32_t *)0xE0001004UL)

static void ensure_luts(void)
{
    if (s_lut_ready) return;
    for (uint32_t i = 0U; i < MX8_WIN_LEN; ++i) {
        s_hann[i] = 0.5f * (1.0f - cosf(TWO_PI * (float)i / (float)(MX8_WIN_LEN - 1U)));
    }
    for (uint32_t k = 0U; k < (V4_SUB_N / 2U); ++k) {
        float ang = -TWO_PI * (float)k / (float)V4_SUB_N;
        s_w128_r[k] = cosf(ang);
        s_w128_i[k] = sinf(ang);
    }
    for (uint32_t k = 0U; k <= V4_HALF_N; ++k) {
        float a1 = -TWO_PI * (float)k / (float)V4_FFT_N;
        float c1 = cosf(a1), sn1 = sinf(a1);
        s_tw1_r[k] = c1;
        s_tw1_i[k] = sn1;
        s_tw2_r[k] = c1 * c1 - sn1 * sn1;
        s_tw2_i[k] = 2.0f * c1 * sn1;
    }
    s_inv_logn = 1.0f / logf((float)(V4_HALF_N + 1U));
    s_lut_ready = 1U;
}

static void fft_128(float *re, float *im)
{
    for (uint32_t i = 1U, j = 0U; i < V4_SUB_N; ++i) {
        uint32_t bit = V4_SUB_N >> 1U;
        for (; j & bit; bit >>= 1U) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2U; len <= V4_SUB_N; len <<= 1U) {
        uint32_t half = len >> 1U;
        uint32_t step = V4_SUB_N / len;
        for (uint32_t i = 0U; i < V4_SUB_N; i += len) {
            uint32_t tw_idx = 0U;
            for (uint32_t k = 0U; k < half; ++k) {
                float wr = s_w128_r[tw_idx], wi = s_w128_i[tw_idx];
                uint32_t u = i + k, v = u + half;
                float tr = re[v] * wr - im[v] * wi;
                float ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr; im[v] = im[u] - ti;
                re[u] += tr;        im[u] += ti;
                tw_idx += step;
            }
        }
    }
}

/* Exact 384-pt real FFT via mixed-radix 3 x 128 Cooley-Tukey (matches np.fft.rfft(384) exactly).
 * Uses precomputed twiddle LUTs (zero trig calls per frame). */
static void rfft_384_psd(const float *x_win, float *out_psd)
{
    for (uint32_t m = 0U; m < V4_SUB_N; ++m) {
        s_sr[0][m] = x_win[3U * m];      s_si[0][m] = 0.0f;
        s_sr[1][m] = x_win[3U * m + 1U]; s_si[1][m] = 0.0f;
        s_sr[2][m] = x_win[3U * m + 2U]; s_si[2][m] = 0.0f;
    }
    fft_128(s_sr[0], s_si[0]);
    fft_128(s_sr[1], s_si[1]);
    fft_128(s_sr[2], s_si[2]);

    for (uint32_t k = 0U; k <= V4_HALF_N; ++k) {
        uint32_t m = k & (V4_SUB_N - 1U);   /* k mod 128 */
        float c1 = s_tw1_r[k], sn1 = s_tw1_i[k];
        float c2 = s_tw2_r[k], sn2 = s_tw2_i[k];

        float r1 = s_sr[1][m] * c1 - s_si[1][m] * sn1;
        float i1 = s_sr[1][m] * sn1 + s_si[1][m] * c1;
        float r2 = s_sr[2][m] * c2 - s_si[2][m] * sn2;
        float i2 = s_sr[2][m] * sn2 + s_si[2][m] * c2;

        float re = s_sr[0][m] + r1 + r2;
        float im = s_si[0][m] + i1 + i2;
        out_psd[k] = re * re + im * im;
    }
}

static float quickselect_k(float *a, uint32_t n, uint32_t k)
{
    uint32_t lo = 0U, hi = n - 1U;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1U);
        float pivot = a[mid];
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                float t = a[i]; a[i] = a[j]; a[j] = t;
                i++;
                if (j == 0U) break;
                j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return a[k];
    }
    return a[k];
}

static float median_abs(const float *v, uint32_t n)
{
    if (n == 0U) return 0.0f;
    for (uint32_t i = 0U; i < n; ++i) s_tmp[i] = fabsf(v[i]);
    uint32_t half = n >> 1U;
    float hi_v = quickselect_k(s_tmp, n, half);
    if (n & 1U) return hi_v;
    float lo_v = s_tmp[0];
    for (uint32_t i = 1U; i < half; ++i) {
        if (s_tmp[i] > lo_v) lo_v = s_tmp[i];
    }
    return 0.5f * (lo_v + hi_v);
}

static void db4_dwt_step(const float *in, uint32_t n, float *a, float *d)
{
    uint32_t nh = n >> 1U;
    for (uint32_t k = 0U; k < nh; ++k) {
        float sa = 0.0f, sd = 0.0f;
        uint32_t i = 2U * k;
        for (uint32_t j = 0U; j < 8U; ++j) {
            float xv = in[i % n];
            sa += DB4_LO[j] * xv;
            sd += DB4_HI[j] * xv;
            i++;
        }
        a[k] = sa;
        d[k] = sd;
    }
}

static void extract_features_40(const int16_t *win, float out_f[V4_N_FEAT])
{
    /* 1. Per-window z-score + clip [-8, 8] */
    float mu = 0.0f, var = 0.0f;
    for (uint32_t i = 0U; i < MX8_WIN_LEN; ++i) mu += (float)win[i];
    mu /= (float)MX8_WIN_LEN;
    for (uint32_t i = 0U; i < MX8_WIN_LEN; ++i) { float d = (float)win[i] - mu; var += d * d; }
    float inv_sd = 1.0f / (sqrtf(var / (float)MX8_WIN_LEN) + 1e-6f);
    for (uint32_t i = 0U; i < MX8_WIN_LEN; ++i) {
        float z = ((float)win[i] - mu) * inv_sd;
        if (z > 8.0f) z = 8.0f;
        if (z < -8.0f) z = -8.0f;
        s_x[i] = z;
    }

    /* 2. Hann-windowed exact 384-pt real FFT (3 x 128 mixed-radix, precomputed LUTs) -> PSD */
    ensure_luts();
    for (uint32_t i = 0U; i < MX8_WIN_LEN; ++i) {
        s_tmp[i] = s_x[i] * s_hann[i];
    }
    rfft_384_psd(s_tmp, s_psd);

    float tot_p = 1e-12f, log_sum = 0.0f;
    for (uint32_t k = 0U; k <= V4_HALF_N; ++k) {
        float p = s_psd[k];
        float lp = logf(p + 1e-12f);
        s_logp[k] = lp;
        tot_p += p;
        log_sum += lp;
    }

    /* 13 FFT log band ratios (exact df = 128/384 = 1/3 Hz -> contiguous bin index slices) */
    static const uint16_t k_lo[13] = { 0U, 2U, 3U, 6U, 12U, 24U, 45U, 66U,  96U, 132U, 146U, 156U, 168U };
    static const uint16_t k_hi[13] = { 2U, 3U, 6U, 12U, 24U, 45U, 66U, 96U, 132U, 144U, 155U, 168U, 192U };
    const float inv_tot = 1.0f / tot_p;
    float bp[13];
    for (uint32_t b = 0U; b < 13U; ++b) {
        float acc = 0.0f;
        for (uint16_t k = k_lo[b]; k < k_hi[b]; ++k) acc += s_psd[k];
        bp[b] = acc * inv_tot;
        out_f[b] = log10f(bp[b] + 1e-7f);
    }

    /* 5 domain ratios */
    float qrs = bp[4] + bp[5] + 1e-6f;
    float bw_t = bp[0] + bp[1], ma_t = bp[1] + bp[2], emg_t = bp[7] + bp[8] + bp[12];
    float pli_p = bp[10], pli_nb = 0.5f * (bp[9] + bp[11]) + 1e-7f;
    out_f[13] = log10f((bw_t + 1e-7f) / qrs);
    out_f[14] = log10f((ma_t + 1e-7f) / qrs);
    out_f[15] = log10f((emg_t + 1e-7f) / qrs);
    out_f[16] = log10f((pli_p + 1e-7f) / pli_nb);
    out_f[17] = log10f(pli_p + 1e-7f);

    /* 4 spectral shape features (single pass + identity for entropy -> zero extra logf calls) */
    float cent_num = 0.0f, p2f_sum = 0.0f, plog_sum = 0.0f;
    const float df_hz = V4_FS / (float)V4_FFT_N;
    for (uint32_t k = 0U; k <= V4_HALF_N; ++k) {
        float p = s_psd[k];
        float f = (float)k * df_hz;
        cent_num += p * f;
        p2f_sum  += p * f * f;
        plog_sum += p * s_logp[k];
    }
    float cent = cent_num * inv_tot;
    float bw_s = p2f_sum * inv_tot - cent * cent;
    if (bw_s < 0.0f) bw_s = 0.0f;
    float ent = logf(tot_p) - plog_sum * inv_tot;
    float mean_p = tot_p / (float)(V4_HALF_N + 1U);
    float flat = expf(log_sum / (float)(V4_HALF_N + 1U)) / (mean_p + 1e-12f);
    out_f[18] = cent / 32.0f;
    out_f[19] = sqrtf(bw_s + 1e-8f) / 20.0f;
    out_f[20] = ent * s_inv_logn;
    out_f[21] = log10f(flat + 1e-7f);

    /* 6 robust time-domain derivative / drift / kurtosis stats */
    static float dx[MX8_WIN_LEN], d2x[MX8_WIN_LEN];
    uint32_t zcr_x = 0U, zcr_dx = 0U;
    float kurt = 0.0f;
    for (uint32_t i = 0U; i < MX8_WIN_LEN; ++i) {
        float v2 = s_x[i] * s_x[i];
        kurt += v2 * v2;
        if (i > 0U) {
            dx[i - 1U] = s_x[i] - s_x[i - 1U];
            if ((s_x[i] >= 0.0f) != (s_x[i - 1U] >= 0.0f)) zcr_x++;
        }
    }
    for (uint32_t i = 0U; i < MX8_WIN_LEN - 2U; ++i) {
        d2x[i] = dx[i + 1U] - dx[i];
        if ((dx[i + 1U] >= 0.0f) != (dx[i] >= 0.0f)) zcr_dx++;
    }
    float mad_dx  = median_abs(dx, MX8_WIN_LEN - 1U) / 0.6745f;
    float mad_d2x = median_abs(d2x, MX8_WIN_LEN - 2U) / 0.6745f;
    float ma_mu = 0.0f, ma_var = 0.0f;
    uint32_t nm = MX8_WIN_LEN - 64U;
    float win_sum = 0.0f;
    for (uint32_t j = 0U; j < 64U; ++j) win_sum += s_x[j];
    for (uint32_t i = 0U; i <= nm; ++i) {
        float sm = win_sum * (1.0f / 64.0f);
        dx[i] = sm;
        ma_mu += sm;
        if (i < nm) win_sum += s_x[i + 64U] - s_x[i];
    }
    ma_mu /= (float)(nm + 1U);
    for (uint32_t i = 0U; i <= nm; ++i) { float d = dx[i] - ma_mu; ma_var += d * d; }
    out_f[22] = log10f(mad_dx + 1e-6f);
    out_f[23] = log10f(mad_d2x + 1e-6f);
    out_f[24] = (float)zcr_x / (float)(MX8_WIN_LEN - 1U);
    out_f[25] = (float)zcr_dx / (float)(MX8_WIN_LEN - 2U);
    out_f[26] = log10f(sqrtf(ma_var / (float)(nm + 1U)) + 1e-6f);
    out_f[27] = log10f((kurt / (float)MX8_WIN_LEN) + 1e-6f);

    /* 6 sub-window (6 x 64) non-stationarity burst features */
    float smn[6], ssd[6], sptp[6], sdm[6];
    for (uint32_t b = 0U; b < 6U; ++b) {
        const float *p = &s_x[b * 64U];
        float m = 0.0f, mn = p[0], mx = p[0];
        for (uint32_t j = 0U; j < 64U; ++j) { m += p[j]; if (p[j] < mn) mn = p[j]; if (p[j] > mx) mx = p[j]; }
        m /= 64.0f; smn[b] = m; sptp[b] = mx - mn;
        float vv = 0.0f;
        for (uint32_t j = 0U; j < 64U; ++j) { float d = p[j] - m; vv += d * d; }
        ssd[b] = sqrtf(vv / 64.0f) + 1e-6f;
        for (uint32_t j = 0U; j < 63U; ++j) dx[j] = p[j + 1U] - p[j];
        sdm[b] = median_abs(dx, 63U) / 0.6745f;
    }
    float smn_mu = 0.0f, smn_v = 0.0f, smn_lo = smn[0], smn_hi = smn[0];
    float sdm_min = sdm[0], sdm_mu = 0.0f, sdm_v = 0.0f;
    float ssd_max = ssd[0], sptp_max = sptp[0];
    for (uint32_t b = 0U; b < 6U; ++b) {
        smn_mu += smn[b]; if (smn[b] < smn_lo) smn_lo = smn[b]; if (smn[b] > smn_hi) smn_hi = smn[b];
        if (ssd[b] > ssd_max) ssd_max = ssd[b];
        if (sptp[b] > sptp_max) sptp_max = sptp[b];
        if (sdm[b] < sdm_min) sdm_min = sdm[b];
        sdm_mu += sdm[b];
    }
    smn_mu /= 6.0f; sdm_mu /= 6.0f;
    for (uint32_t b = 0U; b < 6U; ++b) {
        float d1 = smn[b] - smn_mu; smn_v += d1 * d1;
        float d2 = sdm[b] - sdm_mu; sdm_v += d2 * d2;
    }
    float ssd_med = median_abs(ssd, 6U) + 1e-6f;
    float sptp_med = median_abs(sptp, 6U) + 1e-6f;
    out_f[28] = log10f(sqrtf(smn_v / 6.0f) + 1e-6f);
    out_f[29] = log10f((smn_hi - smn_lo) + 1e-6f);
    out_f[30] = log10f(ssd_max / ssd_med + 1e-6f);
    out_f[31] = log10f(sptp_max / sptp_med + 1e-6f);
    out_f[32] = log10f(sdm_min + 1e-6f);
    out_f[33] = log10f(sqrtf(sdm_v / 6.0f) + 1e-6f);

    /* 6 two-level db4 wavelet detail/approx ratios */
    static float a1[192], d1[192], a2[96], d2[96];
    db4_dwt_step(s_x, 384U, a1, d1);
    db4_dwt_step(a1, 192U, a2, d2);
    float d1_mad = median_abs(d1, 192U) / 0.6745f;
    float d2_mad = median_abs(d2, 96U) / 0.6745f;
    float d1_r = 0.0f, d2_r = 0.0f, a2_r = 0.0f;
    for (uint32_t i = 0U; i < 192U; ++i) d1_r += d1[i] * d1[i];
    for (uint32_t i = 0U; i < 96U; ++i)  { d2_r += d2[i] * d2[i]; a2_r += a2[i] * a2[i]; }
    d1_r = sqrtf(d1_r / 192.0f); d2_r = sqrtf(d2_r / 96.0f); a2_r = sqrtf(a2_r / 96.0f);
    out_f[34] = log10f(d1_mad + 1e-6f);
    out_f[35] = log10f(d2_mad + 1e-6f);
    out_f[36] = log10f((d1_r + 1e-6f) / (a2_r + 1e-6f));
    out_f[37] = log10f((d2_r + 1e-6f) / (a2_r + 1e-6f));
    out_f[38] = log10f((d1_r + 1e-6f) / (d1_mad + 1e-6f));
    out_f[39] = log10f((d2_r + 1e-6f) / (d2_mad + 1e-6f));
}

void as_aon_handler(void) { }
uint8_t mx8_rt_yield(void) { return 0U; }
void mx8_rt_clear_aon(void) { }

void mx8_init(void)
{
    memset(&s_last, 0, sizeof(s_last));
    *(volatile uint32_t *)0xE000EDFCUL |= (1UL << 24);
    *(volatile uint32_t *)0xE0001000UL |= 1UL;
    ensure_luts();
}

const mx8_result_t *mx8_last(void) { return &s_last; }

bool mx8_classify(const int16_t *win, uint16_t len, mx8_result_t *out)
{
    if (!win || len != MX8_WIN_LEN || !out) return false;
    uint32_t c0 = CYCCNT;
    float feat[V4_N_FEAT], h1[V4_H1], h2[V4_H2];
    extract_features_40(win, feat);

    /* Normalize features */
    for (uint32_t i = 0U; i < V4_N_FEAT; ++i) feat[i] = (feat[i] - V4_FEAT_MEAN[i]) / V4_FEAT_STD[i];

    /* FC1: 40 -> 64 + ReLU */
    for (uint32_t o = 0U; o < V4_H1; ++o) {
        float acc = V4_FC1_B[o];
        for (uint32_t i = 0U; i < V4_N_FEAT; ++i) acc += feat[i] * V4_FC1_W[i * V4_H1 + o];
        h1[o] = (acc > 0.0f) ? acc : 0.0f;
    }
    /* FC2: 64 -> 32 + ReLU */
    for (uint32_t o = 0U; o < V4_H2; ++o) {
        float acc = V4_FC2_B[o];
        for (uint32_t i = 0U; i < V4_H1; ++i) acc += h1[i] * V4_FC2_W[i * V4_H2 + o];
        h2[o] = (acc > 0.0f) ? acc : 0.0f;
    }
    /* Output: 32 -> 4 + sigmoid -> Q7 (0..128) */
    for (uint32_t o = 0U; o < V4_N_CLS; ++o) {
        float z = V4_OUT_B[o];
        for (uint32_t i = 0U; i < V4_H2; ++i) z += h2[i] * V4_OUT_W[i * V4_N_CLS + o];
        if (z > 60.0f) z = 60.0f;
        if (z < -60.0f) z = -60.0f;
        float p = 1.0f / (1.0f + expf(-z));
        int32_t q = (int32_t)(p * 128.0f + 0.5f);
        if (q < 0) q = 0;
        if (q > 128) q = 128;
        out->q7[o] = (uint8_t)q;
    }
    uint32_t c1 = CYCCNT;
    out->n = 4U;
    out->cycles = c1 - c0;
    out->y_calls = 0U;
    out->y_maxgap = 0U;
    out->gpio_before = 0U;
    out->gpio_after = 0U;
    out->count = s_last.count + 1U;
    s_last = *out;
    return true;
}

#if MX8_SELFTEST
uint32_t mx8_selftest_one(uint8_t t) { (void)t; return 0U; }
uint32_t mx8_selftest(void) { return 0U; }
#endif
