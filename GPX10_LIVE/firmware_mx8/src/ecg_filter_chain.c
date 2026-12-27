/**
 * @file    ecg_filter_chain.c
 * @brief   [firmware_mx8] AI-gated float32 DF2T ECG filter cascade (see ecg_filter_chain.h).
 */
#include <string.h>
#include "ecg_filter_chain.h"
#include "ecg_chain_coeffs.h"
#include "gpx10_ecg_config.h"

#define XFADE_K  (1.0f / 32.0f)    /* crossfade time constant: 32 samples = 0.25 s */
#define DC_R     0.997546f         /* 1st-order DC blocker pole: fc = 0.05 Hz at 128 Hz */

static inline float bq_step(const float c[5], ecg_bq_state_t *s, float x)
{
    float y = c[0] * x + s->z1;
    s->z1 = c[1] * x - c[3] * y + s->z2;
    s->z2 = c[2] * x - c[4] * y;
    return y;
}

static float cascade(const float (*c)[5], uint32_t n, ecg_bq_state_t *s, float x)
{
    for (uint32_t i = 0U; i < n; ++i) x = bq_step(c[i], &s[i], x);
    return x;
}

void ecg_chain_reset(ecg_chain_t *c)
{
    memset(c, 0, sizeof(*c));
}

void ecg_chain_prime(ecg_chain_t *c, float x0)
{
    /* DC blocker sits at x0 with zero output; everything after it sees ~0, so zero state is steady state */
    float g_bw = c->g_bw, g_ma = c->g_ma, g_pli = c->g_pli, g_wide = c->g_wide, g_emg = c->g_emg, w = c->nlms_w;
    memset(c, 0, sizeof(*c));
    c->g_bw = g_bw; c->g_ma = g_ma; c->g_pli = g_pli; c->g_wide = g_wide; c->g_emg = g_emg; c->nlms_w = w;
    c->dc_x1 = x0;
    ecg_wavelet_reset(&c->emg_wl);
    c->primed = 1U;
}

static inline float xfade(float *g, uint8_t on, float a, float b)
{
    *g += XFADE_K * ((on ? 1.0f : 0.0f) - *g);
    return a + *g * (b - a);
}

int16_t ecg_chain_step(ecg_chain_t *c, int16_t x_q15, uint8_t mask, int16_t imu_ref_q15)
{
    float x = (float)x_q15;
    if (!c->primed) ecg_chain_prime(c, x);

    /* 0. ADC offset removal (always) */
    float y = x - c->dc_x1 + DC_R * c->dc_y1;
    c->dc_x1 = x; c->dc_y1 = y;

    /* 1. baseline: BW -> 0.5 Hz HPF, MOTION -> 0.67 Hz 2nd-order HPF (wins over BW) */
    {
        float h_bw = cascade(ECG_HP_BASE, ECG_HP_BASE_NSEC, c->hp_bw, y);
        float h_ma = cascade(ECG_HP_ALT,  ECG_HP_ALT_NSEC,  c->hp_ma, y);
        float t = xfade(&c->g_bw, (mask & (FILTER_BIT_BW | FILTER_BIT_MA)) != 0U, y, h_bw);
        y = xfade(&c->g_ma, (mask & FILTER_BIT_MA) != 0U, t, h_ma);
    }

    /* 1b. MOTION with the IMU seeing movement: 1-tap NLMS against the accelerometer */
    if ((mask & FILTER_BIT_IMU_NLMS) != 0U) {
        float r = (float)imu_ref_q15;
        float e = y - c->nlms_w * r;
        c->nlms_w += 0.125f * e * r / (r * r + 1024.0f);
        y = e;
    }

    /* 2. mains: PLI -> 50 Hz notch Q12; closed-loop widened -> Q4 */
    {
        float n_q12 = cascade(ECG_NOTCH_BASE, ECG_NOTCH_BASE_NSEC, c->n_pli, y);
        float n_q4  = cascade(ECG_NOTCH_ALT,  ECG_NOTCH_ALT_NSEC,  c->n_wide, y);
        float t = xfade(&c->g_pli, (mask & (FILTER_BIT_PLI | FILTER_BIT_PLI_WIDE)) != 0U, y, n_q12);
        y = xfade(&c->g_wide, (mask & FILTER_BIT_PLI_WIDE) != 0U, t, n_q4);
    }

    /* 3. muscle: EMG -> streaming db6 wavelet denoiser. Both paths are delayed by ECG_WAVELET_DELAY,
     *    so the crossfade never shifts the signal in time. */
    {
        float byp;
        float den = ecg_wavelet_step(&c->emg_wl, y, &byp);
        y = xfade(&c->g_emg, (mask & FILTER_BIT_EMG) != 0U, byp, den);
    }

    if (y > 32767.0f) return 32767;
    if (y < -32768.0f) return -32768;
    return (int16_t)(y >= 0.0f ? y + 0.5f : y - 0.5f);
}
