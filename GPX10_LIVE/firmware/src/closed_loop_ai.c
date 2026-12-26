/**
 * @file    closed_loop_ai.c
 * @brief   Hybrid MX8 CNN + AON 256-pt FFT + IMU Closed-Loop Feedback Controller
 *
 * Goertzel-verified spectral probes (hardware FFT proxy when running offline
 * or directly fed from GPX10 AON FFT squared-magnitude bins on target).
 */

#include <math.h>
#include <stddef.h>
#include "closed_loop_ai.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static float clamp01(float v)
{
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static float goertzel_power(
    const int16_t *x,
    uint16_t len,
    float mean_q15,
    float coeff)
{
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    for (uint16_t i = 0U; i < len; ++i) {
        float xf = ((float)x[i] - mean_q15) * (1.0f / 32768.0f);
        q0 = coeff * q1 - q2 + xf;
        q2 = q1;
        q1 = q0;
    }
    float p = q1 * q1 + q2 * q2 - q1 * q2 * coeff;
    return (p > 0.0f) ? (p / ((float)len * (float)len)) : 0.0f;
}

/* Precomputed 2*cos(2*pi*f/128) coefficients for AON FFT spectral bands */
#define COEFF_0_35HZ   1.9997049f
#define COEFF_1_15HZ   1.9968117f
#define COEFF_10_0HZ   1.7638425f
#define COEFF_32_0HZ   0.0000000f
#define COEFF_44_0HZ  -1.1111405f
#define COEFF_50_0HZ  -1.5450850f
#define COEFF_56_0HZ  -1.8477591f
#define COEFF_59_0HZ  -1.9462467f

static float s_st_mean = 0.0f;
static float s_st_var  = 0.0f;
static float s_st_bins[8] = {0};
static float s_st_q1 = 0.0f;
static float s_st_q2 = 0.0f;

static void finalize_fft_probs(float total_var, const float bins[8], ecg_noise_probs_t *out_fft_probs)
{
    if (total_var < 1e-7f) {
        out_fft_probs->p_bw = 0.0f;
        out_fft_probs->p_ma = 0.0f;
        out_fft_probs->p_emg = 0.0f;
        out_fft_probs->p_pli = 0.0f;
        return;
    }
    float p_bw  = bins[0];
    float p_ma  = bins[1];
    float p_qrs = bins[2] + 1e-9f;
    float p_pli = bins[3];
    float p_nb  = 0.5f * (bins[4] + bins[5]) + 1e-9f;
    float p_emg = bins[6] + bins[7];

    float pli_ratio = p_pli / p_nb;
    out_fft_probs->p_pli = (p_pli > 0.004f * total_var) ? clamp01((log10f(pli_ratio + 1e-6f) * 10.0f - 4.0f) / 10.0f) : 0.0f;
    out_fft_probs->p_bw  = clamp01((p_bw / total_var) * 3.2f);
    out_fft_probs->p_ma  = clamp01((p_ma / total_var) * 2.5f);
    out_fft_probs->p_emg = clamp01(((p_emg / (p_qrs + p_emg)) - 0.12f) / 0.45f);
}

static uint8_t commit_arbitration(ecg_closed_loop_ctx_t *ctx)
{
    /* Hybrid MX8 CNN (v3) + AON 256-pt FFT fusion (full FFT fallback when MX8 not loaded) */
    bool cnn_active = (ctx->cnn_probs.p_bw + ctx->cnn_probs.p_emg + ctx->cnn_probs.p_pli + ctx->cnn_probs.p_ma) > 0.001f;
    if (cnn_active) {
        ctx->fused_probs.p_bw  = 0.65f * ctx->cnn_probs.p_bw  + 0.35f * ctx->fft_probs.p_bw;
        ctx->fused_probs.p_emg = 0.70f * ctx->cnn_probs.p_emg + 0.30f * ctx->fft_probs.p_emg;
        ctx->fused_probs.p_pli = 0.50f * ctx->cnn_probs.p_pli + 0.50f * ctx->fft_probs.p_pli;
        ctx->fused_probs.p_ma  = 0.65f * ctx->cnn_probs.p_ma  + 0.35f * ctx->fft_probs.p_ma;
    } else {
        ctx->fused_probs = ctx->fft_probs;
    }

    float imu_boost = (ctx->imu_rms_mg > 35.0f) ? clamp01((ctx->imu_rms_mg - 35.0f) / 120.0f) : 0.0f;
    if (imu_boost > 0.0f) {
        ctx->fused_probs.p_ma = clamp01(ctx->fused_probs.p_ma + 0.45f * imu_boost);
    }

    uint8_t mask = 0U;
    if (ctx->fused_probs.p_bw  >= ctx->thresholds.bw)  mask |= FILTER_BIT_BW;
    if (ctx->fused_probs.p_emg >= ctx->thresholds.emg) mask |= FILTER_BIT_EMG;
    if (ctx->fused_probs.p_pli >= ctx->thresholds.pli) {
        mask |= (ctx->fb_state == FB_STATE_NOTCH_WIDENED) ? FILTER_BIT_PLI_WIDE : FILTER_BIT_PLI;
    }
    if (ctx->fused_probs.p_ma  >= ctx->thresholds.ma) {
        mask |= FILTER_BIT_MA;
        if (ctx->imu_rms_mg > 35.0f) mask |= FILTER_BIT_IMU_NLMS;
    }

    if (mask == 0U && ctx->clean_streak < 1U && ctx->active_mask != 0U) {
        ctx->clean_streak++;
        mask = ctx->active_mask;
    } else if (mask == 0U) {
        ctx->clean_streak = 2U;
    } else {
        ctx->clean_streak = 0U;
    }

    ctx->active_mask = mask;
    ctx->windows_total++;
    if (mask == 0U) {
        ctx->fb_state = FB_STATE_BYPASS_CLEAN;
        ctx->windows_bypassed++;
    } else if (mask & FILTER_BIT_IMU_NLMS) {
        ctx->fb_state = FB_STATE_IMU_NLMS_ACTIVE;
    } else if (mask & FILTER_BIT_PLI_WIDE) {
        ctx->fb_state = FB_STATE_NOTCH_WIDENED;
    } else {
        ctx->fb_state = FB_STATE_ADAPTIVE_CASCADE;
    }
    return mask;
}

void ecg_closed_loop_init(ecg_closed_loop_ctx_t *ctx)
{
    if (!ctx) return;
    ctx->thresholds.bw  = 0.30f;
    ctx->thresholds.emg = 0.28f;
    ctx->thresholds.pli = 0.30f;
    ctx->thresholds.ma  = 0.28f;

    ctx->cnn_probs.p_bw = ctx->cnn_probs.p_emg = ctx->cnn_probs.p_pli = ctx->cnn_probs.p_ma = 0.0f;
    ctx->fft_probs = ctx->cnn_probs;
    ctx->fused_probs = ctx->cnn_probs;

    ctx->imu_rms_mg = 0.0f;
    ctx->optic_raw = 0U;
    ctx->active_mask = 0U;
    ctx->fb_state = FB_STATE_BYPASS_CLEAN;
    ctx->post_pli_residual = 0.0f;
    ctx->post_bw_residual = 0.0f;
    ctx->clean_streak = 0U;
    ctx->windows_total = 0U;
    ctx->windows_bypassed = 0U;
    ctx->last_ai_us = 100U;
    ctx->last_dsp_us = 0U;
}

void ecg_closed_loop_compute_fft_probs(
    const int16_t *win_q15,
    uint16_t len,
    ecg_noise_probs_t *out_fft_probs)
{
    if (!win_q15 || !out_fft_probs || len < 32U) return;

    float mean = 0.0f;
    for (uint16_t i = 0U; i < len; ++i) mean += (float)win_q15[i];
    mean /= (float)len;

    float total_var = 0.0f;
    for (uint16_t i = 0U; i < len; ++i) {
        float d = ((float)win_q15[i] - mean) * (1.0f / 32768.0f);
        total_var += d * d;
    }
    total_var /= (float)len;
    if (total_var < 1e-7f) {
        out_fft_probs->p_bw = 0.0f;
        out_fft_probs->p_ma = 0.0f;
        out_fft_probs->p_emg = 0.0f;
        out_fft_probs->p_pli = 0.0f;
        return;
    }

    float bins[8];
    bins[0] = goertzel_power(win_q15, len, mean, COEFF_0_35HZ);
    bins[1] = goertzel_power(win_q15, len, mean, COEFF_1_15HZ);
    bins[2] = goertzel_power(win_q15, len, mean, COEFF_10_0HZ);
    bins[3] = goertzel_power(win_q15, len, mean, COEFF_50_0HZ);
    bins[4] = goertzel_power(win_q15, len, mean, COEFF_44_0HZ);
    bins[5] = goertzel_power(win_q15, len, mean, COEFF_56_0HZ);
    bins[6] = goertzel_power(win_q15, len, mean, COEFF_32_0HZ);
    bins[7] = goertzel_power(win_q15, len, mean, COEFF_59_0HZ);
    finalize_fft_probs(total_var, bins, out_fft_probs);
}

uint8_t ecg_closed_loop_arbitrate(
    ecg_closed_loop_ctx_t *ctx,
    const int16_t *win_q15,
    uint16_t len)
{
    if (!ctx || !win_q15) return 0U;
    ecg_closed_loop_compute_fft_probs(win_q15, len, &ctx->fft_probs);
    return commit_arbitration(ctx);
}

bool ecg_closed_loop_arbitrate_step(
    ecg_closed_loop_ctx_t *ctx,
    const int16_t *win_q15,
    uint16_t len,
    uint8_t stage)
{
    static const float coeffs[8] = {
        COEFF_0_35HZ, COEFF_1_15HZ, COEFF_10_0HZ, COEFF_50_0HZ,
        COEFF_44_0HZ, COEFF_56_0HZ, COEFF_32_0HZ, COEFF_59_0HZ
    };
    if (!ctx || !win_q15 || len < 32U) return false;
    if (stage == 0U) {
        float mean = 0.0f;
        for (uint16_t i = 0U; i < len; ++i) mean += (float)win_q15[i];
        mean /= (float)len;
        float var = 0.0f;
        for (uint16_t i = 0U; i < len; ++i) {
            float d = ((float)win_q15[i] - mean) * (1.0f / 32768.0f);
            var += d * d;
        }
        s_st_mean = mean;
        s_st_var  = var / (float)len;
        return false;
    }
    if (stage >= 1U && stage <= 16U) {
        uint8_t b = (uint8_t)((stage - 1U) >> 1U);
        bool second_half = ((stage - 1U) & 1U) != 0U;
        if (s_st_var < 1e-7f) {
            s_st_bins[b] = 0.0f;
        } else {
            uint16_t mid = (uint16_t)(len >> 1U);
            uint16_t i0 = second_half ? mid : 0U;
            uint16_t i1 = second_half ? len : mid;
            float coeff = coeffs[b];
            float q1 = second_half ? s_st_q1 : 0.0f;
            float q2 = second_half ? s_st_q2 : 0.0f;
            for (uint16_t i = i0; i < i1; ++i) {
                float xf = ((float)win_q15[i] - s_st_mean) * (1.0f / 32768.0f);
                float q0 = coeff * q1 - q2 + xf;
                q2 = q1;
                q1 = q0;
            }
            if (!second_half) {
                s_st_q1 = q1;
                s_st_q2 = q2;
            } else {
                float p = q1 * q1 + q2 * q2 - q1 * q2 * coeff;
                s_st_bins[b] = (p > 0.0f) ? (p / ((float)len * (float)len)) : 0.0f;
            }
        }
        if (stage < 16U) return false;
        finalize_fft_probs(s_st_var, s_st_bins, &ctx->fft_probs);
        (void)commit_arbitration(ctx);
        return true;
    }
    return false;
}

void ecg_closed_loop_post_check(
    ecg_closed_loop_ctx_t *ctx,
    const int16_t *filtered_q15,
    uint16_t len)
{
    if (!ctx || !filtered_q15 || len < 32U) return;

    float mean = 0.0f;
    for (uint16_t i = 0U; i < len; ++i) mean += (float)filtered_q15[i];
    mean /= (float)len;

    float post_pli = goertzel_power(filtered_q15, len, mean, COEFF_50_0HZ);
    float post_nb  = 0.5f * (
        goertzel_power(filtered_q15, len, mean, COEFF_44_0HZ) +
        goertzel_power(filtered_q15, len, mean, COEFF_56_0HZ)
    ) + 1e-9f;
    float post_bw  = goertzel_power(filtered_q15, len, mean, COEFF_0_35HZ);

    ctx->post_pli_residual = post_pli / post_nb;
    ctx->post_bw_residual  = post_bw;

    /* Closed-loop self-tuning: if >4x neighbor PLI remains after notch, widen notch next hop */
    if ((ctx->active_mask & (FILTER_BIT_PLI | FILTER_BIT_PLI_WIDE)) && ctx->post_pli_residual > 4.0f) {
        ctx->fb_state = FB_STATE_NOTCH_WIDENED;
    } else if (ctx->fb_state == FB_STATE_NOTCH_WIDENED && ctx->post_pli_residual < 1.8f) {
        ctx->fb_state = FB_STATE_ADAPTIVE_CASCADE;
    }
}
