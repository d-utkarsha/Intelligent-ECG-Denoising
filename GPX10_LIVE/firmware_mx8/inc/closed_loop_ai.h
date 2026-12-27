/**
 * @file    closed_loop_ai.h
 * @brief   Hybrid MX8 CNN + AON 256-pt FFT + IMU Closed-Loop Feedback Controller
 *
 * Implements:
 *   1. Fused inference: MX8 1D-CNN (v3) + AON hardware FFT + IMU motion RMS
 *   2. Closed-loop post-filter residual check (detects residual 50 Hz drift & MA)
 *   3. Adaptive filter reconfiguration + clean-window clock/compute gating
 */

#ifndef CLOSED_LOOP_AI_H
#define CLOSED_LOOP_AI_H

#include <stdint.h>
#include <stdbool.h>
#include "gpx10_ecg_config.h"

typedef enum {
    FB_STATE_BYPASS_CLEAN = 0,   /* Zero filtering overhead; ARM_SLEEP maximized */
    FB_STATE_ADAPTIVE_CASCADE,   /* Normal AI-selected Q1.15 filter cascade */
    FB_STATE_NOTCH_WIDENED,      /* Residual 50 Hz drift -> Q=18 wide notch engaged */
    FB_STATE_IMU_NLMS_ACTIVE     /* Physical IMU spike -> HPF 1.0 Hz + IMU NLMS active */
} ecg_feedback_state_t;

typedef struct {
    float p_bw;
    float p_emg;
    float p_pli;
    float p_ma;
} ecg_noise_probs_t;

typedef struct {
    float bw;
    float emg;
    float pli;
    float ma;
} ecg_thresholds_t;

typedef struct {
    /* Inputs to arbiter */
    ecg_noise_probs_t cnn_probs;       /* From MX8 AON AI Core (v3) */
    uint8_t           cnn_valid;       /* [firmware_mx8] 1 once the MX8 model has run */
    ecg_noise_probs_t fft_probs;       /* From GPX10 AON 256-pt HW FFT */
    float             imu_rms_mg;      /* From U11 MC3419 / U14 LSM6DSO32XTR */
    uint16_t          optic_raw;       /* Optional U154 ADPD2211 reading */

    /* Fused decision */
    ecg_noise_probs_t fused_probs;
    ecg_thresholds_t  thresholds;
    uint8_t           active_mask;     /* Bitmask of FILTER_BIT_* */
    ecg_feedback_state_t fb_state;

    /* Closed-loop residual telemetry */
    float             post_pli_residual;
    float             post_bw_residual;
    uint8_t           clean_streak;
    uint32_t          windows_total;
    uint32_t          windows_bypassed;
    uint32_t          last_ai_us;
    uint32_t          last_dsp_us;
    /* [rt] AI thresholds: manual (set from the dashboard) or adaptive (learned from past outputs) */
    uint8_t           thr_auto;        /* 1: adaptive thresholds */
    ecg_thresholds_t  thr_manual;      /* manual values / adaptive floor */
    ecg_thresholds_t  thr_eff;         /* thresholds actually applied */
    ecg_noise_probs_t p_floor;         /* adaptive: per-class running median of recent outputs */
    ecg_noise_probs_t p_dev;           /* adaptive: per-class mean absolute deviation from it */
    uint8_t           at_n;            /* adaptive: decisions seen (learning phase) */
    uint8_t           on_cnt[4];       /* adaptive: consecutive decisions above / below */
    uint8_t           cnn_mask;        /* mask from the latest CNN decision (BW/EMG/PLI/MA bits) */
} ecg_closed_loop_ctx_t;

/* [rt] call once per new MX8 result (cnn_probs updated) */
void ecg_closed_loop_commit_now(ecg_closed_loop_ctx_t *ctx);   /* [sync] */
void ecg_closed_loop_on_cnn(ecg_closed_loop_ctx_t *ctx);

void ecg_closed_loop_init(ecg_closed_loop_ctx_t *ctx);

void ecg_closed_loop_compute_fft_probs(
    const int16_t *win_q15,
    uint16_t len,
    ecg_noise_probs_t *out_fft_probs
);

uint8_t ecg_closed_loop_arbitrate(
    ecg_closed_loop_ctx_t *ctx,
    const int16_t *win_q15,
    uint16_t len
);

/* Run 1 half-bin slice per 128 Hz tick (stage 0..16, < 2 ms/tick) -> 0 missed ticks */
bool ecg_closed_loop_arbitrate_step(
    ecg_closed_loop_ctx_t *ctx,
    const int16_t *win_q15,
    uint16_t len,
    uint8_t stage
);

void ecg_closed_loop_post_check(
    ecg_closed_loop_ctx_t *ctx,
    const int16_t *filtered_q15,
    uint16_t len
);

#endif /* CLOSED_LOOP_AI_H */
