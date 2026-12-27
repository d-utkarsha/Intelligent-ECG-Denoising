/**
 * @file    dsp_biquad_q15.c
 * @brief   Low-power fixed-point ECG filter bank for ARM Cortex-M4F (GPX10PRO)
 */

#include <string.h>
#include "dsp_biquad_q15.h"

/* Exact Q2.14 coefficients matching FPGA_LIVE Verilog RTL */
static const q15_biquad_coeff_t COEFF_HPF_BW[2] = {
    { (int16_t)0x3DFB, (int16_t)0x840A, (int16_t)0x3DFB, (int16_t)0x82E0, (int16_t)0x3D2A },
    { (int16_t)0x4000, (int16_t)0x8000, (int16_t)0x4000, (int16_t)0x813B, (int16_t)0x3ECF }
};

/* 50 Hz Notch Q=35 @ 128 Hz */
static const q15_biquad_coeff_t COEFF_NOTCH_Q35 = {
    (int16_t)0x3DD5, (int16_t)0x5F98, (int16_t)0x3DD5, (int16_t)0x5F98, (int16_t)0x3BAA
};

/* Closed-loop wide 50 Hz Notch Q=18 @ 128 Hz (drift/harmonic guard) */
static const q15_biquad_coeff_t COEFF_NOTCH_Q18 = {
    (int16_t)0x3BE9, (int16_t)0x5C9F, (int16_t)0x3BE9, (int16_t)0x5C9F, (int16_t)0x37D2
};

/* 1.0 Hz 4th-order Butterworth HPF @ 128 Hz */
static const q15_biquad_coeff_t COEFF_HPF_MA[2] = {
    { (int16_t)0x3C06, (int16_t)0x87F4, (int16_t)0x3C06, (int16_t)0x85B3, (int16_t)0x3A73 },
    { (int16_t)0x4000, (int16_t)0x8000, (int16_t)0x4000, (int16_t)0x8283, (int16_t)0x3DA4 }
};

static inline int16_t sat_q15(int32_t v)
{
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

static inline int32_t mul_q14_round(int32_t coeff_q14, int32_t x_q15)
{
    int64_t p = (int64_t)coeff_q14 * (int64_t)x_q15;
    return (int32_t)((p >= 0) ? ((p + 8192) >> 14) : -((-p + 8192) >> 14));
}

void ecg_filter_bank_reset(ecg_filter_bank_state_t *st)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

int16_t ecg_biquad_df2t_step(
    const q15_biquad_coeff_t *c,
    q15_biquad_state_t *s,
    int16_t x_q15)
{
    int32_t y_pre = mul_q14_round(c->b0, x_q15) + s->w1;
    int16_t y = sat_q15(y_pre);
    s->w1 = mul_q14_round(c->b1, x_q15) - mul_q14_round(c->a1, y) + s->w2;
    s->w2 = mul_q14_round(c->b2, x_q15) - mul_q14_round(c->a2, y);
    return y;
}

/*
 * Fast integer lifting-style 2-level Haar/Biorthogonal wavelet shrinkage
 * applied ONLY to non-QRS regions so R/Q/S peaks suffer zero rounding blunting.
 */
void ecg_emg_qrs_gated_dwt_q15(int16_t *buf_q15, uint16_t len)
{
    if (!buf_q15 || len < 16U) return;

    /* 1. Lightweight slope/energy QRS mask detection */
    int32_t max_slope = 0;
    for (uint16_t i = 1U; i < len; ++i) {
        int32_t d = (int32_t)buf_q15[i] - (int32_t)buf_q15[i - 1U];
        if (d < 0) d = -d;
        if (d > max_slope) max_slope = d;
    }
    int32_t qrs_slope_thr = (max_slope * 45) / 100;
    int32_t soft_thr = (max_slope * 8) / 100;
    if (soft_thr < 24) soft_thr = 24;

    /* Preserve +/- 10 samples (~78 ms) around detected QRS slope bursts */
    uint8_t qrs_mask[ECG_WINDOW_SAMPLES];
    uint16_t proc_len = (len > ECG_WINDOW_SAMPLES) ? ECG_WINDOW_SAMPLES : len;
    memset(qrs_mask, 0, proc_len);

    for (uint16_t i = 1U; i < proc_len; ++i) {
        int32_t d = (int32_t)buf_q15[i] - (int32_t)buf_q15[i - 1U];
        if (d < 0) d = -d;
        if (d >= qrs_slope_thr) {
            uint16_t s = (i > 10U) ? (uint16_t)(i - 10U) : 0U;
            uint16_t e = (uint16_t)((i + 10U < proc_len) ? (i + 10U) : (proc_len - 1U));
            for (uint16_t k = s; k <= e; ++k) qrs_mask[k] = 1U;
        }
    }

    /* 2. In-place 2-level integer Haar detail soft-thresholding on non-QRS pairs */
    for (uint16_t lvl = 0U; lvl < 2U; ++lvl) {
        uint16_t step = (lvl == 0U) ? 1U : 2U;
        int32_t lvl_thr = (lvl == 0U) ? soft_thr : ((soft_thr * 3) >> 1);
        for (uint16_t i = 0U; (uint16_t)(i + step) < proc_len; i += (uint16_t)(step << 1U)) {
            if (qrs_mask[i] || qrs_mask[i + step]) continue;
            int32_t a = buf_q15[i];
            int32_t b = buf_q15[i + step];
            int32_t approx = (a + b) >> 1;
            int32_t detail = (a - b) >> 1;

            if (detail > lvl_thr) {
                detail -= lvl_thr;
            } else if (detail < -lvl_thr) {
                detail += lvl_thr;
            } else {
                detail = 0;
            }
            buf_q15[i]        = sat_q15(approx + detail);
            buf_q15[i + step] = sat_q15(approx - detail);
        }
    }
}

static void run_sos_zerophase_q15(
    const q15_biquad_coeff_t *secs,
    uint8_t n_sec,
    int16_t *buf,
    uint16_t len)
{
    if (!secs || !buf || len < 4U) return;
    /* Forward + reverse pass per SOS with boundary warm-up for zero phase lag */
    for (uint8_t s = 0U; s < n_sec; ++s) {
        q15_biquad_state_t st_fwd = {0, 0};
        /* Warm forward state using reflected first 8 samples */
        uint16_t warm = (len > 12U) ? 12U : len;
        for (uint16_t k = warm; k > 0U; --k) {
            int16_t r_val = sat_q15(2 * (int32_t)buf[0] - (int32_t)buf[k - 1U]);
            (void)ecg_biquad_df2t_step(&secs[s], &st_fwd, r_val);
        }
        for (uint16_t i = 0U; i < len; ++i) {
            buf[i] = ecg_biquad_df2t_step(&secs[s], &st_fwd, buf[i]);
        }

        q15_biquad_state_t st_rev = {0, 0};
        for (uint16_t k = 0U; k < warm; ++k) {
            int16_t r_val = sat_q15(2 * (int32_t)buf[len - 1U] - (int32_t)buf[len - 1U - k]);
            (void)ecg_biquad_df2t_step(&secs[s], &st_rev, r_val);
        }
        for (int32_t i = (int32_t)len - 1; i >= 0; --i) {
            buf[i] = ecg_biquad_df2t_step(&secs[s], &st_rev, buf[i]);
        }
    }
}

void ecg_filter_bank_process_zerophase(
    const int16_t *in_q15,
    int16_t *out_q15,
    uint16_t len,
    uint8_t active_mask,
    const int16_t *imu_ref_q15)
{
    if (!in_q15 || !out_q15 || len == 0U) return;
    memcpy(out_q15, in_q15, (size_t)len * sizeof(int16_t));
    if (active_mask == 0U) return;

    if (active_mask & FILTER_BIT_BW) {
        run_sos_zerophase_q15(COEFF_HPF_BW, 2U, out_q15, len);
    }
    if (active_mask & FILTER_BIT_PLI_WIDE) {
        run_sos_zerophase_q15(&COEFF_NOTCH_Q18, 1U, out_q15, len);
    } else if (active_mask & FILTER_BIT_PLI) {
        run_sos_zerophase_q15(&COEFF_NOTCH_Q35, 1U, out_q15, len);
    }
    if (active_mask & FILTER_BIT_MA) {
        run_sos_zerophase_q15(COEFF_HPF_MA, 2U, out_q15, len);
    }
    if ((active_mask & FILTER_BIT_IMU_NLMS) && (imu_ref_q15 != NULL)) {
        int32_t w0 = 0;
        for (uint16_t i = 0U; i < len; ++i) {
            int32_t r = imu_ref_q15[i];
            int32_t est = (int32_t)(((int64_t)w0 * r) >> 15);
            int32_t err = (int32_t)out_q15[i] - est;
            int32_t norm = (int32_t)(((int64_t)r * r) >> 15) + 1024;
            w0 += (int32_t)((((int64_t)err * r) / norm) >> 3);
            if (w0 > 32767) w0 = 32767;
            if (w0 < -32768) w0 = -32768;
            out_q15[i] = sat_q15(err);
        }
    }
    if (active_mask & FILTER_BIT_EMG) {
        ecg_emg_qrs_gated_dwt_q15(out_q15, len);
    }
}

void ecg_filter_bank_process_block(
    ecg_filter_bank_state_t *st,
    const int16_t *in_q15,
    int16_t *out_q15,
    uint16_t len,
    uint8_t active_mask,
    const int16_t *imu_ref_q15)
{
    if (!st || !in_q15 || !out_q15) return;

    /* Clean ECG Bypass: direct memcpy -> 0 filter arithmetic cycles! */
    if (active_mask == 0U) {
        memcpy(out_q15, in_q15, (size_t)len * sizeof(int16_t));
        return;
    }

    for (uint16_t i = 0U; i < len; ++i) {
        int16_t x = in_q15[i];

        if (active_mask & FILTER_BIT_BW) {
            x = ecg_biquad_df2t_step(&COEFF_HPF_BW[0], &st->hpf_bw[0], x);
            x = ecg_biquad_df2t_step(&COEFF_HPF_BW[1], &st->hpf_bw[1], x);
        }

        if (active_mask & FILTER_BIT_PLI_WIDE) {
            x = ecg_biquad_df2t_step(&COEFF_NOTCH_Q18, &st->notch_pli_wide, x);
        } else if (active_mask & FILTER_BIT_PLI) {
            x = ecg_biquad_df2t_step(&COEFF_NOTCH_Q35, &st->notch_pli, x);
        }

        if (active_mask & FILTER_BIT_MA) {
            x = ecg_biquad_df2t_step(&COEFF_HPF_MA[0], &st->hpf_ma[0], x);
            x = ecg_biquad_df2t_step(&COEFF_HPF_MA[1], &st->hpf_ma[1], x);
        }

        /* Optional IMU-coupled 1-tap adaptive NLMS cancellation when motion active */
        if ((active_mask & FILTER_BIT_IMU_NLMS) && (imu_ref_q15 != NULL)) {
            int32_t r = imu_ref_q15[i];
            int32_t est = (int32_t)(((int64_t)st->nlms_w[0] * r) >> 15);
            int32_t err = (int32_t)x - est;
            int32_t norm = (int32_t)(((int64_t)r * r) >> 15) + 1024;
            int32_t step = (int32_t)((((int64_t)err * r) / norm) >> 3); /* mu ~ 0.125 */
            st->nlms_w[0] += step;
            if (st->nlms_w[0] > 32767) st->nlms_w[0] = 32767;
            if (st->nlms_w[0] < -32768) st->nlms_w[0] = -32768;
            x = sat_q15(err);
        }

        out_q15[i] = x;
    }

    if (active_mask & FILTER_BIT_EMG) {
        ecg_emg_qrs_gated_dwt_q15(out_q15, len);
    }
}
