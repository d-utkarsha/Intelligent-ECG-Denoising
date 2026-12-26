/**
 * @file    dsp_biquad_q15.h
 * @brief   Fixed-point Q1.15 x Q2.14 DF2T biquads, QRS-gated DWT, & IMU NLMS
 *
 * Matches FPGA_LIVE exact Q2.14 SOS coefficients (HPF_BW 0.5Hz, Notch 50Hz Q35,
 * HPF_MA 1.0Hz) plus closed-loop Q18 wide notch and fast integer EMG DWT.
 */

#ifndef DSP_BIQUAD_Q15_H
#define DSP_BIQUAD_Q15_H

#include <stdint.h>
#include "gpx10_ecg_config.h"

typedef struct {
    int16_t b0;
    int16_t b1;
    int16_t b2;
    int16_t a1;
    int16_t a2;
} q15_biquad_coeff_t;

typedef struct {
    int32_t w1;
    int32_t w2;
} q15_biquad_state_t;

typedef struct {
    q15_biquad_state_t hpf_bw[2];
    q15_biquad_state_t notch_pli;
    q15_biquad_state_t notch_pli_wide;
    q15_biquad_state_t hpf_ma[2];
    int32_t            nlms_w[4];    /* Q15 weights for [ax, ay, az, bias] IMU ref */
} ecg_filter_bank_state_t;

void ecg_filter_bank_reset(ecg_filter_bank_state_t *st);

int16_t ecg_biquad_df2t_step(
    const q15_biquad_coeff_t *c,
    q15_biquad_state_t *s,
    int16_t x_q15
);

void ecg_filter_bank_process_block(
    ecg_filter_bank_state_t *st,
    const int16_t *in_q15,
    int16_t *out_q15,
    uint16_t len,
    uint8_t active_mask,
    const int16_t *imu_ref_q15
);

void ecg_filter_bank_process_zerophase(
    const int16_t *in_q15,
    int16_t *out_q15,
    uint16_t len,
    uint8_t active_mask,
    const int16_t *imu_ref_q15
);

void ecg_emg_qrs_gated_dwt_q15(
    int16_t *buf_q15,
    uint16_t len
);

#endif /* DSP_BIQUAD_Q15_H */
