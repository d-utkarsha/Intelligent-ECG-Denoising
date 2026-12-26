/**
 * @file    main.c
 * @brief   GPX10PRO (Cranium CRTPRO) Ultra-Low-Power ECG Denoising Application
 *
 * End-to-End Pipeline:
 *   1. Data Collection: Batched AON SAR-ADC (JP14 -> U25 X6) + TM Buffer
 *      + I2C_MAS0 IMU (U11 MC3419 / U14 LSM6DSO32XTR) + optional U154 Optic (X5)
 *   2. AI + Spectral Inference: MX8 v3 1D-CNN + AON 256-pt FFT + IMU RMS
 *   3. Adaptive Fixed-Point Filtering: Zero-cycle clean bypass or Q1.15 DF2T
 *      biquads (HPF_BW 0.5Hz, Notch 50Hz Q35/Q18, HPF_MA 1.0Hz, IMU-NLMS, DWT)
 *   4. Closed-Loop Feedback: Post-filter residual check self-tunes Notch Q & HPF
 *   5. Telemetry & Low-Power Sleep: UART/BLE packet out + WFI/VDDSR gating
 */

#include <string.h>
#include "gpx10_ecg_config.h"
#include "dsp_biquad_q15.h"
#include "closed_loop_ai.h"
#include "ecg_hardware_io.h"

#define ECG_RING_CAP 256U
#define ECG_AI_LEN   128U

static int16_t g_ring_raw[ECG_RING_CAP];
static int16_t g_ai_win[ECG_AI_LEN];
static int16_t g_block_raw[ECG_BLOCK_HOP_SAMPLES];
static int16_t g_block_filt[ECG_BLOCK_HOP_SAMPLES];
static int16_t g_imu_ref[ECG_BLOCK_HOP_SAMPLES];

static ecg_filter_bank_state_t g_filter_state;
static ecg_closed_loop_ctx_t   g_ai_ctx;

int main(void)
{
    uint32_t seq_id = 0U;
    uint16_t sub = 0U;
    uint16_t ring_wr = 0U;
    uint16_t blk_min16 = 0xFFFFU;
    uint16_t blk_max16 = 0x0000U;
    int16_t  b_min = 32767;
    int16_t  b_max = -32768;
    int16_t  imu_q15 = 0;

    crtpro_hw_init();
    ecg_filter_bank_reset(&g_filter_state);
    ecg_closed_loop_init(&g_ai_ctx);
    memset(g_ring_raw, 0, sizeof(g_ring_raw));
    memset(g_ai_win, 0, sizeof(g_ai_win));
    crtpro_systick_init_128hz();

    while (1) {
        /* 1. True unbroken 128 Hz sample capture (O(1) circular ring write, zero memmove) */
        uint16_t raw16 = 0U;
        int16_t s_q15 = crtpro_sadc_sample_one_q15(CRTPRO_MUX_CH_EXT_ECG_JP14, &raw16);
        if (seq_id == 0U) {
            for (uint16_t r = 0U; r < ECG_RING_CAP; ++r) {
                g_ring_raw[r] = s_q15;
            }
            ring_wr = 1U;
        } else {
            g_ring_raw[ring_wr & (ECG_RING_CAP - 1U)] = s_q15;
            ring_wr++;
        }
        g_block_raw[sub] = s_q15;
        if (raw16 < blk_min16) blk_min16 = raw16;
        if (raw16 > blk_max16) blk_max16 = raw16;
        if (s_q15 < b_min) b_min = s_q15;
        if (s_q15 > b_max) b_max = s_q15;

        /* 2. Real-time sample-by-sample Q1.15 IIR filtering + optional IMU NLMS */
        g_imu_ref[0] = imu_q15;
        ecg_filter_bank_process_block(
            &g_filter_state,
            &s_q15,
            &g_block_filt[sub],
            1U,
            (uint8_t)(g_ai_ctx.active_mask & (uint8_t)~FILTER_BIT_EMG),
            g_imu_ref
        );

        /* 3. Snapshot 128 samples on tick 0 & spread 64-pt Goertzel across ticks (skipping TX tick 15) */
        if (sub == 0U) {
            uint16_t start = (uint16_t)(ring_wr - ECG_AI_LEN);
            for (uint16_t k = 0U; k < ECG_AI_LEN; ++k) {
                g_ai_win[k] = g_ring_raw[(uint16_t)(start + k) & (ECG_RING_CAP - 1U)];
            }
        } else if (sub >= 1U && sub <= 14U) {
            (void)ecg_closed_loop_arbitrate_step(&g_ai_ctx, g_ai_win, ECG_AI_LEN, (uint8_t)(sub - 1U));
        } else if (sub >= 16U && sub <= 18U) {
            (void)ecg_closed_loop_arbitrate_step(&g_ai_ctx, g_ai_win, ECG_AI_LEN, (uint8_t)(sub - 2U));
        } else if (sub == 19U && crtpro_is_imu_ready()) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, dyn_mg = 0.0f;
            crtpro_read_imu_sample_mg(&ax, &ay, &az, &dyn_mg);
            g_ai_ctx.imu_rms_mg = dyn_mg;
            imu_q15 = (int16_t)(dyn_mg * 16.0f);
        }

        /* 4. Emit full 128.0 Hz unbroken telemetry (16-sample binary packet every 0.125s) */
        if (sub == (ECG_TX_PKT_SAMPLES - 1U)) {
            if (g_ai_ctx.active_mask & FILTER_BIT_EMG) {
                ecg_emg_qrs_gated_dwt_q15(g_block_filt, ECG_TX_PKT_SAMPLES);
            }
            crtpro_queue_telemetry_bin16(
                (uint32_t)(seq_id + 1U - ECG_TX_PKT_SAMPLES),
                g_block_raw,
                g_block_filt,
                ECG_TX_PKT_SAMPLES,
                &g_ai_ctx
            );
        }

        if (sub == (ECG_BLOCK_HOP_SAMPLES - 1U)) {
            if (g_ai_ctx.active_mask & FILTER_BIT_EMG) {
                ecg_emg_qrs_gated_dwt_q15(&g_block_filt[ECG_TX_PKT_SAMPLES], ECG_TX_PKT_SAMPLES);
            }
            ecg_closed_loop_post_check(&g_ai_ctx, g_block_filt, ECG_BLOCK_HOP_SAMPLES);
            crtpro_sadc_update_pga_range(blk_min16, blk_max16);

            bool lo_p = false, lo_m = false;
            crtpro_read_lead_off(&lo_p, &lo_m);
            bool sensor_active = (!lo_p && !lo_m) && (b_min > -32600 && b_max < 32600) && (((int32_t)b_max - (int32_t)b_min) >= 16);
            crtpro_update_status_leds(seq_id, g_ai_ctx.active_mask, g_ai_ctx.fb_state, sensor_active);

            if (((seq_id + 1U) & 0x1FFU) == 0x20U) {
                crtpro_queue_ready_banner();
            }
            crtpro_queue_telemetry_bin16(
                (uint32_t)(seq_id + 1U - ECG_TX_PKT_SAMPLES),
                &g_block_raw[ECG_TX_PKT_SAMPLES],
                &g_block_filt[ECG_TX_PKT_SAMPLES],
                ECG_TX_PKT_SAMPLES,
                &g_ai_ctx
            );

            sub = 0U;
            blk_min16 = 0xFFFFU;
            blk_max16 = 0x0000U;
            b_min = 32767;
            b_max = -32768;
        } else {
            sub++;
        }

        seq_id++;
        /* 5. Drain non-blocking 9600-baud UART TX FIFO until exact next 7.8125 ms SysTick edge */
        crtpro_systick_wait_tick_and_drain_tx();
    }
    return 0;
}
