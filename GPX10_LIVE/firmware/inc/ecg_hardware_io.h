/**
 * @file    ecg_hardware_io.h
 * @brief   Cranium (CRTPRO) Hardware Abstraction Layer for GPX10PRO SDK v6.3.0
 */

#ifndef ECG_HARDWARE_IO_H
#define ECG_HARDWARE_IO_H

#include <stdint.h>
#include <stdbool.h>
#include "gpx10_ecg_config.h"
#include "closed_loop_ai.h"

typedef struct {
    int16_t  ecg_q15;
    int16_t  imu_ax_q15;
    int16_t  imu_ay_q15;
    int16_t  imu_az_q15;
    uint16_t optic_raw;
} crtpro_sensor_sample_t;

void crtpro_hw_init(void);
bool crtpro_is_imu_ready(void);
void crtpro_emit_ready_banner(void);
void crtpro_low_power_enter_idle(bool enable_fft_clk);
void crtpro_low_power_exit_idle(void);

uint16_t crtpro_read_sadc_block_q15(
    uint8_t mux_ch,
    int16_t *out_q15,
    uint16_t count
);

void crtpro_systick_init_128hz(void);
void crtpro_systick_wait_tick_and_drain_tx(void);
int16_t crtpro_sadc_sample_one_q15(uint8_t mux_ch, uint16_t *out_raw16);
void crtpro_sadc_update_pga_range(uint16_t min16, uint16_t max16);
void crtpro_uart_tx_drain(void);
void crtpro_queue_ready_banner(void);
void crtpro_queue_telemetry_batch_hex(
    uint32_t base_seq,
    const int16_t *raw_q15,
    const int16_t *filt_q15,
    uint16_t count,
    uint16_t stride,
    const ecg_closed_loop_ctx_t *ctx
);

void crtpro_queue_telemetry_bin16(
    uint32_t base_seq,
    const int16_t *raw_q15,
    const int16_t *filt_q15,
    uint16_t count,
    const ecg_closed_loop_ctx_t *ctx
);

bool crtpro_read_imu_sample_mg(
    float *ax_mg,
    float *ay_mg,
    float *az_mg,
    float *dyn_rms_mg
);

void crtpro_update_status_leds(uint32_t seq_id, uint8_t active_mask, ecg_feedback_state_t fb_state, bool sensor_active);
void crtpro_read_lead_off(bool *out_lo_plus, bool *out_lo_minus);

void crtpro_emit_telemetry_csv(
    uint32_t seq_id,
    int16_t raw_q15,
    int16_t filt_q15,
    const ecg_closed_loop_ctx_t *ctx
);

void crtpro_emit_telemetry_batch_hex(
    uint32_t base_seq,
    const int16_t *raw_q15,
    const int16_t *filt_q15,
    uint16_t count,
    uint16_t stride,
    const ecg_closed_loop_ctx_t *ctx
);

#endif /* ECG_HARDWARE_IO_H */
