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
void crtpro_hclk_boost(bool on);
void crtpro_sadc_invalidate(void);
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
/* [firmware_mx8] interrupt-driven 128 Hz ADC sampler */
void     crtpro_sampler_start(void);
void     crtpro_sampler_stop(void);
uint32_t crtpro_sampler_flush(void);
bool     crtpro_sampler_pop(int16_t *q15, uint16_t *raw16, uint8_t *flags);
uint8_t  crtpro_sampler_depth(void);
extern volatile uint32_t g_smp_overflow, g_smp_count, g_adc_unfold_count;
extern volatile uint32_t g_isr_gap_max, g_isr_missed, g_isr_dur_max, g_uart_fifo_depth, g_tx_drop;
extern volatile uint32_t g_isr_dur_sum, g_isr_wait_sum, g_isr_n;
extern volatile uint8_t  g_main_waiting;
void crtpro_systick_wait_tick_and_drain_tx(void);
int16_t crtpro_sadc_sample_one_q15(uint8_t mux_ch, uint16_t *out_raw16);
void crtpro_sadc_update_pga_range(uint16_t min16, uint16_t max16);
void crtpro_uart_tx_drain(void);
void crtpro_uart_tx_drain_all(void);   /* blocking, boot-time only */
void crtpro_uart_tx_flush_hw(void);
    /* wait until the UART FIFO + shift register are empty */
bool crtpro_uart_rx_line(char *buf, uint8_t cap);   /* [rt] PC -> board command line */
/* [rt] gap-free sampling while HCLK is boosted for an MX8 inference */
bool crtpro_is_boosted(void);
void crtpro_hclk_set(uint32_t hz);   /* [emg-db6] HCLK = PLL/(2*div) at hz, UART baud + SystemCoreClock follow */
bool crtpro_rt_active(void);
void crtpro_rt_begin(void);
uint8_t crtpro_rt_poll(void);
void crtpro_rt_end(void);
extern volatile uint32_t g_rt_late_max, g_rt_samples, g_rt_boost_cyc;
void crtpro_queue_ready_banner(void);
void crtpro_queue_text_line(const char *fmt, ...);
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
void crtpro_notify_ai_activity(bool ai_ok);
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
