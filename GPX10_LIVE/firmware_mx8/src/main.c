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
#include "ecg_test_noise.h"
#include "gpx10_ecg_config.h"
#include "dsp_biquad_q15.h"
#include "ecg_filter_chain.h"
#include "closed_loop_ai.h"
#include "ecg_hardware_io.h"
#include "mx8_noise_classifier.h"

#define ECG_RING_CAP 512U   /* [firmware_mx8] >= MX8_WIN_LEN (384) */
#define ECG_AI_LEN   128U

static int16_t g_ring_raw[ECG_RING_CAP];
/* [sync] the filters process the raw sample from g_sync_L samples ago, so the AI decision (made on the last 3 s)
 * is applied to the samples it was made on, not only to the ones after it. Output delay = g_sync_L + wavelet delay. */
#ifndef GPX10_SYNC_DEFAULT
#define GPX10_SYNC_DEFAULT 0U
#endif
#define GPX10_SYNC_MAX     (ECG_RING_CAP - 32U)
static uint16_t g_sync_L = GPX10_SYNC_DEFAULT;
static uint16_t s_prime_cd = 0U;
static int16_t g_ai_win[ECG_AI_LEN];
static int16_t g_block_raw[ECG_BLOCK_HOP_SAMPLES];
static int16_t g_block_filt[ECG_BLOCK_HOP_SAMPLES];

static ecg_chain_t             g_chain;   /* [firmware_mx8] always-on filter chain */
static ecg_closed_loop_ctx_t   g_ai_ctx;
static int16_t g_mx8_win[MX8_WIN_LEN];

/* [firmware_mx8] loop timing probe: worst-case cycles per sub-tick + overrun count */
#define CYCCNT (*(volatile uint32_t *)0xE0001004UL)
static uint32_t g_tmax[ECG_BLOCK_HOP_SAMPLES];
static uint32_t g_overruns;
/* [firmware_mx8] PERF telemetry: measured CPU load, ADC/filter/main timing (DWT @ 1 MHz HCLK = us) */
static uint32_t g_perf_t0, g_wait_sum, g_chain_sum, g_chain_max, g_chain_n, g_mx8_sum;

/* [rt] AI cadence (samples between MX8 runs) and PC commands */
static uint32_t g_mx8_period = MX8_PERIOD_SAMPLES;
static uint32_t g_mx8_gap_last = 0U;   /* [rt] slots lost in the last inference */

static int pct(float v) { return (int)(v * 100.0f + 0.5f); }

static void report_thresholds(bool full)
{
    const ecg_closed_loop_ctx_t *c = &g_ai_ctx;
    if (!full) {   /* per AI decision: kept short, the 9600-baud link is ~85 % used by the ECG stream */
        crtpro_queue_text_line("THR,A=%u,T=%d/%d/%d/%d\r\n", (unsigned)c->thr_auto,
            pct(c->thr_eff.bw), pct(c->thr_eff.emg), pct(c->thr_eff.pli), pct(c->thr_eff.ma));
        return;
    }
    crtpro_queue_text_line("THR,A=%u,T=%d/%d/%d/%d,M=%d/%d/%d/%d,F=%d/%d/%d/%d,D=%d/%d/%d/%d,P=%lu,G=%lu\r\n",
        (unsigned)c->thr_auto,
        pct(c->thr_eff.bw), pct(c->thr_eff.emg), pct(c->thr_eff.pli), pct(c->thr_eff.ma),
        pct(c->thr_manual.bw), pct(c->thr_manual.emg), pct(c->thr_manual.pli), pct(c->thr_manual.ma),
        pct(c->p_floor.p_bw), pct(c->p_floor.p_emg), pct(c->p_floor.p_pli), pct(c->p_floor.p_ma),
        pct(c->p_dev.p_bw), pct(c->p_dev.p_emg), pct(c->p_dev.p_pli), pct(c->p_dev.p_ma),
        (unsigned long)g_mx8_period, (unsigned long)g_mx8_gap_last);
}

/* parse up to n comma-separated non-negative integers after the command letter */
static uint8_t parse_ints(const char *s, int32_t *v, uint8_t n)
{
    uint8_t k = 0U;
    while (*s && k < n) {
        while (*s == ',' || *s == ' ') s++;
        if (*s < '0' || *s > '9') break;
        int32_t x = 0;
        while (*s >= '0' && *s <= '9') { x = x * 10 + (*s - '0'); s++; }
        v[k++] = x;
    }
    return k;
}

/* T,<auto 0/1>,<bw>,<emg>,<pli>,<ma>   thresholds in percent (manual values / adaptive floor)
 * P,<samples>                          AI cadence, 64..1536 samples (0.5..12 s)
 * N,<0|1>                              test noise off / on (random mix every 6 s, added before AI + filters)
 * L,<samples>                          filter sync delay: filters process the sample the AI decided on
 * ?                                    report */
static void handle_command(const char *cmd)
{
    int32_t v[5];
    while (*cmd && *cmd != 'T' && *cmd != 'P' && *cmd != 'N' && *cmd != 'L' && *cmd != '?') cmd++;   /* skip line noise */
    if (cmd[0] == 'T' && parse_ints(cmd + 1, v, 5) == 5U) {
        float t[4];
        for (uint8_t k = 0U; k < 4U; ++k) t[k] = (float)((v[k + 1] < 1) ? 1 : (v[k + 1] > 99 ? 99 : v[k + 1])) / 100.0f;
        g_ai_ctx.thr_auto = (v[0] != 0) ? 1U : 0U;
        g_ai_ctx.thr_manual.bw = t[0]; g_ai_ctx.thr_manual.emg = t[1];
        g_ai_ctx.thr_manual.pli = t[2]; g_ai_ctx.thr_manual.ma = t[3];
        if (g_ai_ctx.cnn_valid) ecg_closed_loop_on_cnn(&g_ai_ctx);   /* apply now to the last result */
        else g_ai_ctx.thr_eff = g_ai_ctx.thr_manual;
    } else if (cmd[0] == 'P' && parse_ints(cmd + 1, v, 1) == 1U) {
        uint32_t n = (uint32_t)v[0];
        if (n < 64U) n = 64U;
        if (n > 1536U) n = 1536U;
        g_mx8_period = n;
    } else if (cmd[0] == 'L' && parse_ints(cmd + 1, v, 1) == 1U) {   /* [sync] L,<samples> filter sync delay */
        g_sync_L = (uint16_t)((v[0] < 0) ? 0 : ((v[0] > (int32_t)GPX10_SYNC_MAX) ? (int32_t)GPX10_SYNC_MAX : v[0]));
        s_prime_cd = 1U;                     /* the delayed input jumps: re-centre the filters on the next sample */
        crtpro_queue_text_line("SYNC,%u\r\n", (unsigned)g_sync_L);
        return;
    } else if (cmd[0] == 'N' && parse_ints(cmd + 1, v, 1) == 1U) {   /* [noise-inject] N,1 on / N,0 off */
        ecg_test_noise_enable(v[0] != 0);
        crtpro_queue_text_line("NOISE,%u,%u\r\n", ecg_test_noise_enabled() ? 1U : 0U, (unsigned)ecg_test_noise_scene());
        return;
    } else if (cmd[0] != '?') {
        crtpro_queue_text_line("CMD_ERR,%u\r\n", (unsigned)cmd[0]);
        return;
    }
    report_thresholds(true);
}

/* [firmware_mx8] Run the compiled MX8 classifier on the last 384 raw samples.
 * [rt] Called with HCLK boosted (crtpro_rt_begin): the 128 Hz sampling continues inside the
 * inference (polled between AI-core microcode runs), so no samples are lost. The first
 * MX8_SELFTEST_LIVE runs use the known test windows instead, to prove that sampling during an
 * inference leaves the AI outputs bit-exact (MX8TEST lines, RT=1). */
#ifdef USE_V4_MODEL
#define MX8_SELFTEST_LIVE 0U
#else
#define MX8_SELFTEST_LIVE 3U
#endif
#ifndef MX8_RT_INTERLEAVE
#define MX8_RT_INTERLEAVE 0   /* 1: sample between AI-core runs (experimental: hangs the MX8 at a layer change, 22 Dec) */
#endif
#if MX8_SELFTEST_LIVE > 0
static uint8_t s_live_tests = 0U;
#endif

/* returns the number of 128 Hz slots lost while the AI core ran (0 for v4 pure-C Cortex-M4F!) */
static uint32_t run_mx8(uint16_t ring_wr)
{
    uint32_t lost = 0U;
#if MX8_SELFTEST_LIVE > 0
    if (s_live_tests < MX8_SELFTEST_LIVE) {
        (void)mx8_selftest_one(s_live_tests++);
        goto rearm;
    }
#endif
    mx8_result_t r;
    uint16_t start = (uint16_t)(ring_wr - MX8_WIN_LEN);
    for (uint16_t k = 0U; k < MX8_WIN_LEN; ++k) {
        g_mx8_win[k] = g_ring_raw[(uint16_t)(start + k) & (ECG_RING_CAP - 1U)];
    }
    g_rt_late_max = 0U;
    bool ok = mx8_classify(g_mx8_win, MX8_WIN_LEN, &r);
    if (ok) {
        g_ai_ctx.cnn_probs.p_bw  = (float)r.q7[0] / 128.0f;
        g_ai_ctx.cnn_probs.p_emg = (float)r.q7[1] / 128.0f;
        g_ai_ctx.cnn_probs.p_pli = (float)r.q7[2] / 128.0f;
        g_ai_ctx.cnn_probs.p_ma  = (float)r.q7[3] / 128.0f;
        g_ai_ctx.cnn_valid = 1U;
#ifdef USE_V4_MODEL
        g_ai_ctx.last_ai_us = (uint32_t)(((uint64_t)r.cycles * 1000000ULL) / GPX10_BASE_HCLK_HZ);
#else
        g_ai_ctx.last_ai_us = (uint32_t)(((uint64_t)r.cycles * 1000000ULL) / GPX10_BOOST_HCLK_HZ);
#endif
        ecg_closed_loop_on_cnn(&g_ai_ctx);   /* [rt] manual / adaptive thresholds -> cnn_mask */
        ecg_closed_loop_commit_now(&g_ai_ctx);   /* [sync] filters follow the decision immediately */
        crtpro_notify_ai_activity(true);         /* flash DS2 + switch DS3 to 2 Hz alive blink */
    }
    crtpro_queue_text_line("MX8,%lu,%u,%u,%u,%u,CYC=%lu,US=%lu,OK=%u,Y=%lu/%lu,LATE=%lu\r\n",
        (unsigned long)r.count, r.q7[0], r.q7[1], r.q7[2], r.q7[3],
        (unsigned long)r.cycles, (unsigned long)g_ai_ctx.last_ai_us, ok ? 1U : 0U,
        (unsigned long)r.y_calls, (unsigned long)(((uint64_t)r.y_maxgap * 1000000ULL) / GPX10_BOOST_HCLK_HZ),
        (unsigned long)(((uint64_t)g_rt_late_max * 1000000ULL) / GPX10_BOOST_HCLK_HZ));
    report_thresholds((r.count & 7U) == 0U);
#if MX8_SELFTEST_LIVE > 0
rearm:
#endif
#if !MX8_RT_INTERLEAVE && !defined(USE_V4_MODEL)
    /* the gc runtime reprogrammed the AON sequencer the ADC uses: full re-arm, and the first
     * 2 conversions after it come out sign-flipped, so prime and discard 3 */
    crtpro_sadc_invalidate();
    for (uint8_t k = 0U; k < 3U; ++k) {
        uint16_t dummy = 0U;
        (void)crtpro_sadc_sample_one_q15(CRTPRO_MUX_CH_EXT_ECG_JP14, &dummy);
    }
    {   /* slots lost = real time the sampler was stopped */
        const mx8_result_t *lr = mx8_last();
        lost = (uint32_t)(((uint64_t)lr->cycles * ECG_FS_HZ) / GPX10_BOOST_HCLK_HZ) + 4U;
        g_rt_boost_cyc += lr->cycles;
    }
#endif
    return lost;
}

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
    ecg_chain_reset(&g_chain);
    ecg_closed_loop_init(&g_ai_ctx);
    memset(g_ring_raw, 0, sizeof(g_ring_raw));
    memset(g_ai_win, 0, sizeof(g_ai_win));
    mx8_init();
#if MX8_SELFTEST
    (void)mx8_selftest();   /* MX8TEST lines: known windows vs the validated 8 MHz board outputs */
    crtpro_sadc_invalidate();
#endif
    {   /* [emg-db6] check the db6 denoiser on a fixed signal (compare: wavelet_emg_model.py --selftest) */
        float r[3];
        ecg_wavelet_selftest(r);
        crtpro_queue_text_line("EMGTEST,RMS=%ld,Y200=%ld,Y400=%ld\r\n", (long)(r[0] * 100.0f), (long)(r[1] * 100.0f), (long)(r[2] * 100.0f));
    }
    crtpro_systick_init_128hz();
    crtpro_queue_text_line("CRTPRO_UART,FIFO=%lu\r\n", (unsigned long)g_uart_fifo_depth);
    crtpro_sampler_start();
    uint32_t next_mx8 = MX8_WIN_LEN;

    uint32_t t_iter = CYCCNT;
    uint8_t  max_depth = 0U;
    while (1) {
        /* 1. Next sample from the SysTick sampler ISR (exact 128 Hz grid); drain UART meanwhile */
        uint16_t raw16 = 0U;
        int16_t s_q15 = 0;
        uint8_t smp_flags = 0U;
        {
            uint32_t w0 = CYCCNT;
            g_main_waiting = 1U;
            while (!crtpro_sampler_pop(&s_q15, &raw16, &smp_flags)) {
                if (crtpro_rt_active() && !crtpro_rt_poll()) {
                    crtpro_rt_end();   /* [rt] backlog done: next slot on time, back to 1 MHz + SysTick */
                    w0 = CYCCNT;
                }
                crtpro_uart_tx_drain();
                static char s_cmd[40];
                if (crtpro_uart_rx_line(s_cmd, sizeof(s_cmd))) handle_command(s_cmd);   /* [rt] */
            }
            g_main_waiting = 0U;
            if (!crtpro_is_boosted()) g_wait_sum += CYCCNT - w0;
        }
        t_iter = CYCCNT;
        const bool boosted = crtpro_is_boosted();   /* [rt] processing the samples taken during an inference */
        if (boosted) (void)crtpro_rt_poll();
        { uint8_t d = crtpro_sampler_depth(); if (d > max_depth) max_depth = d; }
        {   /* [noise-inject] test noise, before the AI and the filters */
            uint8_t nr = ecg_test_noise_add(&s_q15);
            if (nr & NOISE_RET_SCENE) crtpro_queue_text_line("NOISE,%u,%u,%lu\r\n", ecg_test_noise_enabled() ? 1U : 0U, (unsigned)ecg_test_noise_scene(), (unsigned long)seq_id);
            if (nr & NOISE_RET_LEVEL_JUMP) smp_flags |= 1U;   /* re-centre the filter chain on the shifted level */
        }
        if (smp_flags) s_prime_cd = (uint16_t)(g_sync_L + 1U);   /* re-centre when the step reaches the delayed input */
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

        /* 2. AI-gated cascade: only the stages for the flagged noises are on (crossfaded) */
        {
            uint32_t c0 = CYCCNT;
            /* [sync] delayed input: the sample the current AI decision was made on */
            int16_t x_f = g_ring_raw[(uint16_t)(ring_wr - 1U - g_sync_L) & (ECG_RING_CAP - 1U)];
            if (s_prime_cd != 0U && --s_prime_cd == 0U) ecg_chain_prime(&g_chain, (float)x_f);   /* no step */
            g_block_filt[sub] = ecg_chain_step(&g_chain, x_f, g_ai_ctx.active_mask, imu_q15);
            uint32_t dc = CYCCNT - c0;
            if (!boosted) {
                g_chain_sum += dc; g_chain_n++;
                if (dc > g_chain_max) g_chain_max = dc;
            }
        }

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
        } else if (sub == 19U && !boosted && crtpro_is_imu_ready()) {   /* I2C timing needs the 1 MHz HCLK */
            float ax = 0.0f, ay = 0.0f, az = 0.0f, dyn_mg = 0.0f;
            crtpro_uart_tx_drain();
            crtpro_read_imu_sample_mg(&ax, &ay, &az, &dyn_mg);
            crtpro_uart_tx_drain();
            g_ai_ctx.imu_rms_mg = dyn_mg;
            imu_q15 = (int16_t)(dyn_mg * 16.0f);
        }

        /* 4. Emit full 128.0 Hz unbroken telemetry (16-sample binary packet every 0.125s) */
        if (sub == (ECG_TX_PKT_SAMPLES - 1U)) {
            crtpro_queue_telemetry_bin16(
                (uint32_t)(seq_id + 1U - ECG_TX_PKT_SAMPLES),
                g_block_raw,
                g_block_filt,
                ECG_TX_PKT_SAMPLES,
                &g_ai_ctx
            );
        }

        if (sub == (ECG_BLOCK_HOP_SAMPLES - 1U)) {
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

            /* [firmware_mx8] MX8 inference on block boundaries, every MX8_PERIOD_SAMPLES */
            if (0) {
#if MX8_RT_INTERLEAVE
                crtpro_rt_begin();            /* [rt] boost HCLK; sampling continues by polling */
                (void)run_mx8(ring_wr);
#else
                crtpro_sampler_stop();
                uint32_t lost = run_mx8(ring_wr);
                lost += crtpro_sampler_flush();   /* samples queued before the gap are dropped */
                crtpro_sampler_start();
                seq_id += lost;                   /* the host sees the AI-core time as a seq jump */
#endif
                next_mx8 = seq_id + 1U + g_mx8_period;
            }

            sub = 0U;
            blk_min16 = 0xFFFFU;
            blk_max16 = 0x0000U;
            b_min = 32767;
            b_max = -32768;
        } else {
            sub++;
        }

        {
            uint16_t sub_now = (sub == 0U) ? (ECG_BLOCK_HOP_SAMPLES - 1U) : (uint16_t)(sub - 1U);
            uint32_t dt = CYCCNT - t_iter;
            if (!boosted && !crtpro_is_boosted()) {
                if (dt > g_tmax[sub_now] && dt < 4000000UL) g_tmax[sub_now] = dt;
                if (dt >= (GPX10_BASE_HCLK_HZ / ECG_FS_HZ) && dt < 4000000UL) g_overruns++;
            }
            /* [emg-db6] PERF every 2 s (was 8 s) so the dashboard's power / latency follow in real time; TIM stays at 8 s */
            if (((seq_id + 1U) & 0xFFU) == 0x40U && !crtpro_is_boosted()) {
              if (((seq_id + 1U) & 0x3FFU) == 0x40U) {
                uint32_t m = 0U; uint16_t mi = 0U;
                for (uint16_t k = 0U; k < ECG_BLOCK_HOP_SAMPLES; ++k) if (g_tmax[k] > m) { m = g_tmax[k]; mi = k; }
                crtpro_queue_text_line("TIM,slow=%lu,max=%lu@%u,s19=%lu,q=%u,qovf=%lu,n=%lu,miss=%lu,gap=%lu,drop=%lu\r\n",
                    (unsigned long)g_overruns, (unsigned long)m, mi,
                    (unsigned long)g_tmax[19], max_depth,
                    (unsigned long)g_smp_overflow, (unsigned long)g_smp_count, (unsigned long)g_isr_missed,
                    (unsigned long)g_isr_gap_max, (unsigned long)g_tx_drop);
                g_isr_gap_max = 0U;
                memset(g_tmax, 0, sizeof(g_tmax)); g_overruns = 0U; max_depth = 0U;
              }
                {
                    uint32_t now = CYCCNT;
                    /* [rt] the boosted interval runs the DWT 48x faster: excluded from the 1 MHz load,
                     * reported separately as boost duty (permille of real time) */
                    uint32_t bc = g_rt_boost_cyc; g_rt_boost_cyc = 0U;
                    uint32_t win = now - g_perf_t0 - bc;
                    uint32_t b_real = bc / (GPX10_BOOST_HCLK_HZ / GPX10_BASE_HCLK_HZ);
                    uint32_t boost_pm = (uint32_t)(((uint64_t)b_real * 1000ULL) / ((uint64_t)win + b_real + 1U));
                    uint32_t isr_n = g_isr_n, isr_sum = g_isr_dur_sum, isr_wait = g_isr_wait_sum;
                    uint32_t idle = (g_wait_sum > isr_wait) ? (g_wait_sum - isr_wait) : 0U;
                    uint32_t busy = (win > idle) ? (win - idle) : 0U;
                    uint32_t main_busy = (busy > isr_sum) ? (busy - isr_sum) : 0U;
                    if (g_perf_t0 != 0U && win > 0U && isr_n > 0U && g_chain_n > 0U) {
                        /* [emg-db6] times in us (cycles / base MHz); clk = base HCLK in kHz, fd = filter delay in samples */
                        crtpro_queue_text_line("PERF,load=%lu,adc=%lu,adcmax=%lu,chain=%lu,chainmax=%lu,main=%lu,n=%lu,boost=%lu,rt=%lu,clk=%lu,fd=%u\r\n",
                            (unsigned long)(((uint64_t)busy * 1000ULL) / win),
                            (unsigned long)(isr_sum / isr_n / GPX10_BASE_MHZ), (unsigned long)(g_isr_dur_max / GPX10_BASE_MHZ),
                            (unsigned long)(g_chain_sum / g_chain_n / GPX10_BASE_MHZ), (unsigned long)(g_chain_max / GPX10_BASE_MHZ),
                            (unsigned long)(main_busy / g_chain_n / GPX10_BASE_MHZ), (unsigned long)g_chain_n,
                            (unsigned long)boost_pm, (unsigned long)g_rt_samples,
                            (unsigned long)(GPX10_BASE_HCLK_HZ / 1000UL), (unsigned)(ECG_WAVELET_DELAY + g_sync_L));
                    }
                    crtpro_queue_text_line("NOISE,%u,%u\r\n", ecg_test_noise_enabled() ? 1U : 0U, (unsigned)ecg_test_noise_scene());
                    g_perf_t0 = CYCCNT; g_wait_sum = 0U; g_mx8_sum = 0U;
                    g_chain_sum = 0U; g_chain_max = 0U; g_chain_n = 0U;
                    g_isr_dur_sum = 0U; g_isr_wait_sum = 0U; g_isr_n = 0U; g_isr_dur_max = 0U;
                }
            }
        }
        seq_id++;

        /* [rt] MX8 inference on a 16-sample packet boundary (packets must hold consecutive samples),
         * once the main loop has nearly caught up (at most 3 queued samples are dropped; forced after 0.25 s) */
        if (seq_id >= next_mx8 && (sub & (ECG_TX_PKT_SAMPLES - 1U)) == 0U && !crtpro_is_boosted() &&
            (crtpro_sampler_depth() <= 3U || seq_id >= next_mx8 + 32U)) {
#ifdef USE_V4_MODEL
            (void)run_mx8(ring_wr);
            g_mx8_gap_last = 0U;   /* zero sampling gap! 100% unbroken 128 Hz ECG */
#elif MX8_RT_INTERLEAVE
            crtpro_rt_begin();
            (void)run_mx8(ring_wr);
#else
            crtpro_sampler_stop();
            uint32_t lost = run_mx8(ring_wr);
            lost += crtpro_sampler_flush();
            crtpro_sampler_start();
            g_mx8_gap_last = lost;
            /* lost slots: the samples of the gap never existed. Advance seq AND the 16-sample packet
             * phase consistently: the gap is rounded up to whole samples and the block restarts */
            seq_id += lost;
#endif
            next_mx8 = seq_id + g_mx8_period;
        }
        /* 5. Drain non-blocking 9600-baud UART TX FIFO until exact next 7.8125 ms SysTick edge */
    }
    return 0;
}
