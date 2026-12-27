/**
 * @file    mx8_noise_classifier.c
 * @brief   [firmware_mx8] Glue between the live 128 Hz loop and the gpxCLITool-compiled
 *          ECG noise classifier (models/ecg_noise_classifier_gpx10.h5 -> gc_model.o).
 *
 * - Window: 384 samples (3.0 s @ 128 Hz), per-window z-score (x-mean)/(std+1e-6), as in
 *   data_pipeline.py, quantised q = round(z*128) (Q7), the same as the 472-window board test.
 * - Inference: gc runtime RunTest() on the MX8/AON AI core, outputs are sigmoid in 1/128.
 * - The AON sequencer is shared with the SAR-ADC sampling microcode, so the caller must
 *   re-arm the ADC afterwards (crtpro_sadc_invalidate()).
 * - HCLK is switched to the 8 MHz PLL only for the duration of RunTest(); I2C/UART/ADC
 *   stay on the validated 1.024 MHz external clock the rest of the time.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "gpx10_ecg_config.h"
#include "mx8_noise_classifier.h"
#include "ecg_hardware_io.h"
#include "hwreg.h"
#include "ambs_m4fxx.h"

typedef struct { uint16_t *v_INPUTS; } Inputs;     /* layout of generated gc_input.h */
extern Inputs inputs[];
extern void RunTest(void *receive_msg, uint8_t model_index);
extern int32_t gc_app_outputs[];
extern int gc_app_num_outputs;

/* gc runtime handshake: AON interrupt marks the end of each AI-core microcode run */
volatile U8 AON_int = 0;
volatile U8 CMD_int = 0;
void as_aon_handler(void)
{
    AON_int = 1;
}

static mx8_result_t s_last;

/* [rt] called by gc_driver_rt.c before every AI-core microcode run (AON idle) */
static volatile uint32_t s_y_calls, s_y_last, s_y_maxgap;
volatile uint32_t g_rt_dbg[16], g_rt_dbg_n;   /* [rt] debug: yield index of each interleaved sample */
uint8_t mx8_rt_yield(void)
{
    uint8_t took = crtpro_rt_poll();    /* [rt] takes a sample only when MX8_RT_INTERLEAVE started polled sampling */
    uint32_t now = *(volatile uint32_t *)0xE0001004UL;
    uint32_t gap = now - s_y_last;
    if (gap > s_y_maxgap) s_y_maxgap = gap;
    s_y_last = now;
    if (took && g_rt_dbg_n < 16U) g_rt_dbg[g_rt_dbg_n++] = s_y_calls;
    s_y_calls++;
    return took;
}

void mx8_rt_clear_aon(void)
{
    NVIC_ClearPendingIRQ(AON_IRQn);
    AON_int = 0;
}

void mx8_init(void)
{
    memset(&s_last, 0, sizeof(s_last));
    /* priority 1 (0x20): above the FreeRTOS syscall mask. No scheduler runs here, but the
     * RTOS port (pulled in by heap/malloc locking) leaves BASEPRI at 0xA0, which masked
     * the AON IRQ at priority 5 and hung RunTest() in execute_generic_ucode(). */
    NVIC_SetPriority(AON_IRQn, 1);
    NVIC_EnableIRQ(AON_IRQn);
    /* DWT cycle counter for timing */
    *(volatile uint32_t *)0xE000EDFCUL |= (1UL << 24);
    *(volatile uint32_t *)0xE0001000UL |= 1UL;
}

const mx8_result_t *mx8_last(void) { return &s_last; }

/* Run the compiled model on the Q7 input already in inputs[0] (shared by live use and the self-test). */
static bool mx8_run_loaded(mx8_result_t *out)
{
    /* The gc runtime reprograms AON_REG3/AON_REG5 and the ADC delay register; the SAR-ADC
     * sampling path uses them too, so they are restored afterwards. GPIO input is logged
     * before/after to see whether the lead-off pins (GPIO5/7) are disturbed. */
    volatile uint32_t *const r_aon3 = (volatile uint32_t *)0x3A800008UL;
    volatile uint32_t *const r_aon5 = (volatile uint32_t *)0x3A800010UL;
    volatile uint32_t *const r_adcd = (volatile uint32_t *)0x3A607000UL;
    uint32_t sv3 = *r_aon3, sv5 = *r_aon5, svd = *r_adcd;
    out->gpio_before = *(volatile uint32_t *)HWREG_GPIO_ADDR_OFFSET;
    __set_BASEPRI(0);
    AON_int = 0;
    crtpro_hclk_boost(true);
    uint32_t c0 = *(volatile uint32_t *)0xE0001004UL;
    s_y_calls = 0U; s_y_maxgap = 0U; s_y_last = c0;
    RunTest(NULL, 0);
    uint32_t c1 = *(volatile uint32_t *)0xE0001004UL;
    { uint32_t tail = c1 - s_y_last; if (tail > s_y_maxgap) s_y_maxgap = tail; }
    out->y_calls = s_y_calls; out->y_maxgap = s_y_maxgap;
    crtpro_hclk_boost(false);
    out->gpio_after = *(volatile uint32_t *)HWREG_GPIO_ADDR_OFFSET;
    *r_aon3 = sv3; *r_aon5 = sv5; *r_adcd = svd;

    out->cycles = c1 - c0;
    out->n = (uint8_t)((gc_app_num_outputs > 4) ? 4 : gc_app_num_outputs);
    for (uint8_t k = 0; k < 4; ++k) {
        int32_t q = (k < out->n) ? gc_app_outputs[k] : 0;
        if (q < 0) q = 0;
        if (q > 128) q = 128;
        out->q7[k] = (uint8_t)q;
    }
    return out->n == 4U;
}

bool mx8_classify(const int16_t *win, uint16_t len, mx8_result_t *out)
{
    if (!win || len != MX8_WIN_LEN || !out) return false;

    crtpro_hclk_boost(true);            /* [rt] z-score at the boosted clock too (was ~40 ms at 1 MHz) */
    /* per-window z-score -> Q7 */
    float mean = 0.0f, var = 0.0f;
    for (uint16_t i = 0; i < len; ++i) mean += (float)win[i];
    mean /= (float)len;
    for (uint16_t i = 0; i < len; ++i) { float d = (float)win[i] - mean; var += d * d; }
    float inv = 128.0f / (sqrtf(var / (float)len) + 1e-6f);
    uint16_t *dst = inputs[0].v_INPUTS;
    for (uint16_t i = 0; i < len; ++i) {
        float q = ((float)win[i] - mean) * inv;
        q = (q >= 0.0f) ? (q + 0.5f) : (q - 0.5f);
        if (q > 32767.0f) q = 32767.0f;
        if (q < -32768.0f) q = -32768.0f;
        dst[i] = (uint16_t)(int16_t)q;
    }
    bool ok = mx8_run_loaded(out);
    crtpro_hclk_boost(false);
    out->count = s_last.count + 1U;
    s_last = *out;
    return ok;
}

#if MX8_SELFTEST
#include "mx8_selftest_vectors.h"
/* Boot self-test: classify 3 known test windows and report them next to the outputs the board gave
 * in the validated 472-window run (8 MHz). Line: MX8TEST,<idx>,got b,e,p,m,exp b,e,p,m,US=,MAXDIFF= */
uint32_t mx8_selftest_one(uint8_t t)
{
    mx8_result_t r;
    memset(&r, 0, sizeof(r));
    uint16_t *dst = inputs[0].v_INPUTS;
    for (uint16_t i = 0; i < MX8_WIN_LEN; ++i) dst[i] = (uint16_t)MX8_SELFTEST_Q7[t][i];
    (void)mx8_run_loaded(&r);
    s_last.cycles = r.cycles;           /* the caller computes the sampling gap from it */
    uint32_t md = 0U;
    for (uint8_t k = 0U; k < 4U; ++k) {
        int32_t d = (int32_t)r.q7[k] - (int32_t)MX8_SELFTEST_EXPECT[t][k];
        if (d < 0) d = -d;
        if ((uint32_t)d > md) md = (uint32_t)d;
    }
    crtpro_queue_text_line("MX8TEST,%u,%u,%u,%u,%u,%u,%u,%u,%u,US=%lu,MAXDIFF=%lu,RT=%lu\r\n",
        MX8_SELFTEST_IDX[t], r.q7[0], r.q7[1], r.q7[2], r.q7[3],
        MX8_SELFTEST_EXPECT[t][0], MX8_SELFTEST_EXPECT[t][1], MX8_SELFTEST_EXPECT[t][2], MX8_SELFTEST_EXPECT[t][3],
        (unsigned long)(((uint64_t)r.cycles * 1000000ULL) / GPX10_BOOST_HCLK_HZ), (unsigned long)md,
        (unsigned long)(crtpro_rt_active() ? 1U : 0U));
    return md;
}

uint32_t mx8_selftest(void)
{
    uint32_t worst = 0U;
    for (uint8_t t = 0U; t < MX8_SELFTEST_N; ++t) {
        mx8_result_t r;
        memset(&r, 0, sizeof(r));
        uint16_t *dst = inputs[0].v_INPUTS;
        for (uint16_t i = 0; i < MX8_WIN_LEN; ++i) dst[i] = (uint16_t)MX8_SELFTEST_Q7[t][i];
        (void)mx8_run_loaded(&r);
        uint32_t md = 0U;
        for (uint8_t k = 0U; k < 4U; ++k) {
            int32_t d = (int32_t)r.q7[k] - (int32_t)MX8_SELFTEST_EXPECT[t][k];
            if (d < 0) d = -d;
            if ((uint32_t)d > md) md = (uint32_t)d;
        }
        if (md > worst) worst = md;
        crtpro_queue_text_line("MX8TEST,%u,%u,%u,%u,%u,%u,%u,%u,%u,US=%lu,MAXDIFF=%lu\r\n",
            MX8_SELFTEST_IDX[t], r.q7[0], r.q7[1], r.q7[2], r.q7[3],
            MX8_SELFTEST_EXPECT[t][0], MX8_SELFTEST_EXPECT[t][1], MX8_SELFTEST_EXPECT[t][2], MX8_SELFTEST_EXPECT[t][3],
            (unsigned long)(((uint64_t)r.cycles * 1000000ULL) / GPX10_BOOST_HCLK_HZ), (unsigned long)md);
        crtpro_uart_tx_drain_all();
    }
    return worst;
}
#endif
