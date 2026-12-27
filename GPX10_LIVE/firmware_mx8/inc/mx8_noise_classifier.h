#ifndef MX8_NOISE_CLASSIFIER_H
#define MX8_NOISE_CLASSIFIER_H
#include <stdint.h>
#include <stdbool.h>

#define MX8_WIN_LEN        384U    /* 3.0 s @ 128 Hz */
#ifndef MX8_PERIOD_SAMPLES
#define MX8_PERIOD_SAMPLES 256U    /* [rt] classify the last 3 s every 2 s (sliding; each run stops sampling ~0.31 s = 13 %). Was 768 (6 s). PC command P,<n>: 64..1536 */
#endif

/* Calibrated decision thresholds (sigmoid probability), and their Q7 (x/128) forms */
#ifdef USE_V4_MODEL
#define MX8_THR_BW     0.31f
#define MX8_THR_EMG    0.38f
#define MX8_THR_PLI    0.59f
#define MX8_THR_MOTION 0.26f
#else
#define MX8_THR_BW     0.43f
#define MX8_THR_EMG    0.66f
#define MX8_THR_PLI    0.15f
#define MX8_THR_MOTION 0.17f
#endif

typedef struct {
    uint8_t  q7[4];      /* BW, EMG, PLI, MOTION in 1/128 */
    uint8_t  n;          /* number of model outputs read */
    uint32_t cycles;     /* DWT cycles inside RunTest() */
    uint32_t y_calls;    /* [rt] microcode runs (yield points) in this inference */
    uint32_t y_maxgap;   /* [rt] longest stretch between yield points, DWT cycles */
    uint32_t count;      /* inferences so far */
    uint32_t gpio_before, gpio_after;  /* GPIO input register around RunTest (diagnostic) */
} mx8_result_t;

void mx8_init(void);
bool mx8_classify(const int16_t *win, uint16_t len, mx8_result_t *out);
uint32_t mx8_selftest_one(uint8_t t);   /* [rt] one known window, prints MX8TEST */
const mx8_result_t *mx8_last(void);
#ifndef MX8_SELFTEST
#define MX8_SELFTEST 1   /* classify 3 known windows at boot and print MX8TEST lines */
#endif
#if MX8_SELFTEST
uint32_t mx8_selftest(void);   /* returns the largest |output - expected| in 1/128 */
#endif

#endif
