/**
 * @file    ecg_wavelet_emg.h
 * @brief   [emg-db6] Streaming db6 wavelet denoiser for muscle (EMG) noise, constant delay.
 *
 * Every 16 samples the last 96 samples are decomposed with db6 (2 levels, periodic), the detail
 * coefficients are shrunk with a non-negative garrote at the universal threshold (noise sigma per level
 * from the median absolute deviation, smoothed over blocks), and the window is rebuilt. The 16 samples
 * that sit 24 samples before the window end are kept, so every output sample is exact-interior and the
 * delay is constant: ECG_WAVELET_DELAY = 40 samples (312.5 ms). QRS complexes (+-7 samples around a
 * slope peak) pass through untouched. The same delay is applied to the bypass path, so switching EMG
 * on/off never jumps in time. Model and evaluation: gpx_compile/analysis/wavelet_emg_model.py.
 */
#ifndef ECG_WAVELET_EMG_H
#define ECG_WAVELET_EMG_H

#include <stdint.h>

#ifdef USE_DB4_FAST
#define ECG_WAVELET_N      32U
#define ECG_WAVELET_HOP    8U
#define ECG_WAVELET_RIGHT  8U
#define ECG_WAVELET_DELAY  (ECG_WAVELET_RIGHT + ECG_WAVELET_HOP)   /* 16 samples = 125 ms */
#define ECG_WAVELET_RING   32U
#else
#define ECG_WAVELET_N      96U
#define ECG_WAVELET_HOP    16U
#define ECG_WAVELET_RIGHT  24U
#define ECG_WAVELET_DELAY  (ECG_WAVELET_RIGHT + ECG_WAVELET_HOP)   /* 40 samples = 312.5 ms */
#define ECG_WAVELET_RING   64U
#endif

typedef struct {
    float win[ECG_WAVELET_N];
    float raw[ECG_WAVELET_RING];
    float den[ECG_WAVELET_RING];
    uint8_t prot[ECG_WAVELET_RING];
    float sig[2];
    float thr_q, x1;
    uint32_t t, last_q, prot_until;
    uint16_t fill;
    uint8_t have_sig, started;
} ecg_wavelet_t;

void ecg_wavelet_reset(ecg_wavelet_t *w);
/* Push one sample y; returns the sample from ECG_WAVELET_DELAY samples ago, unprocessed (*bypass)
 * and denoised (return value). */
float ecg_wavelet_step(ecg_wavelet_t *w, float y, float *bypass);
/* Boot self-test: out = {rms(denoised - bypass), y[200], y[400]} for a fixed test signal */
void  ecg_wavelet_selftest(float out[3]);

#endif
