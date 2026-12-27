/* [noise-inject] Smooth, realistic ECG test noise generator (PC command N,1 / N,0).
 * Safe boot default: OFF (N,0) so real-electrode captures are never polluted unless requested.
 *
 * Smoothly crossfades every component & attack-decay envelope (zero sudden DC steps or spikes):
 *   PLI  50 Hz THOROUGH & PERSISTENT mains hum (0.30-0.46 x R, +/-0.10 Hz grid drift + slow envelope)
 *   BW   Practical random dual-frequency respiratory wander (0.12-0.30 & 0.28-0.44 Hz) + slow walk
 *   EMG  Bursty random muscle contractions (MIT-BIH NSTDB em table x smooth contraction envelope)
 *   MA   Smooth intermittent non-stationary motion swells (MIT-BIH NSTDB ma table + smooth bump)
 * R = running estimate of this person's R-wave height (block max - mean of clean signal).
 */
#include "ecg_test_noise.h"
#include "ecg_noise_tables.h"
#include <math.h>

#define FS            128.0f
#define SCENE_SAMPLES 768U          /* 6 s */
#define R_BLOCK       128U          /* 1 s R-height tracker */
#define TWO_PI        6.2831853f
#define FADE_STEP     (1.0f / 96.0f) /* ~0.75 s smooth fade */

static bool     s_on = false;       /* Safe default: real electrodes only until N,1 */
static uint8_t  s_scene = 0U;
static uint32_t s_n = 0U, s_rng = 0x1234567U;
static float    s_r_est = 1600.0f, s_blk_max = -1e9f, s_blk_sum = 0.0f;
static uint32_t s_blk_n = 0U;
static bool     s_r_init = false;

/* Smooth per-component gains (prevents abrupt scene-switch jumps) */
static float    s_g_master = 0.0f;
static float    s_g_pli = 0.0f, s_g_bw = 0.0f, s_g_emg = 0.0f, s_g_ma = 0.0f;

/* PLI: thorough, persistent 50 Hz mains interference */
static float    s_pli_rms = 0.36f, s_pli_tgt = 0.36f, s_pli_ph = 0.0f;

/* BW: dual-sine respiratory wander + slow impedance random walk */
static float    s_bw_f1 = 0.21f, s_bw_f2 = 0.34f, s_bw_rms = 0.30f, s_bw_tgt = 0.30f;
static float    s_bw_p1 = 0.0f, s_bw_p2 = 0.0f, s_drift = 0.0f;

/* EMG: random bursty active/quiet contraction envelope */
static float    s_emg_base = 0.11f, s_emg_env = 0.0f, s_emg_tgt = 0.0f;
static int32_t  s_emg_tmr = 0;
static uint32_t s_em_i = 0U;

/* MA: smooth intermittent non-stationary motion bursts (attack-decay, zero step cliffs) */
static float    s_ma_rms = 0.26f, s_ma_env = 0.0f, s_ma_env_tgt = 0.0f;
static float    s_ma_bump = 0.0f, s_ma_bump_tgt = 0.0f;
static int32_t  s_ma_tmr = 0;
static uint32_t s_ma_i = 0U;

static bool     s_scene_dirty = false;

static uint32_t rnd(void) { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 17; s_rng ^= s_rng << 5; return s_rng; }
static float    urand(void) { return (float)(rnd() & 0xFFFFU) / 65535.0f; }
static float    nrand(void) { float s = 0.0f; for (int i = 0; i < 4; ++i) s += urand(); return (s - 2.0f) * 1.732f; }

static float slew(float cur, float tgt, float step)
{
    if (cur < tgt) { cur += step; return (cur > tgt) ? tgt : cur; }
    if (cur > tgt) { cur -= step; return (cur < tgt) ? tgt : cur; }
    return cur;
}

static void new_scene(void)
{
    /* PLI is thorough and persistent whenever N,1 is on; BW, EMG, MA vary randomly & practically */
    uint8_t m = NOISE_BIT_PLI;
    if ((rnd() % 100U) < 55U) m |= NOISE_BIT_BW;
    if ((rnd() % 100U) < 50U) m |= NOISE_BIT_EMG;
    if ((rnd() % 100U) < 45U) m |= NOISE_BIT_MA;
    s_scene    = m;

    s_pli_tgt  = 0.30f + 0.16f * urand();
    s_bw_f1    = 0.12f + 0.16f * urand();
    s_bw_f2    = 0.26f + 0.16f * urand();
    s_bw_tgt   = 0.22f + 0.24f * urand();
    s_emg_base = 0.08f + 0.10f * urand();
    s_ma_rms   = 0.22f + 0.20f * urand();
    if (s_g_emg < 0.01f) { s_emg_tmr = 0; s_em_i = rnd() % NOISE_TABLE_LEN; }
    if (s_g_ma  < 0.01f) { s_ma_tmr  = (int32_t)(32U + (rnd() % 128U)); s_ma_i = rnd() % NOISE_TABLE_LEN; }
}

void ecg_test_noise_enable(bool on)
{
    if (on && !s_on) {
        s_n = 0U;
        new_scene();
    }
    if (on != s_on) s_scene_dirty = true;
    s_on = on;
    if (!on) s_scene = 0U;
}

bool    ecg_test_noise_enabled(void) { return s_on; }
uint8_t ecg_test_noise_scene(void)   { return s_on ? s_scene : 0U; }

uint8_t ecg_test_noise_add(int16_t *q15)
{
    float x = (float)(*q15);
    if (x > s_blk_max) s_blk_max = x;
    s_blk_sum += x;
    if (++s_blk_n == R_BLOCK) {
        float mu = s_blk_sum / (float)R_BLOCK;
        float r  = s_blk_max - mu;
        if (r > 150.0f && r < 28000.0f) { s_r_est = s_r_init ? (0.7f * s_r_est + 0.3f * r) : r; s_r_init = true; }
        s_blk_max = -1e9f; s_blk_sum = 0.0f; s_blk_n = 0U;
    }

    uint8_t ret = 0U;
    if (s_scene_dirty) {
        s_scene_dirty = false;
        ret |= NOISE_RET_SCENE;   /* NO abrupt DC offset jump! Smooth ramp instead */
    }

    /* Master fade in/out: fades cleanly to 0 when N,0 is sent */
    s_g_master = slew(s_g_master, s_on ? 1.0f : 0.0f, 1.0f / 64.0f);
    if (!s_on && s_g_master <= 0.0f) {
        s_g_pli = s_g_bw = s_g_emg = s_g_ma = 0.0f;
        s_drift = 0.0f; s_emg_env = 0.0f; s_ma_env = 0.0f; s_ma_bump = 0.0f;
        return ret;
    }

    if (s_on && s_n != 0U && (s_n % SCENE_SAMPLES) == 0U) { new_scene(); ret |= NOISE_RET_SCENE; }

    /* Smoothly ramp each noise type gain so scenes glide in and out with zero sudden jumps */
    s_g_pli = slew(s_g_pli, (s_scene & NOISE_BIT_PLI) ? 1.0f : 0.0f, FADE_STEP);
    s_g_bw  = slew(s_g_bw,  (s_scene & NOISE_BIT_BW)  ? 1.0f : 0.0f, FADE_STEP);
    s_g_emg = slew(s_g_emg, (s_scene & NOISE_BIT_EMG) ? 1.0f : 0.0f, FADE_STEP);
    s_g_ma  = slew(s_g_ma,  (s_scene & NOISE_BIT_MA)  ? 1.0f : 0.0f, FADE_STEP);

    const float R = s_r_est;
    const float t = (float)s_n / FS;
    float y = 0.0f;

    /* 1. BW: random respiratory wander + slow skin-impedance random walk */
    if (s_g_bw > 0.0f) {
        s_bw_rms += 0.01f * (s_bw_tgt - s_bw_rms);
        s_bw_p1 += TWO_PI * s_bw_f1 / FS; if (s_bw_p1 > TWO_PI) s_bw_p1 -= TWO_PI;
        s_bw_p2 += TWO_PI * s_bw_f2 / FS; if (s_bw_p2 > TWO_PI) s_bw_p2 -= TWO_PI;
        s_drift = 0.996f * s_drift + 0.015f * nrand();
        if (s_drift > 0.7f) s_drift = 0.7f;
        if (s_drift < -0.7f) s_drift = -0.7f;
        y += s_g_bw * R * s_bw_rms * (0.75f * sinf(s_bw_p1) + 0.35f * sinf(s_bw_p2) + s_drift);
    }

    /* 2. PLI: thorough, persistent 50 Hz mains hum with mild grid drift & gentle modulation */
    if (s_g_pli > 0.0f) {
        s_pli_rms += 0.02f * (s_pli_tgt - s_pli_rms);
        float f_pli = 50.0f + 0.10f * sinf(TWO_PI * 0.07f * t);
        s_pli_ph += TWO_PI * f_pli / FS; if (s_pli_ph > TWO_PI) s_pli_ph -= TWO_PI;
        float env = 0.92f + 0.10f * sinf(TWO_PI * 0.13f * t);
        y += s_g_pli * R * s_pli_rms * env * 1.41421f * sinf(s_pli_ph);
    }

    /* 3. EMG: smooth contraction envelope over real MIT-BIH em table */
    if (s_g_emg > 0.0f) {
        if (s_emg_tmr <= 0) {
            if (urand() < 0.58f) { /* Active contraction burst: 0.5 - 2.0 s */
                s_emg_tgt = s_emg_base * (0.75f + 0.85f * urand());
                s_emg_tmr = (int32_t)(64U + (rnd() % 192U));
            } else {               /* Quiet muscle rest: 0.5 - 1.6 s */
                s_emg_tgt = s_emg_base * (0.12f + 0.18f * urand());
                s_emg_tmr = (int32_t)(64U + (rnd() % 140U));
            }
        }
        s_emg_tmr--;
        s_emg_env = 0.95f * s_emg_env + 0.05f * s_emg_tgt;
        y += s_g_emg * R * s_emg_env * ((float)g_noise_em[s_em_i] / 4096.0f);
        if (++s_em_i >= NOISE_TABLE_LEN) s_em_i = 0U;
    }

    /* 4. MA: smooth attack-decay motion swells (zero instant step spikes) */
    if (s_g_ma > 0.0f) {
        if (s_ma_tmr <= 0) {
            s_ma_env_tgt  = s_ma_rms * (0.85f + 0.95f * urand());
            s_ma_bump_tgt = R * (0.30f * (urand() - 0.5f));
            s_ma_tmr      = (int32_t)(192U + (rnd() % 320U)); /* 1.5 - 4.0 s between swells */
        }
        s_ma_tmr--;
        s_ma_env_tgt  = 0.985f * s_ma_env_tgt + 0.015f * (0.15f * s_ma_rms);
        s_ma_env     += 0.06f * (s_ma_env_tgt - s_ma_env);
        s_ma_bump_tgt *= 0.986f;
        s_ma_bump    += 0.06f * (s_ma_bump_tgt - s_ma_bump);
        y += s_g_ma * (R * s_ma_env * ((float)g_noise_ma[s_ma_i] / 4096.0f) + s_ma_bump);
        if (++s_ma_i >= NOISE_TABLE_LEN) s_ma_i = 0U;
    }

    s_n++;
    float v = x + s_g_master * y;
    if (v > 32767.0f)  v = 32767.0f;
    if (v < -32768.0f) v = -32768.0f;
    *q15 = (int16_t)v;
    return ret;
}
