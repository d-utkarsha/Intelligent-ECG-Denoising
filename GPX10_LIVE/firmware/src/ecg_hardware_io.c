/**
 * @file    ecg_hardware_io.c
 * @brief   Ambient Scientific GPX10PRO (Cranium CRTPRO) peripheral & power bindings
 */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include "ecg_hardware_io.h"

#ifndef HOST_UNIT_TEST
#include "data_types.h"
#include "hwreg.h"
#include "sys_clk.h"
#include "tm_buffer.h"
#include "sar_adc.h"
#include "ai_core.h"
#include "fft.h"
#include "gpio.h"
#include "low_power.h"
#include "trace.h"
#include "uart.h"
#include "i2c_mc3419.h"

static SYS_CLK g_sys_clk;
static TM_BUFFER g_tm_buf;
static SADC g_sadc;
static GPIO g_gpio;
static I2C_SENSOR_MC3419 g_mc3419;
static U32 g_sys_core_clk = GPX10_EXT_REF_CLK_HZ;
static bool g_imu_ready = false;
static uint8_t g_imu_kind = 0U; /* 0=none, 1=U11 MC3419 (0x4C), 2=U9 MXC6655XA (0x15) */
static uint32_t g_imu_diag = 0U;
static uint16_t g_ch6_min16 = 0U;
static uint16_t g_ch6_max16 = 0U;
static uint8_t  g_ch6_pga_mode = 1U; /* 0=1x PGA, 1=0.5x PGA (default), 2=0.25x PGA (single-ended->diff for JP3 2-3) */
static U8       s_sadc_cfg_ch = 0xFFU;
static uint8_t  s_sadc_cfg_pga = 0xFFU;

/* Non-blocking 9600-baud TX ring buffer feeding UART1 hardware FIFO inside 128 Hz SysTick */
#define CRTPRO_TX_RING_SZ 512U
static uint8_t  g_tx_ring[CRTPRO_TX_RING_SZ];
static uint16_t g_tx_head = 0U;
static uint16_t g_tx_tail = 0U;

void crtpro_uart_tx_drain(void)
{
    volatile UART_Reg *u = (volatile UART_Reg *)HWREG_ARM_UART_REG_BASE;
    while (g_tx_tail != g_tx_head && (u->status_reg_bits.outfifo_full == 0U)) {
        u->wr_fifo = (U32)g_tx_ring[g_tx_tail];
        u->ctrl_reg_bits.wr_outfifo = 1U;
        u->ctrl_reg_bits.wr_outfifo = 0U;
        g_tx_tail = (uint16_t)((g_tx_tail + 1U) % CRTPRO_TX_RING_SZ);
    }
}

static void crtpro_uart_tx_push_bytes(const char *s, int len)
{
    if (!s || len <= 0) return;
    for (int i = 0; i < len; ++i) {
        uint16_t next = (uint16_t)((g_tx_head + 1U) % CRTPRO_TX_RING_SZ);
        if (next == g_tx_tail) {
            crtpro_uart_tx_drain();
            next = (uint16_t)((g_tx_head + 1U) % CRTPRO_TX_RING_SZ);
            if (next == g_tx_tail) break;
        }
        g_tx_ring[g_tx_head] = (uint8_t)s[i];
        g_tx_head = next;
    }
    crtpro_uart_tx_drain();
}

static void crtpro_uart_tx_printf(const char *fmt, ...)
{
    char tmp[224];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) {
        if (n >= (int)sizeof(tmp)) n = (int)sizeof(tmp) - 1;
        crtpro_uart_tx_push_bytes(tmp, n);
    }
}

static void crtpro_i2c_init_once(void)
{
    I2C_Reg *reg = (I2C_Reg *)HWREG_I2C_REG_BASE;
    reg->I2c_Clk_Div_Reg = 0x0AU;
    reg->Status_Reg_Bits.NO_ACK_STATUS = 0x3U;
}

static bool crtpro_i2c_write_bytes_wait(uint8_t slave_addr8, const uint8_t *buf, uint8_t len, uint32_t post_delay)
{
    I2C_Reg *reg = (I2C_Reg *)HWREG_I2C_REG_BASE;
    if (!buf || len == 0U || len > 8U) return false;
    reg->Ctrl_Reg_Bits.REPEAT_START = 0U;
    reg->Ctrl_Reg_Bits.SLAVE_ADDR = (U32)slave_addr8;
    reg->Ctrl_Reg_Bits.LENGTH = (U32)len;
    for (uint8_t i = 0U; i < len; ++i) {
        *((U8 *)&reg->Tx_Data_Reg) = buf[i];
    }
    reg->I2c_Begin_Trans_Reg = 0x1U;
    reg_delay(post_delay);
    for (volatile uint32_t t = 0U; t < 20000U; ++t) {
        if (reg->I2c_Begin_Trans_Reg == 0U) {
            break;
        }
    }
    bool acked = false;
    for (volatile uint32_t t = 0U; t < 4000U; ++t) {
        if (reg->Status_Reg_Bits.NO_ACK_STATUS == 0x3U) {
            acked = true;
            break;
        }
    }
    reg->Status_Reg_Bits.NO_ACK_STATUS = 0x3U;
    return acked;
}

static uint8_t crtpro_i2c_raw_reg_read(uint8_t slave_addr8, uint8_t reg_addr, uint32_t tx_delay, uint32_t rx_delay, uint32_t *out_sts)
{
    I2C_Reg *reg = (I2C_Reg *)HWREG_I2C_REG_BASE;
    for (uint8_t d = 0U; d < 16U && (reg->Rx_Fifo_Status_Reg_Bits.EMPTY == 0U); ++d) {
        (void)ahb_read_i2c_reg8((U32)&reg->Rx_Data_Reg);
    }
    (void)crtpro_i2c_write_bytes_wait(slave_addr8, &reg_addr, 1U, tx_delay);

    reg->Ctrl_Reg_Bits.REPEAT_START = 0U;
    reg->Ctrl_Reg_Bits.SLAVE_ADDR = (U32)(slave_addr8 | 0x01U);
    reg->Ctrl_Reg_Bits.LENGTH = 1U;
    reg->I2c_Begin_Trans_Reg = 0x1U;
    reg_delay(rx_delay);
    for (volatile uint32_t t = 0U; t < 20000U; ++t) {
        if (reg->I2c_Begin_Trans_Reg == 0U && reg->Rx_Fifo_Status_Reg_Bits.EMPTY == 0U) {
            break;
        }
    }
    if (out_sts) {
        *out_sts = (reg->Rx_Fifo_Status_Reg_Bits.EMPTY ? 0x8U : 0x0U) | (uint32_t)(reg->Status_Reg & 0x07U);
    }
    U32 rx32 = reg->Rx_Data_Reg;
    uint8_t val = (uint8_t)(rx32 & 0xFFU);
    if (val == 0U && rx32 != 0U) {
        val = (uint8_t)((rx32 >> 24) | (rx32 >> 16) | (rx32 >> 8));
    }
    reg->Status_Reg_Bits.NO_ACK_STATUS = 0x3U;
    return val;
}

bool crtpro_is_imu_ready(void)
{
    return g_imu_ready;
}

void crtpro_read_lead_off(bool *out_lo_plus, bool *out_lo_minus)
{
    bool lp = (GPIO_Read((GPIO_PINS)ECG_GPIO_LO_PLUS) != 0U);
    bool lm = (GPIO_Read((GPIO_PINS)ECG_GPIO_LO_MINUS) != 0U);
    if (out_lo_plus) *out_lo_plus = lp;
    if (out_lo_minus) *out_lo_minus = lm;
}

static uint8_t crtpro_pack_status_mask(uint8_t filter_mask)
{
    bool lp = false, lm = false;
    crtpro_read_lead_off(&lp, &lm);
    return (uint8_t)((filter_mask & 0x3FU) | (lp ? ECG_MASK_BIT_LO_PLUS : 0U) | (lm ? ECG_MASK_BIT_LO_MINUS : 0U));
}

void crtpro_emit_ready_banner(void)
{
    bool lp = false, lm = false;
    crtpro_read_lead_off(&lp, &lm);
    U32 gpio_in = 0U;
    HWREG_READ32(HWREG_GPIO_ADDR_OFFSET, gpio_in);
    TRACE_Printf(
        "CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FS=%u,TXFS=%u,IMU=%u,DIAG=0x%06lX,LO=%u%u,GPIO=0x%04X,CH6=0x%04X..0x%04X/G%u\r\n",
        ECG_FS_HZ,
        ECG_TX_FS_HZ,
        g_imu_ready ? 1U : 0U,
        (unsigned long)(g_imu_diag & 0xFFFFFFUL),
        lp ? 1U : 0U,
        lm ? 1U : 0U,
        (unsigned int)(gpio_in & 0xFFFFU),
        (unsigned int)g_ch6_min16,
        (unsigned int)g_ch6_max16,
        (unsigned int)g_ch6_pga_mode
    );
}

void crtpro_queue_ready_banner(void)
{
    bool lp = false, lm = false;
    crtpro_read_lead_off(&lp, &lm);
    U32 gpio_in = 0U;
    HWREG_READ32(HWREG_GPIO_ADDR_OFFSET, gpio_in);
    crtpro_uart_tx_printf(
        "CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FS=%u,TXFS=%u,IMU=%u,DIAG=0x%06lX,LO=%u%u,GPIO=0x%04X,CH6=0x%04X..0x%04X/G%u\r\n",
        ECG_FS_HZ,
        ECG_TX_FS_HZ,
        g_imu_ready ? 1U : 0U,
        (unsigned long)(g_imu_diag & 0xFFFFFFUL),
        lp ? 1U : 0U,
        lm ? 1U : 0U,
        (unsigned int)(gpio_in & 0xFFFFU),
        (unsigned int)g_ch6_min16,
        (unsigned int)g_ch6_max16,
        (unsigned int)g_ch6_pga_mode
    );
}

/* Prototype is commented out in SDK ai_core.h even though defined in ai_core.c */
extern void AI_CORE_LoadMicroCode(U32* p_ucode, U32 size, HWREG_CORE_TYPE core);

/* Microcode mux selectors: bits [31:28] = 0xD selects SAR-ADC input MUX channel */
static U32 g_ucode_ch6_ecg[]   = { 0x00000000U, 0xD0000006U, 0x00000000U, 0x00000000U };
static U32 g_ucode_ch5_optic[] = { 0x00000000U, 0xD0000005U, 0x00000000U, 0x00000000U };

void crtpro_hw_init(void)
{
    U32 ref_clk = GPX10_EXT_REF_CLK_HZ;
    U32 master_clk = GPX10_EXT_REF_CLK_HZ;
    g_sys_core_clk = GPX10_EXT_REF_CLK_HZ;
    U32 hclk_div1 = master_clk / (2U * g_sys_core_clk);

    /* Requires Cranium CRTPRO clock jumpers JP5 (1-2) and JP11 (1-2) for 1 MHz */
    SYS_CLK_Init(&g_sys_clk, EXTERNAL_CLK, ref_clk, master_clk);
    SYS_CLK_SelectClockSource(HCLK, EXTERNAL_CLK);
    SYS_CLK_SetClockDivider(HCLK, hclk_div1, 0);
    HWREG_WRITE32(0x3A8000F4, 0x0000000AU);

    TRACE_Init(g_sys_core_clk);
    TRACE_Printf("CRTPRO_BOOT,CLK=%lu\r\n", (unsigned long)g_sys_core_clk);

    GPIO_Init(&g_gpio);
    /* Configure inputs BEFORE outputs because SDK GPIO_Configure caches *DATA on input setup */
    GPIO_Configure((GPIO_PINS)ECG_GPIO_LO_PLUS,     GPIO_INPUT,  GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)ECG_GPIO_LO_MINUS,    GPIO_INPUT,  GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_HEARTBEAT_LD0, GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_BW_DS4_LD1,    GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_PLI_DS3_LD2,   GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_MA_DS2_LD3,    GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Set((GPIO_PINS)LED_GPIO_BW_DS4_LD1);

    TM_BUFFER_Init(&g_tm_buf, AON);
    FFT_INIT(FFT_SQUARE_RIGHT_SHIFT_0, ENABLE_FFT_SQUARE, ENABLE_FFT_SATURATION, DISABLE_FFT_SATURATION_MSB, AON);

    /* Clean I2C probe WITHOUT prior NACKing address (avoids stranded TX FIFO byte) */
    crtpro_i2c_init_once();
    HWREG_DELAY(1500);
    TRACE_Printf("CRTPRO_IMU_PROBE\r\n");

    uint32_t sts_mxc = 0U;
    uint32_t sts_mc = 0U;
    /* 1. Wake U9 MXC6655XA (0x15) into +/-2g active mode first, then read Device ID (0x0F) & ZOUT (0x07) */
    U8 mxc_cfg[2] = { 0x0DU, 0x00U };
    bool wr_mxc = crtpro_i2c_write_bytes_wait((uint8_t)(0x15U << 1), mxc_cfg, 2U, 5000U);
    HWREG_DELAY(5000);
    uint8_t mxc_id = crtpro_i2c_raw_reg_read((uint8_t)(0x15U << 1), 0x0FU, 5000U, 1500U, &sts_mxc);
    uint8_t mxc_z  = crtpro_i2c_raw_reg_read((uint8_t)(0x15U << 1), 0x07U, 5000U, 1500U, NULL);
    uint8_t mc_id  = 0U;

    if (((sts_mxc & 0x08U) == 0U) && (((mxc_id & 0x3FU) == 0x02U) || ((mxc_id & 0x3FU) == 0x03U) || (mxc_z != 0x00U && mxc_z != 0xFFU))) {
        g_imu_ready = true;
        g_imu_kind = 2U;
        TRACE_Printf("CRTPRO_IMU_MXC6655,ID=0x%02X\r\n", mxc_id);
    } else {
        /* 2. Fallback probe U11 MC3419 (0x4C) Product Code reg 0x18 == 0xA4 */
        mc_id = crtpro_i2c_raw_reg_read((uint8_t)MC3419_SLAVE_ADDR, (uint8_t)I2C_SENSOR_MC3419_REG_PROD, 5000U, 1500U, &sts_mc);
        if (((sts_mc & 0x08U) == 0U) && mc_id == 0xA4U) {
            I2C_SENSOR_MC3419_Init(&g_mc3419, MC3419_SLAVE_ADDR, 0x0AU, I2C_SENSOR_MC3419_RANGE_2G, I2C_SENSOR_MC3419_SR_50Hz);
            g_imu_ready = true;
            g_imu_kind = 1U;
            TRACE_Printf("CRTPRO_IMU_MC3419,ID=0x%02X\r\n", mc_id);
        } else {
            g_imu_ready = false;
            g_imu_kind = 0U;
            TRACE_Printf("CRTPRO_IMU_NACK\r\n");
        }
    }
    g_imu_diag = (((uint32_t)mxc_id) << 16)
        | (((uint32_t)(mxc_z ? mxc_z : mc_id)) << 8)
        | (wr_mxc ? 0x40UL : 0UL)
        | ((uint32_t)(sts_mxc & 0x0FUL));

    GPIO_Clear((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    crtpro_emit_ready_banner();
}

void crtpro_low_power_enter_idle(bool enable_fft_clk)
{
    /* Deterministic inter-hop pacing (keeps SRAM/AON peripherals alive for continuous COM7 stream) */
    (void)enable_fft_clk;
    HWREG_DELAY(100);
}

void crtpro_low_power_exit_idle(void)
{
}

static uint32_t s_syst_period = 8000UL;

void crtpro_systick_init_128hz(void)
{
    volatile uint32_t *const syst_csr = (volatile uint32_t *)0xE000E010UL;
    volatile uint32_t *const syst_rvr = (volatile uint32_t *)0xE000E014UL;
    volatile uint32_t *const syst_cvr = (volatile uint32_t *)0xE000E018UL;
    s_syst_period = g_sys_core_clk / ECG_FS_HZ;
    if (s_syst_period < 2048UL) s_syst_period = 8000UL;
    *syst_csr = 0UL;
    *syst_rvr = s_syst_period - 1UL;
    *syst_cvr = 0UL;
    *syst_csr = 0x05UL;
}

void crtpro_systick_wait_tick_and_drain_tx(void)
{
    volatile uint32_t *const syst_csr = (volatile uint32_t *)0xE000E010UL;
    while ((*syst_csr & 0x00010000UL) == 0UL) {
        crtpro_uart_tx_drain();
    }
}

static void crtpro_configure_sadc_if_needed(U8 adc_ch, const U32 *ucode, uint8_t pga_mode)
{
    if (s_sadc_cfg_ch == adc_ch && s_sadc_cfg_pga == pga_mode) {
        return;
    }
    SADC_PGA_OPTION pga_opt = BYPASS;
    PGA_GAIN_VALUES pga_val = Bypass;
    if (adc_ch == ADC_CHANNEL_6) {
        /* CRTPRO Sheet 1 16(a) "With PGA" (JP3=2-3, JP4=OPEN): PGA converts single-ended INP to differential */
        pga_opt = PGA_GAIN;
        if (pga_mode == 0U) {
            pga_val = SEN_GAIN_1;
        } else if (pga_mode == 1U) {
            pga_val = SEN_GAIN_0_5;
        } else {
            pga_val = SEN_GAIN_0_25;
        }
    }
    SADC_DISABLE();
    AI_CORE_OFF(AON);
    AI_CORE_LoadMicroCode((U32 *)ucode, 4U, AON);
    TM_BUFFER_AllocateBufferForInputChannel(&g_tm_buf, adc_ch, 0x00U, 12U, 4U, pga_val);
    SADC_INIT((&g_sadc), OFFSET_BINARY, pga_opt);
    SADC_CLOCK(g_sys_core_clk, EXTERNAL_CLK, GPX10_SADC_CLK_HZ, GPX10_TMBUFF_CLK_HZ);
    HWREG_DELAY(1600U); /* Allow PGA/VCM reference to settle cleanly once on mode change */
    s_sadc_cfg_ch = adc_ch;
    s_sadc_cfg_pga = pga_mode;
}

int16_t crtpro_sadc_sample_one_q15(uint8_t mux_ch, uint16_t *out_raw16)
{
    static uint16_t s_last_good16 = 32768U;
    const U8 adc_ch = (mux_ch == CRTPRO_MUX_CH_OPTIC_U154) ? ADC_CHANNEL_5 : ADC_CHANNEL_6;
    const U32 *ucode = (mux_ch == CRTPRO_MUX_CH_OPTIC_U154) ? &g_ucode_ch5_optic[0] : &g_ucode_ch6_ecg[0];
    const uint8_t pga_mode = (adc_ch == ADC_CHANNEL_6) ? g_ch6_pga_mode : 0U;
    const U32 n_slots = 12U; /* 8 settle + 4 averaged slots @ 8 kHz = 1.5 ms */
    const U32 sentinel16 = 0xA5A5UL;

    PGA_GAIN_VALUES pga_val = Bypass;
    if (adc_ch == ADC_CHANNEL_6) {
        if (pga_mode == 0U) pga_val = SEN_GAIN_1;
        else if (pga_mode == 1U) pga_val = SEN_GAIN_0_5;
        else pga_val = SEN_GAIN_0_25;
    }

    crtpro_configure_sadc_if_needed(adc_ch, ucode, pga_mode);

    TM_BUFFER_WriteData(&g_tm_buf, 0x00U, n_slots + 2U, sentinel16);
    TM_BUFFER_AllocateBufferForInputChannel(&g_tm_buf, adc_ch, 0x00U, n_slots, 4U, pga_val);

    volatile uint32_t *const syst_cvr = (volatile uint32_t *)0xE000E018UL;
    uint32_t t0 = *syst_cvr;
    uint32_t min_ticks = (uint32_t)((g_sys_core_clk * 16UL) / 10000UL); /* 1.6 ms */
    uint32_t max_ticks = (uint32_t)((g_sys_core_clk * 35UL) / 10000UL); /* 3.5 ms ceiling */
    if (min_ticks < 1200UL) min_ticks = 1600UL;
    if (max_ticks < 2800UL) max_ticks = 3500UL;

    SADC_ENABLE();
    AI_CORE_ON(AON);
    for (;;) {
        crtpro_uart_tx_drain();
        uint32_t t1 = *syst_cvr;
        uint32_t elapsed = (t0 >= t1) ? (t0 - t1) : (t0 + (s_syst_period - t1));
        U32 last_slot = sentinel16;
        HWREG_READ32((HWREG_TM_BUFFER_MEMORY_BASE_ADDR + ((n_slots - 1U) * 4U)), last_slot);
        /* TM_BUFFER RAM is 16-bit wide: ALWAYS mask & 0xFFFFU against sentinel16 */
        if (elapsed >= min_ticks && (last_slot & 0xFFFFU) != sentinel16) break;
        if (elapsed >= max_ticks) break;
    }
    SADC_DISABLE();
    AI_CORE_OFF(AON);

    int32_t acc = 0;
    int32_t valid = 0;
    for (U32 s = 8U; s < n_slots; ++s) {
        U32 raw32 = sentinel16;
        HWREG_READ32((HWREG_TM_BUFFER_MEMORY_BASE_ADDR + (s * 4U)), raw32);
        U32 v16 = (raw32 & 0xFFFFU);
        if (v16 != sentinel16) {
            acc += (int32_t)v16;
            valid++;
        }
    }
    int32_t avg16 = (valid > 0) ? ((acc + (valid >> 1)) / valid) : (int32_t)s_last_good16;
    if (valid > 0) s_last_good16 = (uint16_t)avg16;
    if (out_raw16) *out_raw16 = (uint16_t)avg16;
    return (int16_t)(avg16 - 32768);
}

void crtpro_sadc_update_pga_range(uint16_t min16, uint16_t max16)
{
    g_ch6_min16 = min16;
    g_ch6_max16 = max16;
    /* Engage PGA 0.5x/0.25x ONLY on full-block rail pin (never latch permanently on a transient peak) */
    if (min16 >= 64800U && g_ch6_pga_mode < 2U) {
        g_ch6_pga_mode++;
    } else if (max16 < 18000U && g_ch6_pga_mode > 0U) {
        g_ch6_pga_mode--;
    }
}

uint16_t crtpro_read_sadc_block_q15(uint8_t mux_ch, int16_t *out_q15, uint16_t count)
{
    if (!out_q15 || count == 0U) return 0U;
    crtpro_systick_init_128hz();
    uint16_t min16 = 0xFFFFU;
    uint16_t max16 = 0x0000U;
    for (uint16_t i = 0U; i < count; ++i) {
        uint16_t r16 = 0U;
        out_q15[i] = crtpro_sadc_sample_one_q15(mux_ch, &r16);
        if (r16 < min16) min16 = r16;
        if (r16 > max16) max16 = r16;
        if ((i + 1U) < count) {
            crtpro_systick_wait_tick_and_drain_tx();
        }
    }
    if (mux_ch == CRTPRO_MUX_CH_EXT_ECG_JP14) {
        crtpro_sadc_update_pga_range(min16, max16);
    }
    return count;
}

bool crtpro_read_imu_sample_mg(float *ax_mg, float *ay_mg, float *az_mg, float *dyn_rms_mg)
{
    static float prev_mag = 1000.0f;
    if (!g_imu_ready) {
        if (ax_mg) *ax_mg = 0.0f;
        if (ay_mg) *ay_mg = 0.0f;
        if (az_mg) *az_mg = 1000.0f;
        if (dyn_rms_mg) *dyn_rms_mg = 0.0f;
        return false;
    }
    float ax = 0.0f, ay = 0.0f, az = 1000.0f;
    if (g_imu_kind == 1U) {
        I2C_SENSOR_MC3419_acc_t acc;
        I2C_SENSOR_MC3419_GetAccelerationData(&acc);
        ax = acc.XAxis_g * 1000.0f;
        ay = acc.YAxis_g * 1000.0f;
        az = acc.ZAxis_g * 1000.0f;
    } else if (g_imu_kind == 2U) {
        U8 raw6[6] = {0};
        bool ok = true;
        for (uint8_t r = 0U; r < 6U; ++r) {
            uint32_t rx_sts = 0U;
            raw6[r] = crtpro_i2c_raw_reg_read((uint8_t)(0x15U << 1), (uint8_t)(0x03U + r), 600U, 600U, &rx_sts);
            if ((rx_sts & 0x08U) != 0U) {
                ok = false;
                break;
            }
        }
        if (ok) {
            int16_t rx = (int16_t)((((U16)raw6[0] << 8) | raw6[1])) >> 4;
            int16_t ry = (int16_t)((((U16)raw6[2] << 8) | raw6[3])) >> 4;
            int16_t rz = (int16_t)((((U16)raw6[4] << 8) | raw6[5])) >> 4;
            ax = ((float)rx / 1024.0f) * 1000.0f;
            ay = ((float)ry / 1024.0f) * 1000.0f;
            az = ((float)rz / 1024.0f) * 1000.0f;
        } else {
            g_imu_ready = false;
        }
    }
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    float dyn = fabsf(mag - prev_mag);
    prev_mag = 0.85f * prev_mag + 0.15f * mag;
    if (ax_mg) *ax_mg = ax;
    if (ay_mg) *ay_mg = ay;
    if (az_mg) *az_mg = az;
    if (dyn_rms_mg) *dyn_rms_mg = dyn;
    return true;
}

void crtpro_update_status_leds(uint32_t seq_id, uint8_t active_mask, ecg_feedback_state_t fb_state, bool sensor_active)
{
    (void)fb_state;
    /* LD0 -> ARM_GPIO_0: 1 Hz heartbeat; DS4/LD1 -> BW filter; DS2/LD3 -> MA/NLMS */
    if (seq_id & 0x40U) {
        GPIO_Set((GPIO_PINS)LED_GPIO_HEARTBEAT_LD0);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_HEARTBEAT_LD0);
    }
    if (active_mask & FILTER_BIT_BW) {
        GPIO_Set((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    }
    /* DS3 (ARM_GPIO_2): blinks actively whenever live AD8232 sensor data is read */
    if (sensor_active && (seq_id & 0x20U)) {
        GPIO_Set((GPIO_PINS)LED_GPIO_PLI_DS3_LD2);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_PLI_DS3_LD2);
    }
    if (active_mask & (FILTER_BIT_MA | FILTER_BIT_IMU_NLMS)) {
        GPIO_Set((GPIO_PINS)LED_GPIO_MA_DS2_LD3);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_MA_DS2_LD3);
    }
}

void crtpro_emit_telemetry_csv(
    uint32_t seq_id,
    int16_t raw_q15,
    int16_t filt_q15,
    const ecg_closed_loop_ctx_t *ctx)
{
    /* Compact low-overhead telemetry frame compatible with GPX10_LIVE/host/gpx10_live_core.py */
    TRACE_Printf(
        "ECG,%lu,%d,%d,0x%02X,%u,%.3f,%.3f,%.3f,%.3f,%.1f,%u\r\n",
        (unsigned long)seq_id,
        (int)raw_q15,
        (int)filt_q15,
        (unsigned int)ctx->active_mask,
        (unsigned int)ctx->fb_state,
        ctx->fused_probs.p_bw,
        ctx->fused_probs.p_emg,
        ctx->fused_probs.p_pli,
        ctx->fused_probs.p_ma,
        ctx->imu_rms_mg,
        (unsigned int)ctx->optic_raw
    );
}

void crtpro_emit_telemetry_batch_hex(
    uint32_t base_seq,
    const int16_t *raw_q15,
    const int16_t *filt_q15,
    uint16_t count,
    uint16_t stride,
    const ecg_closed_loop_ctx_t *ctx)
{
    /* Packed multi-sample hex telemetry (8 samples per line -> continuous 32 Hz stream @ 9600 baud) */
    if (!raw_q15 || !filt_q15 || !ctx || count == 0U || stride == 0U) return;
    TRACE_Printf(
        "ECGB,%lu,0x%02X,%u,%.2f,%.2f,%.2f,%.2f,%.1f,",
        (unsigned long)base_seq,
        (unsigned int)ctx->active_mask,
        (unsigned int)ctx->fb_state,
        ctx->fused_probs.p_bw,
        ctx->fused_probs.p_emg,
        ctx->fused_probs.p_pli,
        ctx->fused_probs.p_ma,
        ctx->imu_rms_mg
    );
    uint8_t first = 1U;
    for (uint16_t i = 0U; i < count; i = (uint16_t)(i + stride)) {
        uint16_t ru = (uint16_t)((int32_t)raw_q15[i] + 32768);
        uint16_t fu = (uint16_t)((int32_t)filt_q15[i] + 32768);
        TRACE_Printf("%s%04X:%04X", first ? "" : ";", (unsigned int)ru, (unsigned int)fu);
        first = 0U;
    }
    TRACE_Printf("\r\n");
}

void crtpro_queue_telemetry_batch_hex(
    uint32_t base_seq,
    const int16_t *raw_q15,
    const int16_t *filt_q15,
    uint16_t count,
    uint16_t stride,
    const ecg_closed_loop_ctx_t *ctx)
{
    if (!raw_q15 || !filt_q15 || !ctx || count == 0U || stride == 0U) return;
    crtpro_uart_tx_printf(
        "ECGB,%lu,0x%02X,%u,%.2f,%.2f,%.2f,%.2f,%.1f,",
        (unsigned long)base_seq,
        (unsigned int)ctx->active_mask,
        (unsigned int)ctx->fb_state,
        ctx->fused_probs.p_bw,
        ctx->fused_probs.p_emg,
        ctx->fused_probs.p_pli,
        ctx->fused_probs.p_ma,
        ctx->imu_rms_mg
    );
    uint8_t first = 1U;
    for (uint16_t i = 0U; i < count; i = (uint16_t)(i + stride)) {
        uint16_t ru = (uint16_t)((int32_t)raw_q15[i] + 32768);
        uint16_t fu = (uint16_t)((int32_t)filt_q15[i] + 32768);
        crtpro_uart_tx_printf("%s%04X:%04X", first ? "" : ";", (unsigned int)ru, (unsigned int)fu);
        first = 0U;
    }
    crtpro_uart_tx_push_bytes("\r\n", 2);
}

static uint8_t prob_to_u8(float p)
{
    if (p <= 0.0f) return 0U;
    if (p >= 1.0f) return 255U;
    return (uint8_t)(p * 255.0f + 0.5f);
}

void crtpro_queue_telemetry_bin16(
    uint32_t base_seq,
    const int16_t *raw_q15,
    const int16_t *filt_q15,
    uint16_t count,
    const ecg_closed_loop_ctx_t *ctx)
{
    if (!raw_q15 || !filt_q15 || !ctx || count == 0U || count > ECG_TX_PKT_SAMPLES) return;
    uint8_t pkt[17U + (ECG_TX_PKT_SAMPLES * 4U)];
    uint16_t idx = 0U;
    pkt[idx++] = ECG_PKT_SYNC_0;
    pkt[idx++] = ECG_PKT_SYNC_1;
    pkt[idx++] = ECG_PKT_TYPE_BIN16;
    pkt[idx++] = (uint8_t)count;
    pkt[idx++] = (uint8_t)(base_seq & 0xFFU);
    pkt[idx++] = (uint8_t)((base_seq >> 8) & 0xFFU);
    pkt[idx++] = (uint8_t)((base_seq >> 16) & 0xFFU);
    pkt[idx++] = (uint8_t)((base_seq >> 24) & 0xFFU);
    pkt[idx++] = crtpro_pack_status_mask(ctx->active_mask);
    pkt[idx++] = (uint8_t)ctx->fb_state;
    pkt[idx++] = prob_to_u8(ctx->fused_probs.p_bw);
    pkt[idx++] = prob_to_u8(ctx->fused_probs.p_emg);
    pkt[idx++] = prob_to_u8(ctx->fused_probs.p_pli);
    pkt[idx++] = prob_to_u8(ctx->fused_probs.p_ma);
    int32_t dmg = (int32_t)(ctx->imu_rms_mg * 10.0f);
    if (dmg > 32767) dmg = 32767;
    if (dmg < -32768) dmg = -32768;
    uint16_t dmg_u = (uint16_t)((int16_t)dmg);
    pkt[idx++] = (uint8_t)(dmg_u & 0xFFU);
    pkt[idx++] = (uint8_t)((dmg_u >> 8) & 0xFFU);
    for (uint16_t i = 0U; i < count; ++i) {
        uint16_t ru = (uint16_t)raw_q15[i];
        uint16_t fu = (uint16_t)filt_q15[i];
        pkt[idx++] = (uint8_t)(ru & 0xFFU);
        pkt[idx++] = (uint8_t)((ru >> 8) & 0xFFU);
        pkt[idx++] = (uint8_t)(fu & 0xFFU);
        pkt[idx++] = (uint8_t)((fu >> 8) & 0xFFU);
    }
    uint8_t crc = 0U;
    for (uint16_t k = 2U; k < idx; ++k) crc ^= pkt[k];
    pkt[idx++] = crc;
    crtpro_uart_tx_push_bytes((const char *)pkt, (int)idx);
}
#endif
