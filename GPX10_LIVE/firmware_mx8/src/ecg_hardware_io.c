/**
 * @file    ecg_hardware_io.c
 * @brief   Ambient Scientific GPX10PRO (Cranium CRTPRO) peripheral & power bindings
 */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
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
volatile uint32_t g_uart_fifo_depth = 0U;
volatile uint32_t g_tx_drop = 0U;          /* bytes dropped: TX ring full */
static volatile uint8_t s_in_isr = 0U;        /* [firmware_mx8] set while the sampler ISR runs */
static volatile uint8_t s_sadc_reconfigured = 0U;

/* Non-blocking 9600-baud TX ring buffer feeding UART1 hardware FIFO inside 128 Hz SysTick */
#define CRTPRO_TX_RING_SZ 512U
static volatile uint8_t g_tx_ring[CRTPRO_TX_RING_SZ];
static volatile uint16_t g_tx_head = 0U;
static volatile uint16_t g_tx_tail = 0U;

/* [firmware_mx8] Called from main AND from the sampler ISR (during its ADC wait, which is
 * most of the CPU time): IRQs are masked so the two never move g_tx_tail concurrently. */
/* Blocking: push the whole TX ring out (used before the 128 Hz loop starts, e.g. by the MX8 self-test). */
void crtpro_uart_tx_drain_all(void)
{
    while (g_tx_tail != g_tx_head) crtpro_uart_tx_drain();
}

/* [demo] Wait until the UART hardware FIFO is empty and its last byte has left the shift register.
 * Called before the HCLK boost: bytes still in the FIFO would otherwise go out at the boosted
 * (wrong) baud rate and be lost - seen as a truncated MX8TEST line and a corrupted packet per inference. */
void crtpro_uart_tx_flush_hw(void)
{
    volatile UART_Reg *u = (volatile UART_Reg *)HWREG_ARM_UART_REG_BASE;
    volatile uint32_t *const cyc = (volatile uint32_t *)0xE0001004UL;
    uint32_t t0 = *cyc;
    const uint32_t tmo = SystemCoreClock / 25U;                          /* 40 ms max */
    while (u->status_reg_bits.outfifo_empty == 0U && (*cyc - t0) < tmo) { }
    t0 = *cyc;
    const uint32_t one_char = (SystemCoreClock / ECG_TELEMETRY_BAUD) * 12U;       /* 10 bits + margin */
    while ((*cyc - t0) < one_char) { }
}

static volatile uint8_t s_tx_hold = 0U;   /* [emg-db6] set while HCLK (and so the baud divisor) is switched */
void crtpro_uart_tx_drain(void)
{
    if (s_tx_hold) return;
    volatile UART_Reg *u = (volatile UART_Reg *)HWREG_ARM_UART_REG_BASE;
    uint32_t pm;
    __asm volatile ("mrs %0, primask\n cpsid i" : "=r" (pm) :: "memory");
    while (g_tx_tail != g_tx_head && (u->status_reg_bits.outfifo_full == 0U)) {
        u->wr_fifo = (U32)g_tx_ring[g_tx_tail];
        u->ctrl_reg_bits.wr_outfifo = 1U;
        u->ctrl_reg_bits.wr_outfifo = 0U;
        g_tx_tail = (uint16_t)((g_tx_tail + 1U) % CRTPRO_TX_RING_SZ);
    }
    __asm volatile ("msr primask, %0" :: "r" (pm) : "memory");
}

/* [rt] UART receive. The hardware RX FIFO is small and the 1 MHz main loop can be busy for ~30 ms,
 * so the SysTick sampler ISR (every 7.8 ms) moves received bytes into a software ring;
 * crtpro_uart_rx_line() assembles command lines from it in the main loop. */
#define RX_RING 64U
static volatile uint8_t s_rx_ring[RX_RING];
static volatile uint8_t s_rx_head = 0U, s_rx_tail = 0U;

static void crtpro_uart_rx_pump(void)   /* IRQs masked by the caller */
{
    volatile UART_Reg *u = (volatile UART_Reg *)HWREG_ARM_UART_REG_BASE;
    for (uint8_t guard = 0U; guard < 32U && u->status_reg_bits.infifo_empty == 0U; ++guard) {
        uint8_t c = (uint8_t)(u->rd_fifo & 0xFFU);
        u->ctrl_reg_bits.rd_infifo = 1U;
        u->ctrl_reg_bits.rd_infifo = 0U;
        uint8_t nh = (uint8_t)((s_rx_head + 1U) & (RX_RING - 1U));
        if (nh != s_rx_tail) { s_rx_ring[s_rx_head] = c; s_rx_head = nh; }
    }
}

bool crtpro_uart_rx_line(char *buf, uint8_t cap)
{
    static char s_rx[48];
    static uint8_t s_n = 0U;
    {
        uint32_t pm;
        __asm volatile ("mrs %0, primask\n cpsid i" : "=r" (pm) :: "memory");
        crtpro_uart_rx_pump();
        __asm volatile ("msr primask, %0" :: "r" (pm) : "memory");
    }
    while (s_rx_tail != s_rx_head) {
        char c = (char)s_rx_ring[s_rx_tail];
        s_rx_tail = (uint8_t)((s_rx_tail + 1U) & (RX_RING - 1U));
        if (c == '\r' || c == '\n') {
            if (s_n == 0U) continue;
            uint8_t n = (s_n < cap) ? s_n : (uint8_t)(cap - 1U);
            for (uint8_t k = 0U; k < n; ++k) buf[k] = s_rx[k];
            buf[n] = '\0';
            s_n = 0U;
            return true;
        }
        if (s_n < sizeof(s_rx)) s_rx[s_n++] = c; else s_n = 0U;   /* overlong line: drop */
    }
    return false;
}

static void crtpro_uart_tx_push_bytes(const char *s, int len)
{
    if (!s || len <= 0) return;
    for (int i = 0; i < len; ++i) {
        uint16_t next = (uint16_t)((g_tx_head + 1U) % CRTPRO_TX_RING_SZ);
        if (next == g_tx_tail) {
            crtpro_uart_tx_drain();
            next = (uint16_t)((g_tx_head + 1U) % CRTPRO_TX_RING_SZ);
            if (next == g_tx_tail) { g_tx_drop += (uint32_t)(len - i); break; }
        }
        g_tx_ring[g_tx_head] = (uint8_t)s[i];
        __asm volatile ("dmb" ::: "memory");   /* byte must land before the ISR can see head move */
        g_tx_head = next;
        if ((i & 7) == 7) crtpro_uart_tx_drain();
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

#ifdef USE_V4_MODEL
#define CRTPRO_FW_TAG "V4"
#else
#define CRTPRO_FW_TAG "V1"
#endif

void crtpro_emit_ready_banner(void)
{
    bool lp = false, lm = false;
    crtpro_read_lead_off(&lp, &lm);
    U32 gpio_in = 0U;
    HWREG_READ32(HWREG_GPIO_ADDR_OFFSET, gpio_in);
    TRACE_Printf(
        "CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FW=%s,FS=%u,TXFS=%u,IMU=%u,DIAG=0x%06lX,LO=%u%u,GPIO=0x%04X,CH6=0x%04X..0x%04X/G%u\r\n",
        CRTPRO_FW_TAG,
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

/* [firmware_mx8] queue a formatted ASCII status line on the non-blocking TX ring */
void crtpro_queue_text_line(const char *fmt, ...)
{
    char tmp[160];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) {
        if (n >= (int)sizeof(tmp)) n = (int)sizeof(tmp) - 1;
        crtpro_uart_tx_push_bytes(tmp, n);
    }
}

void crtpro_queue_ready_banner(void)
{
    bool lp = false, lm = false;
    crtpro_read_lead_off(&lp, &lm);
    U32 gpio_in = 0U;
    HWREG_READ32(HWREG_GPIO_ADDR_OFFSET, gpio_in);
    crtpro_uart_tx_printf(
        "CRTPRO_READY,BOARD=CRANIUM_CRTPRO,FW=%s,FS=%u,TXFS=%u,IMU=%u,DIAG=0x%06lX,LO=%u%u,GPIO=0x%04X,CH6=0x%04X..0x%04X/G%u\r\n",
        CRTPRO_FW_TAG,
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
    /* [firmware_mx8] RAM-loaded over a running flash image: clear any IRQs it left enabled or
     * pending, and stop SysTick, before our own peripherals and vectors are set up. */
    *(volatile uint32_t *)0xE000E010UL = 0UL;
    for (uint32_t k = 0U; k < 8U; ++k) {
        ((volatile uint32_t *)0xE000E180UL)[k] = 0xFFFFFFFFUL;   /* NVIC_ICER */
        ((volatile uint32_t *)0xE000E280UL)[k] = 0xFFFFFFFFUL;   /* NVIC_ICPR */
    }
    *(volatile uint32_t *)0xE000ED04UL = (1UL << 25) | (1UL << 27); /* PENDSTCLR | PENDSVCLR */
    U32 ref_clk = GPX10_EXT_REF_CLK_HZ;
    U32 master_clk = GPX10_EXT_REF_CLK_HZ;
    g_sys_core_clk = GPX10_EXT_REF_CLK_HZ;   /* [emg-db6] boot + IMU bring-up at the proven 1 MHz; 4 MHz after */
    U32 hclk_div1 = master_clk / (2U * GPX10_EXT_REF_CLK_HZ);

    /* Requires Cranium CRTPRO clock jumpers JP5 (1-2) and JP11 (1-2) for 1 MHz */
    SYS_CLK_Init(&g_sys_clk, EXTERNAL_CLK, ref_clk, master_clk);
    SYS_CLK_SelectClockSource(HCLK, EXTERNAL_CLK);
    SYS_CLK_SetClockDivider(HCLK, hclk_div1, 0);
#if (GPX10_BOOST_HCLK_HZ > GPX10_EXT_REF_CLK_HZ) && GPX10_CLK_DIV_MODE
    /* [firmware_mx8] HCLK source = PLL (GPX10_BOOST_HCLK_HZ), selected ONCE here. Normal running
     * divides it down to 1.024 MHz (HCLK = PLL / (2*div)); the MX8 boost only sets div = 0.
     * Switching the HCLK source mux (DVFS_CTRL bit 28) at run time left the core debug-halted
     * (DFSR=HALTED) twice, so the mux is never touched after boot. */
    SYS_CLK_Init(&g_sys_clk, PLL, ref_clk, GPX10_BOOST_HCLK_HZ);
    SYS_CLK_SetClockDivider(HCLK, GPX10_BOOST_HCLK_HZ / (2U * GPX10_EXT_REF_CLK_HZ), 0);
    SYS_CLK_SelectClockSource(HCLK, PLL);
#elif (GPX10_BOOST_HCLK_HZ > GPX10_EXT_REF_CLK_HZ)
    /* Start the PLL but keep HCLK on the 1.024 MHz reference; the PLL is only selected
     * around the MX8 inference (crtpro_hclk_boost). */
    SYS_CLK_Init(&g_sys_clk, PLL, ref_clk, GPX10_BOOST_HCLK_HZ);
    SYS_CLK_SelectClockSource(HCLK, EXTERNAL_CLK);
    SYS_CLK_SetClockDivider(HCLK, 0, 0);
#endif
    HWREG_WRITE32(0x3A8000F4, 0x0000000AU);
    SystemCoreClock = g_sys_core_clk;

    TRACE_Init(g_sys_core_clk);
    {   /* [firmware_mx8] measure the UART TX FIFO depth once (0xFF bytes are ignored by the host parser) */
        volatile UART_Reg *u = (volatile UART_Reg *)HWREG_ARM_UART_REG_BASE;
        uint32_t guard = 0U;
        while (u->status_reg_bits.outfifo_empty == 0U && guard++ < 200000U) { }
        uint32_t n = 0U;
        while (u->status_reg_bits.outfifo_full == 0U && n < 256U) {
            u->wr_fifo = 0xFFU; u->ctrl_reg_bits.wr_outfifo = 1U; u->ctrl_reg_bits.wr_outfifo = 0U; n++;
        }
        g_uart_fifo_depth = n;
    }
    TRACE_Printf("CRTPRO_BOOT,CLK=%lu\r\n", (unsigned long)g_sys_core_clk);

    GPIO_Init(&g_gpio);
    /* Configure inputs BEFORE outputs because SDK GPIO_Configure caches *DATA on input setup */
    GPIO_Configure((GPIO_PINS)ECG_GPIO_LO_PLUS,     GPIO_INPUT,  GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)ECG_GPIO_LO_MINUS,    GPIO_INPUT,  GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_HEARTBEAT_LD0, GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_BW_DS4_LD1,    GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_PLI_DS3_LD2,   GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    GPIO_Configure((GPIO_PINS)LED_GPIO_MA_DS2_LD3,    GPIO_OUTPUT, GPIO_INTERRUPT_DIS, NULL);
    /* Brief 3-LED lamp test on boot to confirm DS4/DS3/DS2 work */
    GPIO_Set((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    GPIO_Set((GPIO_PINS)LED_GPIO_PLI_DS3_LD2);
    GPIO_Set((GPIO_PINS)LED_GPIO_MA_DS2_LD3);

    TM_BUFFER_Init(&g_tm_buf, AON);
    FFT_INIT(FFT_SQUARE_RIGHT_SHIFT_0, ENABLE_FFT_SQUARE, ENABLE_FFT_SATURATION, DISABLE_FFT_SATURATION_MSB, AON);

    /* Clean I2C probe WITHOUT prior NACKing address (avoids stranded TX FIFO byte) */
    crtpro_i2c_init_once();
    HWREG_DELAY(1500);
    TRACE_Printf("CRTPRO_IMU_PROBE\r\n");

    /* [firmware_mx8] Bounded I2C probe across CRTPRO's 3 possible onboard IMUs (U11 MC3419 @ 0x4C,
     * U9 MXC6655XA @ 0x15, U14 LSM6DSO @ 0x6A). Uses timeout-safe helpers first because SDK
     * i2c_Process_TxRx() polls forever if J94 IMU power jumper is off or slave NACKs. */
    (void)crtpro_i2c_write_bytes_wait;
    uint32_t imu_sts = 0U;
    uint8_t probe_reg = 0x18U;   /* MC3419 PROD ID register (expected 0xA4) */
    uint8_t mc_id = 0U, mxc_id = 0U, lsm_id = 0U;
    if (crtpro_i2c_write_bytes_wait((uint8_t)MC3419_SLAVE_ADDR, &probe_reg, 1U, 300U)) {
        mc_id = crtpro_i2c_raw_reg_read((uint8_t)MC3419_SLAVE_ADDR, 0x18U, 300U, 300U, &imu_sts);
    }
    if (mc_id == 0xA4U) {
        I2C_SENSOR_MC3419_Init(&g_mc3419, MC3419_SLAVE_ADDR, 0x0AU, I2C_SENSOR_MC3419_RANGE_2G, I2C_SENSOR_MC3419_SR_50Hz);
        mc_id = I2C_SENSOR_MC3419_ChipID();
        I2C_SENSOR_MC3419_acc_t acc0;
        memset(&acc0, 0, sizeof(acc0));
        I2C_SENSOR_MC3419_GetAccelerationData(&acc0);
        float g0 = sqrtf(acc0.XAxis_g * acc0.XAxis_g + acc0.YAxis_g * acc0.YAxis_g + acc0.ZAxis_g * acc0.ZAxis_g);
        if (mc_id == 0xA4U || (g0 > 6.0f && g0 < 14.0f)) {
            g_imu_ready = true;
            g_imu_kind = 1U;
            TRACE_Printf("CRTPRO_IMU_MC3419,ID=0x%02X,Z=%d\r\n", mc_id, (int)acc0.ZAxis);
        }
    } else {
        /* Try U9 MXC6655XA (0x15, WHO_AM_I @ 0x0F == 0x05/0x02) or U14 LSM6DSO (0x6A, WHO_AM_I @ 0x0F == 0x6C) */
        uint8_t who_reg = 0x0FU;
        if (crtpro_i2c_write_bytes_wait((uint8_t)(CRTPRO_I2C_MXC6655_ADDR7 << 1), &who_reg, 1U, 300U)) {
            mxc_id = crtpro_i2c_raw_reg_read((uint8_t)(CRTPRO_I2C_MXC6655_ADDR7 << 1), 0x0FU, 300U, 300U, &imu_sts);
        }
        if ((imu_sts & 0x08U) == 0U && (mxc_id == 0x05U || mxc_id == 0x02U || mxc_id == 0x01U)) {
            uint8_t wake[2] = { 0x0DU, 0x00U };   /* CTRL=0x00 -> active measurement */
            (void)crtpro_i2c_write_bytes_wait((uint8_t)(CRTPRO_I2C_MXC6655_ADDR7 << 1), wake, 2U, 300U);
            g_imu_ready = true;
            g_imu_kind = 2U;
            TRACE_Printf("CRTPRO_IMU_MXC6655,ID=0x%02X\r\n", mxc_id);
        } else if (crtpro_i2c_write_bytes_wait((uint8_t)(CRTPRO_I2C_LSM6DSO_ADDR7 << 1), &who_reg, 1U, 300U)) {
            lsm_id = crtpro_i2c_raw_reg_read((uint8_t)(CRTPRO_I2C_LSM6DSO_ADDR7 << 1), 0x0FU, 300U, 300U, &imu_sts);
            if ((imu_sts & 0x08U) == 0U && lsm_id == 0x6CU) {
                uint8_t xl_cfg[2] = { 0x10U, 0x30U };  /* CTRL1_XL: 52 Hz, +/-2g */
                (void)crtpro_i2c_write_bytes_wait((uint8_t)(CRTPRO_I2C_LSM6DSO_ADDR7 << 1), xl_cfg, 2U, 300U);
                g_imu_ready = true;
                g_imu_kind = 3U;
                TRACE_Printf("CRTPRO_IMU_LSM6DSO,ID=0x%02X\r\n", lsm_id);
            }
        }
    }
    if (!g_imu_ready) {
        g_imu_kind = 0U;
        TRACE_Printf("CRTPRO_IMU_NACK,MC=0x%02X,MXC=0x%02X,LSM=0x%02X,STS=0x%02lX\r\n",
            mc_id, mxc_id, lsm_id, (unsigned long)imu_sts);
    }
    uint8_t active_id = (g_imu_kind == 1U) ? mc_id : ((g_imu_kind == 2U) ? mxc_id : lsm_id);
    g_imu_diag = (((uint32_t)active_id) << 8) | (g_imu_ready ? (0x40UL | g_imu_kind) : (imu_sts & 0x0FUL));

    GPIO_Clear((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    GPIO_Clear((GPIO_PINS)LED_GPIO_PLI_DS3_LD2);
    GPIO_Clear((GPIO_PINS)LED_GPIO_MA_DS2_LD3);
    crtpro_emit_ready_banner();
    crtpro_uart_tx_flush_hw();
    crtpro_hclk_set(GPX10_BASE_HCLK_HZ);          /* [emg-db6] normal running at 4 MHz */
    g_sys_core_clk = GPX10_BASE_HCLK_HZ;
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
    s_syst_period = GPX10_BASE_HCLK_HZ / ECG_FS_HZ;   /* [emg-db6] 4 MHz / 128 = 31250 -> exactly 128 Hz. (The external SysTick
                                                         * reference is ~16.7 MHz on this chip, CALIB TENMS = 166666: not usable.) */
    if (s_syst_period < 2048UL) s_syst_period = 7812UL;
    *syst_csr = 0UL;
    *syst_rvr = s_syst_period - 1UL;
    *syst_cvr = 0UL;
    *syst_csr = 0x07UL;
}

void crtpro_systick_wait_tick_and_drain_tx(void)
{
    volatile uint32_t *const syst_csr = (volatile uint32_t *)0xE000E010UL;
    while ((*syst_csr & 0x00010000UL) == 0UL) {
        crtpro_uart_tx_drain();
    }
}

/* [rt] UART1 fractional baud generator for a given HCLK (same formula as the SDK uart_init_helper) */
static void crtpro_uart_set_baud_for(uint32_t hclk)
{
    uint32_t a = ECG_TELEMETRY_BAUD * 16UL, b = hclk;
    while (a != b) { if (a > b) a -= b; else b -= a; }
    uint32_t bf = (ECG_TELEMETRY_BAUD * 16UL) / a;
    uint32_t bl = (hclk / a) - bf;
    volatile UART_Reg *u = (volatile UART_Reg *)HWREG_ARM_UART_REG_BASE;
    u->ctrl_reg_bits.baud_freq = bf;
    u->ctrl_reg_bits.baud_limit = bl;
}

/* [emg-db6] HCLK = PLL / (2 * div) for a base frequency (1 or 4 MHz), with the UART baud divisor and
 * SystemCoreClock switched together (IRQs masked). SysTick runs from the 1 MHz reference clock, so the
 * 128 Hz sampling does not notice. Waits for the UART hardware FIFO to empty first. */
static volatile uint32_t s_syst_debt = 0U;   /* SysTick counts owed after a slow-HCLK window (base-clock ticks) */
static uint32_t s_slow_t0 = 0U;
void crtpro_hclk_set(uint32_t hz)
{
    s_tx_hold = 1U;                    /* nobody (main or sampler ISR) refills the FIFO until the switch is done */
    crtpro_uart_tx_flush_hw();
    uint32_t pm;
    __asm volatile ("mrs %0, primask\n cpsid i" : "=r" (pm) :: "memory");
    {   /* SysTick runs from HCLK: while slower than the base clock it falls behind by (base/hz - 1) x the
         * cycles counted. The sampler ISR takes that debt out of the following reloads -> exact 128 Hz. */
        uint32_t now = *(volatile uint32_t *)0xE0001004UL;
        if (hz < GPX10_BASE_HCLK_HZ && SystemCoreClock == GPX10_BASE_HCLK_HZ) {
            s_slow_t0 = now;
        } else if (hz == GPX10_BASE_HCLK_HZ && SystemCoreClock < GPX10_BASE_HCLK_HZ && s_slow_t0 != 0U) {
            s_syst_debt += (now - s_slow_t0) * (GPX10_BASE_HCLK_HZ / SystemCoreClock - 1U);
            s_slow_t0 = 0U;
        }
    }
    SYS_CLK_SetClockDivider(HCLK, GPX10_BOOST_HCLK_HZ / (2U * hz), 0);
    crtpro_uart_set_baud_for(hz);
    SystemCoreClock = hz;
    __asm volatile ("msr primask, %0" :: "r" (pm) : "memory");
    s_tx_hold = 0U;
}

/* [firmware_mx8] HCLK to the PLL (divider 0) for the MX8 inference. SysTick is stopped meanwhile
 * (its reload is in 1 MHz cycles). [rt] Nested calls are counted, and the UART baud divisor is
 * switched with HCLK so telemetry keeps flowing at 9600 baud while boosted. */
static uint8_t s_boost_depth = 0U;
void crtpro_hclk_boost(bool on)
{
#if (GPX10_BOOST_HCLK_HZ > GPX10_EXT_REF_CLK_HZ)
    volatile uint32_t *const syst_csr = (volatile uint32_t *)0xE000E010UL;
    volatile uint32_t *const syst_cvr = (volatile uint32_t *)0xE000E018UL;
    static uint32_t s_csr_saved = 0x05UL;
    if (on) {
        if (s_boost_depth++ != 0U) return;
        s_tx_hold = 1U;
        crtpro_uart_tx_flush_hw();
        uint32_t pm;
        __asm volatile ("mrs %0, primask\n cpsid i" : "=r" (pm) :: "memory");
        s_csr_saved = *syst_csr & 0x07UL;
        *syst_csr = 0UL;
#if GPX10_CLK_DIV_MODE
        SYS_CLK_SetClockDivider(HCLK, 0, 0);
#else
        SYS_CLK_SelectClockSource(HCLK, PLL);
#endif
        crtpro_uart_set_baud_for(GPX10_BOOST_HCLK_HZ);
        SystemCoreClock = GPX10_BOOST_HCLK_HZ;
        __asm volatile ("msr primask, %0" :: "r" (pm) : "memory");
        s_tx_hold = 0U;
    } else {
        if (s_boost_depth == 0U || --s_boost_depth != 0U) return;
        s_tx_hold = 1U;
        crtpro_uart_tx_flush_hw();
        uint32_t pm;
        __asm volatile ("mrs %0, primask\n cpsid i" : "=r" (pm) :: "memory");
#if GPX10_CLK_DIV_MODE
        SYS_CLK_SetClockDivider(HCLK, GPX10_BOOST_HCLK_HZ / (2U * GPX10_BASE_HCLK_HZ), 0);
#else
        SYS_CLK_SelectClockSource(HCLK, EXTERNAL_CLK);
#endif
        crtpro_uart_set_baud_for(g_sys_core_clk);
        SystemCoreClock = g_sys_core_clk;
        *syst_cvr = 0UL;
        *syst_csr = (s_csr_saved != 0UL) ? s_csr_saved : 0x07UL;
        __asm volatile ("msr primask, %0" :: "r" (pm) : "memory");
        s_tx_hold = 0U;
    }
#else
    (void)on;
#endif
}

bool crtpro_is_boosted(void) { return s_boost_depth != 0U; }

/* [firmware_mx8] The gc runtime reprograms the AON core and TM buffer: force a full
 * SAR-ADC/TM-buffer re-arm on the next sample. */
void crtpro_sadc_invalidate(void)
{
    SADC_DISABLE();
    TM_BUFFER_Init(&g_tm_buf, AON);
    s_sadc_cfg_ch = 0xFFU;
    s_sadc_cfg_pga = 0xFFU;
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
    /* [firmware_mx8] ADC clock source is the 1.024 MHz reference, so divide that (not HCLK) */
    SADC_CLOCK(GPX10_SADC_DIV_REF_HZ, EXTERNAL_CLK, GPX10_SADC_CLK_HZ, GPX10_TMBUFF_CLK_HZ);
    HWREG_DELAY(1600U); /* Allow PGA/VCM reference to settle cleanly once on mode change */
    s_sadc_cfg_ch = adc_ch;
    s_sadc_cfg_pga = pga_mode;
    s_sadc_reconfigured = 1U;
}

volatile uint32_t g_adc_unfold_count = 0U;   /* [firmware_mx8] inverted ADC codes corrected */
static int32_t s_fold_vote = 0;              /* >=0: true codes are above mid-scale */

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

    /* [rt] timed on the DWT cycle counter at the current HCLK, so it also works while boosted */
    volatile uint32_t *const dwt_cyc = (volatile uint32_t *)0xE0001004UL;
    uint32_t t0 = *dwt_cyc;
    uint32_t min_ticks = (uint32_t)((SystemCoreClock / 10000UL) * 16UL); /* 1.6 ms */
    uint32_t max_ticks = (uint32_t)((SystemCoreClock / 10000UL) * 35UL); /* 3.5 ms ceiling */
    if (min_ticks < 1200UL) min_ticks = 1600UL;
    if (max_ticks < 2800UL) max_ticks = 3500UL;

    SADC_ENABLE();
    AI_CORE_ON(AON);
    for (;;) {
        crtpro_uart_tx_drain();
        uint32_t elapsed = *dwt_cyc - t0;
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
#if GPX10_ADC_UNFOLD
            /* [firmware_mx8] With the AD8232 connected, the PGA path randomly returns the
             * bit-inverted code (65535 - x): live capture showed runs at -25601 between
             * samples at +25411/+25929. An ECG cannot move ~50000 counts in 8 ms, so take
             * whichever of x / ~x is closer to the last good sample. */
            /* A last-sample tracker latched onto the inverted branch in a long run (raw mean
             * -25272). The ECG sits ~25k counts from mid-scale and never crosses it, so fold
             * every code onto the side the long-term MAJORITY of raw codes is on (saturating
             * vote, +-4096 samples of inertia). */
            if (adc_ch == ADC_CHANNEL_6) {
                if (v16 >= 0x8000U) { if (s_fold_vote < 4096) s_fold_vote++; }
                else                { if (s_fold_vote > -4096) s_fold_vote--; }
                bool hi = (s_fold_vote >= 0);
                if (hi != (v16 >= 0x8000U)) {
                    v16 = 0xFFFFU - v16;
                    g_adc_unfold_count++;
                }
            }
#endif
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

/* ---------------------------------------------------------------------------------------
 * [firmware_mx8] Interrupt-driven 128 Hz sampler.
 * The polled loop sampled late whenever the previous iteration overran its 7.8 ms tick
 * (IMU I2C, telemetry, closed-loop steps: up to 13k cycles vs 8k), giving block-periodic
 * jitter that smeared mains into 4 Hz-spaced sidebands. Here the SysTick exception takes
 * the ADC sample at a fixed phase and queues it; main() processes the queue.
 * The FreeRTOS port owns the SysTick_Handler symbol, so the vector entry (RAM image at
 * VTOR) is pointed at crtpro_sampler_isr at run time.
 * -------------------------------------------------------------------------------------*/
#define SMP_RING 128U   /* [rt] >= samples taken during one boosted inference + backlog */
static volatile int16_t  s_smp_q15[SMP_RING];
static volatile uint16_t s_smp_raw[SMP_RING];
static volatile uint8_t  s_smp_flag[SMP_RING];
static volatile uint8_t  s_smp_head = 0U, s_smp_tail = 0U;
volatile uint32_t g_smp_overflow = 0U;
volatile uint32_t g_smp_count = 0U;

volatile uint32_t g_isr_gap_max = 0U;     /* largest CYCCNT gap between ISR entries */
volatile uint32_t g_isr_missed = 0U;      /* ticks skipped (gap > 1.5 periods) */
volatile uint32_t g_isr_dur_max = 0U;     /* longest ISR body */
volatile uint32_t g_isr_dur_sum = 0U, g_isr_wait_sum = 0U, g_isr_n = 0U;
volatile uint8_t  g_main_waiting = 0U;     /* set by main while it waits for the next sample */
static uint32_t s_isr_last = 0U;

static void crtpro_sampler_isr(void)
{
    uint32_t c0 = *(volatile uint32_t *)0xE0001004UL;
    if (s_isr_last != 0U) {
        uint32_t gap = c0 - s_isr_last;
        if (gap < 4000000UL) {
            if (gap > g_isr_gap_max) g_isr_gap_max = gap;
            if (gap > s_syst_period + (s_syst_period >> 1)) g_isr_missed += (gap + (s_syst_period >> 1)) / s_syst_period - 1U;
        }
    }
    s_isr_last = c0;
    s_in_isr = 1U;
    {   /* [emg-db6] pay back SysTick counts lost in a slow-HCLK (IMU) window: shortens the next period(s) */
        uint32_t d = s_syst_debt, take = (d > (s_syst_period >> 2)) ? (s_syst_period >> 2) : d;
        *(volatile uint32_t *)0xE000E014UL = s_syst_period - 1UL - take;
        s_syst_debt = d - take;
    }
    crtpro_uart_rx_pump();              /* [rt] keep the small RX FIFO from overflowing */
    uint16_t raw16 = 0U;
    s_sadc_reconfigured = 0U;
    int16_t q = crtpro_sadc_sample_one_q15(CRTPRO_MUX_CH_EXT_ECG_JP14, &raw16);
    uint8_t h = s_smp_head;
    uint8_t nh = (uint8_t)((h + 1U) & (SMP_RING - 1U));
    if (nh == s_smp_tail) {
        g_smp_overflow++;
    } else {
        s_smp_q15[h] = q;
        s_smp_raw[h] = raw16;
        s_smp_flag[h] = s_sadc_reconfigured;
        __asm volatile ("dmb" ::: "memory");
        s_smp_head = nh;
    }
    g_smp_count++;
    s_in_isr = 0U;
    uint32_t d = *(volatile uint32_t *)0xE0001004UL - c0;
    if (d > g_isr_dur_max) g_isr_dur_max = d;
    g_isr_dur_sum += d; g_isr_n++;
    if (g_main_waiting) g_isr_wait_sum += d;
}

void crtpro_sampler_start(void)
{
    volatile uint32_t *const syst_csr = (volatile uint32_t *)0xE000E010UL;
    volatile uint32_t *const syst_cvr = (volatile uint32_t *)0xE000E018UL;
    volatile uint32_t *const vtor = (volatile uint32_t *)0xE000ED08UL;
    volatile uint32_t *const shpr3 = (volatile uint32_t *)0xE000ED20UL;
    uint32_t *vt = (uint32_t *)(*vtor);
    vt[15] = (uint32_t)&crtpro_sampler_isr;            /* SysTick vector (thumb bit set by linker) */
    __asm volatile ("dsb\n isb" ::: "memory");
    *shpr3 = (*shpr3 & 0x00FFFFFFUL) | (0x40UL << 24); /* priority 2: below AON (1), above BASEPRI leftovers */
    __asm volatile ("msr basepri, %0" :: "r" (0U) : "memory");
    if (s_syst_period < 2048UL) crtpro_systick_init_128hz();
    *syst_csr = 0UL;
    *syst_cvr = 0UL;
    *syst_csr = 0x07UL;                                 /* enable + TICKINT + core clock */
}

/* Stop sampling interrupts but leave SysTick counting (the ADC timeout uses SYST_CVR). */
void crtpro_sampler_stop(void)
{
    volatile uint32_t *const syst_csr = (volatile uint32_t *)0xE000E010UL;
    volatile uint32_t *const icsr = (volatile uint32_t *)0xE000ED04UL;
    *syst_csr = 0x05UL;
    *icsr = (1UL << 25);                                /* PENDSTCLR */
    __asm volatile ("dsb\n isb" ::: "memory");
}

/* Drop queued samples (taken before an MX8 inference gap); returns how many. */
uint32_t crtpro_sampler_flush(void)
{
    uint32_t n = (uint32_t)((s_smp_head - s_smp_tail) & (SMP_RING - 1U));
    s_smp_tail = s_smp_head;
    return n;
}

/* ---------------------------------------------------------------------------------------------
 * [rt] Gap-free sampling during an MX8 inference.
 * The SysTick ISR cannot sample while HCLK is boosted (and must not interrupt an AI-core microcode
 * run, which uses the same AON sequencer). Instead the 128 Hz slots are polled: from the gc runtime
 * before every microcode run (mx8_rt_yield, ~0.5 ms apart) and from the main loop while the backlog
 * is processed. Each polled sample swaps the AON registers the ADC and the gc runtime share
 * (REG3, REG5, ADC delay) and reloads the 4-word ADC microcode, then puts the gc values back
 * (and the gc runtime redoes its AON setup before its next microcode run).
 * ------------------------------------------------------------------------------------------- */
extern void mx8_rt_clear_aon(void);
/* the registers both the ADC path and the gc runtime program (AON_REG3, AON_REG5, ADC delay);
 * AON_REG1 is only read-modify-written by the ADC (bit 25) and rewritten by the gc setup */
#define RT_NREG 3U
static const uint32_t s_rt_regs[RT_NREG] = { 0x3A800008UL, 0x3A800010UL, 0x3A607000UL };
static uint32_t s_rt_adc_ctx[RT_NREG];
static volatile uint8_t s_rt_on = 0U;
static uint32_t s_rt_next, s_rt_period, s_rt_t0;
volatile uint32_t g_rt_late_max = 0U, g_rt_samples = 0U, g_rt_boost_cyc = 0U;

static void rt_push(int16_t q, uint16_t raw16, uint8_t flag)
{
    uint8_t h = s_smp_head;
    uint8_t nh = (uint8_t)((h + 1U) & (SMP_RING - 1U));
    if (nh == s_smp_tail) { g_smp_overflow++; return; }
    s_smp_q15[h] = q; s_smp_raw[h] = raw16; s_smp_flag[h] = flag;
    __asm volatile ("dmb" ::: "memory");
    s_smp_head = nh;
    g_smp_count++;
}

bool crtpro_rt_active(void) { return s_rt_on != 0U; }

void crtpro_rt_begin(void)
{
    volatile uint32_t *const syst_cvr = (volatile uint32_t *)0xE000E018UL;
    crtpro_uart_tx_flush_hw();          /* while the sampler ISR still runs */
    crtpro_sampler_stop();              /* SysTick keeps counting: CVR = 1 MHz ticks to the next slot */
    uint32_t cvr = *syst_cvr;
    for (uint32_t k = 0U; k < RT_NREG; ++k) s_rt_adc_ctx[k] = *(volatile uint32_t *)s_rt_regs[k];
    crtpro_hclk_boost(true);
    const uint32_t mul = GPX10_BOOST_HCLK_HZ / GPX10_BASE_HCLK_HZ;
    s_rt_period = s_syst_period * mul;
    s_rt_t0 = *(volatile uint32_t *)0xE0001004UL;
    s_rt_next = s_rt_t0 + cvr * mul;
    s_rt_on = 1U;
}

/* take one sample if its slot is due; returns 1 if a sample was taken */
uint8_t crtpro_rt_poll(void)
{
    if (!s_rt_on) return 0U;
    uint32_t now = *(volatile uint32_t *)0xE0001004UL;
    int32_t late = (int32_t)(now - s_rt_next);
    if (late < 0) return 0U;
    if ((uint32_t)late > g_rt_late_max) g_rt_late_max = (uint32_t)late;
    uint32_t cur[RT_NREG];
    for (uint32_t k = 0U; k < RT_NREG; ++k) cur[k] = *(volatile uint32_t *)s_rt_regs[k];
    /* the ADC microcode goes to the AON ucode words 0x3A600400..0x40C (write-only), which the gc
     * runtime rewrites before each of its runs */
    for (uint32_t k = 0U; k < RT_NREG; ++k) *(volatile uint32_t *)s_rt_regs[k] = s_rt_adc_ctx[k];
    AI_CORE_LoadMicroCode((U32 *)&g_ucode_ch6_ecg[0], 4U, AON);
    uint16_t raw16 = 0U;
    s_sadc_reconfigured = 0U;
    int16_t q = crtpro_sadc_sample_one_q15(CRTPRO_MUX_CH_EXT_ECG_JP14, &raw16);
    if (s_sadc_reconfigured) {          /* PGA range change re-initialised the ADC: keep its new state */
        for (uint32_t k = 0U; k < RT_NREG; ++k) s_rt_adc_ctx[k] = *(volatile uint32_t *)s_rt_regs[k];
    }
    for (uint32_t k = 0U; k < RT_NREG; ++k) *(volatile uint32_t *)s_rt_regs[k] = cur[k];
    { uint32_t w0 = *(volatile uint32_t *)0xE0001004UL;     /* let the ADC run's AON interrupt arrive (100 us) */
      while ((*(volatile uint32_t *)0xE0001004UL - w0) < (SystemCoreClock / 10000UL)) { } }
    mx8_rt_clear_aon();                 /* an ADC run must not look like the end of a gc microcode run */
    rt_push(q, raw16, s_sadc_reconfigured);
    g_rt_samples++;
    s_rt_next += s_rt_period;           /* late slots are caught up on the next polls */
    return 1U;
}

/* backlog processed: sample the next slot on time, drop HCLK and hand the grid back to SysTick */
void crtpro_rt_end(void)
{
    if (!s_rt_on) return;
    while ((int32_t)(*(volatile uint32_t *)0xE0001004UL - s_rt_next) < 0) { crtpro_uart_tx_drain(); }
    (void)crtpro_rt_poll();
    for (uint32_t k = 0U; k < RT_NREG; ++k) *(volatile uint32_t *)s_rt_regs[k] = s_rt_adc_ctx[k];
    s_rt_on = 0U;
    g_rt_boost_cyc += *(volatile uint32_t *)0xE0001004UL - s_rt_t0;
    crtpro_hclk_boost(false);
    s_isr_last = 0U;                    /* the ISR gap statistic must not see the boosted interval */
    crtpro_sampler_start();             /* next SysTick slot = one period after the sample just taken */
}

bool crtpro_sampler_pop(int16_t *q15, uint16_t *raw16, uint8_t *flags)
{
    uint8_t t = s_smp_tail;
    if (t == s_smp_head) return false;
    *q15 = s_smp_q15[t];
    *raw16 = s_smp_raw[t];
    if (flags) *flags = s_smp_flag[t];
    __asm volatile ("dmb" ::: "memory");
    s_smp_tail = (uint8_t)((t + 1U) & (SMP_RING - 1U));
    return true;
}

uint8_t crtpro_sampler_depth(void)
{
    return (uint8_t)((s_smp_head - s_smp_tail) & (SMP_RING - 1U));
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
    crtpro_hclk_set(GPX10_EXT_REF_CLK_HZ);        /* [emg-db6] the I2C block only works at the 1 MHz HCLK */
    if (g_imu_kind == 1U) {
        uint8_t reg_xout = 0x0DU;
        if (crtpro_i2c_write_bytes_wait((uint8_t)MC3419_SLAVE_ADDR, &reg_xout, 1U, 100U)) {
            I2C_SENSOR_MC3419_acc_t acc;
            I2C_SENSOR_MC3419_GetAccelerationData(&acc);
            /* SDK driver's *_g fields are m/s^2 (reads 9.62 at rest on this board): convert to mg */
            ax = acc.XAxis_g * (1000.0f / 9.80665f);
            ay = acc.YAxis_g * (1000.0f / 9.80665f);
            az = acc.ZAxis_g * (1000.0f / 9.80665f);
        } else {
            g_imu_ready = false;
        }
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
    } else if (g_imu_kind == 3U) {
        U8 raw6[6] = {0};
        bool ok = true;
        for (uint8_t r = 0U; r < 6U; ++r) {
            uint32_t rx_sts = 0U;
            raw6[r] = crtpro_i2c_raw_reg_read((uint8_t)(CRTPRO_I2C_LSM6DSO_ADDR7 << 1), (uint8_t)(0x28U + r), 400U, 400U, &rx_sts);
            if ((rx_sts & 0x08U) != 0U) {
                ok = false;
                break;
            }
        }
        if (ok) {
            int16_t rx = (int16_t)(((U16)raw6[1] << 8) | raw6[0]);
            int16_t ry = (int16_t)(((U16)raw6[3] << 8) | raw6[2]);
            int16_t rz = (int16_t)(((U16)raw6[5] << 8) | raw6[4]);
            ax = (float)rx * 0.061f;   /* +/-2g: 0.061 mg/LSB */
            ay = (float)ry * 0.061f;
            az = (float)rz * 0.061f;
        } else {
            g_imu_ready = false;
        }
    }
    crtpro_hclk_set(g_sys_core_clk);              /* [emg-db6] back to the 4 MHz base */
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    float dyn = fabsf(mag - prev_mag);
    prev_mag = 0.85f * prev_mag + 0.15f * mag;
    if (ax_mg) *ax_mg = ax;
    if (ay_mg) *ay_mg = ay;
    if (az_mg) *az_mg = az;
    if (dyn_rms_mg) *dyn_rms_mg = dyn;
    return true;
}

static uint32_t s_led_tick = 0U;
static uint8_t  s_ai_seen_ok = 0U;
static uint8_t  s_ai_pulse_ticks = 0U;

void crtpro_notify_ai_activity(bool ai_ok)
{
    if (ai_ok) {
        s_ai_seen_ok = 1U;
        s_ai_pulse_ticks = 1U;   /* 1 x 0.25 s visible flash on DS2 each AI inference */
    }
}

void crtpro_update_status_leds(uint32_t seq_id, uint8_t active_mask, ecg_feedback_state_t fb_state, bool sensor_active)
{
    (void)fb_state;
    /* LD0 -> ARM_GPIO_0 (J65): 1 Hz MCU/sampling loop heartbeat */
    if (seq_id & 0x40U) {
        GPIO_Set((GPIO_PINS)LED_GPIO_HEARTBEAT_LD0);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_HEARTBEAT_LD0);
    }
    /* DS4 (ARM_GPIO_1): BW 0.5 Hz high-pass filter active */
    if (active_mask & FILTER_BIT_BW) {
        GPIO_Set((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_BW_DS4_LD1);
    }
    /* DS3 (ARM_GPIO_2): Sensor + Architecture Alive Blink
     *   - Sensor active + AI running  -> crisp 2 Hz blink (0.25 s ON / 0.25 s OFF)
     *   - Sensor active (AI warming)  -> steady 1 Hz blink (0.5 s ON / 0.5 s OFF)
     *   - Sensor off / leads off / rail -> OFF */
    bool ds3_on = false;
    if (sensor_active) {
        ds3_on = s_ai_seen_ok ? ((s_led_tick & 1U) != 0U) : (((s_led_tick >> 1U) & 1U) != 0U);
    }
    if (ds3_on) {
        GPIO_Set((GPIO_PINS)LED_GPIO_PLI_DS3_LD2);
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_PLI_DS3_LD2);
    }
    /* DS2 (ARM_GPIO_3): solid ON when MA/IMU_NLMS active, OR 0.25 s blip per AI inference */
    if ((active_mask & (FILTER_BIT_MA | FILTER_BIT_IMU_NLMS)) || (s_ai_pulse_ticks > 0U)) {
        GPIO_Set((GPIO_PINS)LED_GPIO_MA_DS2_LD3);
        if (s_ai_pulse_ticks > 0U) s_ai_pulse_ticks--;
    } else {
        GPIO_Clear((GPIO_PINS)LED_GPIO_MA_DS2_LD3);
    }
    s_led_tick++;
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
