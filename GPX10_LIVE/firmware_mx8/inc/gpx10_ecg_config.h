/**
 * @file    gpx10_ecg_config.h
 * @brief   Cranium (CRTPRO) GPX10PRO board & ECG denoising architecture config
 *
 * Verified against:
 *   - GPX10PRO-DVK-Schematic-V1.pdf (CRANIUM CRTPRO)
 *   - GPX10Pro_Techincal_Reference_Manual_2026_V1.pdf
 *   - GPX10PRO_Programmers_Manual_2026_V1.pdf
 */

#ifndef GPX10_ECG_CONFIG_H
#define GPX10_ECG_CONFIG_H

#include <stdint.h>
#include <stdbool.h>

/* ---------------------------------------------------------------------------
 * Clocking & Sampling Parameters (Cranium CRTPRO JP5=1-2, JP11=1-2 -> 1.024 MHz)
 * -------------------------------------------------------------------------*/
/* [firmware_mx8] The CRTPRO reference (JP5/JP11 1-2) is 1.000 MHz, NOT 1.024 MHz: measured 2026-12-20
 * with the board's own sample counter vs host time, SysTick reload 8000 ran at 125.006 Hz
 * (= 1,000,048 Hz). With 1.024 assumed, fs was 125 Hz (mains showed at 51.25 Hz), UART ~9375 baud. */
#define GPX10_EXT_REF_CLK_HZ        1000000UL
#define GPX10_SADC_DIV_REF_HZ       1024000UL   /* keeps the verified SADC divider (32) unchanged */
#ifndef GPX10_BOOST_HCLK_HZ
#define GPX10_BOOST_HCLK_HZ         48000000UL  /* [rt] PLL HCLK during MX8 inference: 48 MHz = 0.26 s, outputs = 8 MHz run exactly. 64 and 96 MHz hang in the self-test (22 Dec); 32 MHz 0.39 s; 8 MHz 1.55 s */
#endif
#ifndef GPX10_BASE_HCLK_HZ
#define GPX10_BASE_HCLK_HZ          4000000UL   /* [emg-db6] normal-running HCLK = PLL / (2*6). Was 1 MHz (load 92 %, no room
                                                    for the db6 wavelet). ADC/TM-buffer clocks come from the 1 MHz reference. */
#endif
#define GPX10_BASE_MHZ              (GPX10_BASE_HCLK_HZ / 1000000UL)
#ifndef GPX10_ADC_UNFOLD
#define GPX10_ADC_UNFOLD            1           /* correct bit-inverted SAR-ADC codes on ch6 */
#endif
#ifndef GPX10_CLK_DIV_MODE
#define GPX10_CLK_DIV_MODE          1           /* 1: HCLK always on PLL, divided to 1.024 MHz; boost = divider 0 */
#endif
#define GPX10_SADC_CLK_HZ           16000UL     /* SDK-verified 16 kHz SAR clock */
#define GPX10_TMBUFF_CLK_HZ         8000UL      /* SDK-verified 8 kHz TMBUF burst, SysTick-paced to 128 Hz */
#define ECG_FS_HZ                   128U
#define ECG_WINDOW_SAMPLES          384U        /* 3.0s window @ 128 Hz (CNN input) */
#define ECG_BLOCK_HOP_SAMPLES       32U         /* 0.25s continuous streaming hop */
#define ECG_TX_PKT_SAMPLES          16U         /* 16-sample binary packet (0.125s @ 128 Hz) */
#define ECG_TX_STRIDE               1U          /* Full 128.0 Hz unbroken telemetry over 9600 baud */
#define ECG_TX_FS_HZ                (ECG_FS_HZ / ECG_TX_STRIDE)
#define ECG_PKT_TYPE_BIN16          0xB1U

/* ---------------------------------------------------------------------------
 * Cranium (CRTPRO) Analog Mux (U25 MAX4781EUE+T) Channel Map
 * -------------------------------------------------------------------------*/
#define CRTPRO_MUX_CH_ACCEL_X       0U  /* U145 ADXL354 XOUT via JP1 2-3 */
#define CRTPRO_MUX_CH_ACCEL_Y       1U  /* U145 ADXL354 YOUT via JP2 2-3 */
#define CRTPRO_MUX_CH_ACCEL_Z       2U  /* U145 ADXL354 ZOUT via JP12 2-3 */
#define CRTPRO_MUX_CH_ACCEL_TEMP    3U  /* U145 ADXL354 TEMP via JP13 2-3 */
#define CRTPRO_MUX_CH_GAS           4U  /* U152/U153 Gas Sensor */
#define CRTPRO_MUX_CH_OPTIC_U154    5U  /* U154 ADPD2211 -> U156 -> U25 X5 */
#define CRTPRO_MUX_CH_EXT_ECG_JP14  6U  /* JP14 Pin 2 -> R704 -> U25 X6 (AD8232 ECG) */
#define CRTPRO_MUX_CH_AUDIO_MIC     7U  /* Analog Mic if muxed */

/* ---------------------------------------------------------------------------
 * Cranium (CRTPRO) Digital I2C IMU (Sheet 4 I2C_MAS0, powered via J94)
 * -------------------------------------------------------------------------*/
#define CRTPRO_I2C_MC3419_ADDR7     0x4CU   /* U11 MC3419 3-Axis Accel (SDK driver) */
#define CRTPRO_I2C_LSM6DSO_ADDR7    0x6AU   /* U14 LSM6DSO32XTR 6-Axis IMU */
#define CRTPRO_I2C_MXC6655_ADDR7    0x15U   /* U9 MXC6655XA 3-Axis Accel */

/* ---------------------------------------------------------------------------
 * Telemetry UART / BLE (Sheet 3 & 5)
 * -------------------------------------------------------------------------*/
#define ECG_TELEMETRY_BAUD          9600UL   /* SDK TRACE_Init UART1 @ 1.000 MHz HCLK */
#define ECG_BLE_RN4871_CONNECTED    1U

/* Status LEDs matched to PYNQ-Z2 FPGA_LIVE (ecg_live_system.v LD0..LD3):
 *   LD0 -> ARM_GPIO_0 (J65):       1 Hz Sampling Heartbeat
 *   LD1 -> ARM_GPIO_1 (Onboard DS4): HPF_BW Active
 *   LD2 -> ARM_GPIO_2 (Onboard DS3): NOTCH_PLI Active
 *   LD3 -> ARM_GPIO_3 (Onboard DS2): HPF_MA / IMU_NLMS Active
 */
#define LED_GPIO_HEARTBEAT_LD0      0U
#define LED_GPIO_BW_DS4_LD1         1U
#define LED_GPIO_PLI_DS3_LD2        2U
#define LED_GPIO_MA_DS2_LD3         3U
/* Dedicated AD8232 hardware lead-off comparator inputs on J65 (isolated from U41 amp/LEDs):
 *   LO+ -> J65 Pin 13 (ARM_GPIO_7, pure pull-down GPIO)
 *   LO- -> J65 Pin 9  (ARM_GPIO_5, hardware-verified 0 at idle)
 */
#define ECG_GPIO_LO_PLUS            7U  /* J65 Pin 13 (ARM_GPIO_7) -> AD8232 LO+ */
#define ECG_GPIO_LO_MINUS           5U  /* J65 Pin 9  (ARM_GPIO_5) -> AD8232 LO- */
#define ECG_MASK_BIT_LO_PLUS        0x40U
#define ECG_MASK_BIT_LO_MINUS       0x80U

/* ---------------------------------------------------------------------------
 * Noise Class Indices & Filter Bitmasks (matches FPGA_LIVE & UNIFIED_DASHBOARD)
 * -------------------------------------------------------------------------*/
typedef enum {
    NOISE_IDX_BW  = 0,
    NOISE_IDX_EMG = 1,
    NOISE_IDX_PLI = 2,
    NOISE_IDX_MA  = 3,
    NOISE_NUM_CLASSES = 4
} ecg_noise_idx_t;

#define FILTER_BIT_BW               (1U << 0)   /* 0.5 Hz 4th-order Butterworth HPF */
#define FILTER_BIT_EMG              (1U << 1)   /* QRS-masked fast integer DWT */
#define FILTER_BIT_PLI              (1U << 2)   /* 50 Hz IIR Notch (Q35 default, Q18 wide) */
#define FILTER_BIT_MA               (1U << 3)   /* 1.0 Hz 4th-order Butterworth HPF */
#define FILTER_BIT_PLI_WIDE         (1U << 4)   /* Closed-loop widened 50 Hz notch (Q18) */
#define FILTER_BIT_IMU_NLMS         (1U << 5)   /* Closed-loop IMU adaptive MA canceller */

/* Telemetry Packet Magic */
#define ECG_PKT_SYNC_0              0xAAU
#define ECG_PKT_SYNC_1              0x55U

#endif /* GPX10_ECG_CONFIG_H */
