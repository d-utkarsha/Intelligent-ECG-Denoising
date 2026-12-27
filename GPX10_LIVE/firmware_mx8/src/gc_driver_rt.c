/* [rt] COPY of AmbientScientific/.../ecg-noise-classifier/gc_src/gc_driver.c (SDK file left untouched).
 * Only change: mx8_rt_yield() is called before each AI-core microcode run, when the AON core is idle,
 * so the 128 Hz ECG sampling can continue during an inference; after a sample the gc AON setup is redone. */

/* Standard includes. */
#include <stdio.h>
#include <stdlib.h>

#include "AMBS_utils.h"

#include "expf_table.h"
#include "gc_driver.h"
#include "gc_input.h"
#include "gc_model_conf.h"
//#include "i2s.h"
#include "mal_ccodes.h"
#include "mal_common.h"
//#include "sar_adc.h"
//#include "ai_core.h"
#include "act_bias.h"
#include "ecg_bias_fix.h" /* [ecg-noise-classifier] ArmShift bias correction */
#include "ai_core.h"
#include "gc_or_vc.h"
#include "gpx_adc_dma_sensor_fusion.h"
#include "hwreg.h"

#pragma GCC push_options


#pragma GCC optimize("-O2")
#define _8_BIT_MIN -128
#define _16_BIT_MIN -32768
#define _32_BIT_MIN -2147483648

#if ENABLE_OPM_8BIT
#define dstype int8_t
#define INT_MIN -127
#endif

#if ENABLE_OPM_16BIT
#define dstype int16_t
#define INT_MIN -32768
#endif

#if ENABLE_OPM_32BIT
#define dstype int32_t
#define INT_MIN -2147483648
#endif

// U8 pBuf[AI_CORE_MAX_ACTIVATION_MEMORY_SIZE];

#define GC_CNN_INFO_PRINT 0

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
// Hacker's delight, Doz, Max, Min
//#define MAX(x, y) (((x^y) & -((x>=y))) ^y)

#define sign_bit (1)

// When enabled, adds gpio in various places for looking at how much time is
// spent for a specific code section.
#define GC_DEBUG 0

// When disabled, stops printing debug output
#define GC_PROFILE 1



// The first layer, is positive for driver monitoring system models.
// #define FIRST_LAYER_IS_NEGATIVE_INT
int model_ind =0;
int32_t Int_Min = 0;
uint32_t DEBUG_COUNTER = 0;
dstype *p_INPUTS_FLAT_GLOBAL = NULL;
/* [ecg-noise-classifier] final-layer outputs exported to the app */
#define GC_APP_MAX_OUTPUTS 16
int32_t gc_app_outputs[GC_APP_MAX_OUTPUTS];
int gc_app_num_outputs = 0;
dstype *v_INPUTS_COPY = NULL;
dstype *LSTM_LAYER_INPUT = NULL;
uint32_t WIDTH_BITS;
int32_t NEURONS_PER_CORE;

const int32_t lookup_tanh[768] = {-127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -127, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -126, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -125, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -124, -123, -123, -123, -123, -123, -123, -123, -123, -123, -123, -123, -123, -123, -123, -123, -122, -122, -122, -122, -122, -122, -122, -122, -122, -122, -122, -122, -121, -121, -121, -121, -121, -121, -121, -121, -121, -121, -120, -120, -120, -120, -120, -120, -120, -120, -120, -119, -119, -119, -119, -119, -119, -119, -119, -118, -118, -118, -118, -118, -118, -118, -117, -117, -117, -117, -117, -117, -116, -116, -116, -116, -116, -116, -115, -115, -115, -115, -115, -114, -114, -114, -114, -114, -113, -113, -113, -113, -113, -112, -112, -112, -112, -111, -111, -111, -111, -110, -110, -110, -110, -109, -109, -109, -109, -108, -108, -108, -108, -107, -107, -107, -106, -106, -106, -105, -105, -105, -104, -104, -104, -103, -103, -103, -102, -102, -102, -101, -101, -101, -100, -100, -99, -99, -99, -98, -98, -97, -97, -97, -96, -96, -95, -95, -94, -94, -93, -93, -93, -92, -92, -91, -91, -90, -90, -89, -89, -88, -88, -87, -86, -86, -85, -85, -84, -84, -83, -83, -82, -81, -81, -80, -80, -79, -78, -78, -77, -76, -76, -75, -75, -74, -73, -73, -72, -71, -70, -70, -69, -68, -68, -67, -66, -65, -65, -64, -63, -63, -62, -61, -60, -59, -59, -58, -57, -56, -55, -55, -54, -53, -52, -51, -51, -50, -49, -48, -47, -46, -45, -44, -44, -43, -42, -41, -40, -39, -38, -37, -36, -36, -35, -34, -33, -32, -31, -30, -29, -28, -27, -26, -25, -24, -23, -22, -21, -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 36, 37, 38, 39, 40, 41, 42, 43, 44, 44, 45, 46, 47, 48, 49, 50, 51, 51, 52, 53, 54, 55, 55, 56, 57, 58, 59, 59, 60, 61, 62, 63, 63, 64, 65, 65, 66, 67, 68, 68, 69, 70, 70, 71, 72, 73, 73, 74, 75, 75, 76, 76, 77, 78, 78, 79, 80, 80, 81, 81, 82, 83, 83, 84, 84, 85, 85, 86, 86, 87, 88, 88, 89, 89, 90, 90, 91, 91, 92, 92, 93, 93, 93, 94, 94, 95, 95, 96, 96, 97, 97, 97, 98, 98, 99, 99, 99, 100, 100, 101, 101, 101, 102, 102, 102, 103, 103, 103, 104, 104, 104, 105, 105, 105, 106, 106, 106, 107, 107, 107, 108, 108, 108, 108, 109, 109, 109, 109, 110, 110, 110, 110, 111, 111, 111, 111, 112, 112, 112, 112, 113, 113, 113, 113, 113, 114, 114, 114, 114, 114, 115, 115, 115, 115, 115, 116, 116, 116, 116, 116, 116, 117, 117, 117, 117, 117, 117, 118, 118, 118, 118, 118, 118, 118, 119, 119, 119, 119, 119, 119, 119, 119, 120, 120, 120, 120, 120, 120, 120, 120, 120, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127};
const int8_t lookup_sigmoid[1792] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 29, 29, 29, 29, 29, 29, 30, 30, 30, 30, 30, 31, 31, 31, 31, 31, 31, 32, 32, 32, 32, 32, 33, 33, 33, 33, 33, 34, 34, 34, 34, 34, 35, 35, 35, 35, 35, 36, 36, 36, 36, 36, 37, 37, 37, 37, 37, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 40, 40, 40, 40, 41, 41, 41, 41, 41, 42, 42, 42, 42, 43, 43, 43, 43, 43, 44, 44, 44, 44, 45, 45, 45, 45, 45, 46, 46, 46, 46, 47, 47, 47, 47, 48, 48, 48, 48, 49, 49, 49, 49, 49, 50, 50, 50, 50, 51, 51, 51, 51, 52, 52, 52, 52, 53, 53, 53, 53, 54, 54, 54, 54, 55, 55, 55, 55, 56, 56, 56, 56, 57, 57, 57, 57, 58, 58, 58, 58, 59, 59, 59, 59, 60, 60, 60, 60, 61, 61, 61, 61, 62, 62, 62, 62, 63, 63, 63, 63, 64, 64, 64, 64, 64, 65, 65, 65, 65, 66, 66, 66, 66, 67, 67, 67, 67, 68, 68, 68, 68, 69, 69, 69, 69, 70, 70, 70, 70, 71, 71, 71, 71, 72, 72, 72, 72, 73, 73, 73, 73, 74, 74, 74, 74, 75, 75, 75, 75, 76, 76, 76, 76, 77, 77, 77, 77, 78, 78, 78, 78, 78, 79, 79, 79, 79, 80, 80, 80, 80, 81, 81, 81, 81, 82, 82, 82, 82, 82, 83, 83, 83, 83, 84, 84, 84, 84, 84, 85, 85, 85, 85, 86, 86, 86, 86, 86, 87, 87, 87, 87, 88, 88, 88, 88, 88, 89, 89, 89, 89, 89, 90, 90, 90, 90, 90, 91, 91, 91, 91, 91, 92, 92, 92, 92, 92, 93, 93, 93, 93, 93, 94, 94, 94, 94, 94, 95, 95, 95, 95, 95, 96, 96, 96, 96, 96, 96, 97, 97, 97, 97, 97, 98, 98, 98, 98, 98, 98, 99, 99, 99, 99, 99, 100, 100, 100, 100, 100, 100, 101, 101, 101, 101, 101, 101, 102, 102, 102, 102, 102, 102, 102, 103, 103, 103, 103, 103, 103, 104, 104, 104, 104, 104, 104, 104, 105, 105, 105, 105, 105, 105, 105, 106, 106, 106, 106, 106, 106, 106, 107, 107, 107, 107, 107, 107, 107, 108, 108, 108, 108, 108, 108, 108, 108, 109, 109, 109, 109, 109, 109, 109, 109, 110, 110, 110, 110, 110, 110, 110, 110, 110, 111, 111, 111, 111, 111, 111, 111, 111, 111, 112, 112, 112, 112, 112, 112, 112, 112, 112, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127};

dtype* v_LSTMAddResult =  NULL;
//uint32_t* v_hiddenStateAllTimeStepResults = NULL;
dtype *hiddenValue = NULL;
dtype* FinalLSTMOut = NULL;
bool INPUT_FREE = false;
bool POOL_FREE=false;
dstype *INPUT_TEMP_COPY = NULL;

uint32_t IN_DIM_H = 0;
uint32_t IN_DIM_W = 0;

uint32_t MAX_WTM_WIDTH = 64;

dstype * final_mul_op_result = NULL;
dstype* second_add_op_result = NULL;
dstype num_of_gates = 4;
dstype num_of_act_input = 0;
dstype* split_inp = NULL;
dstype* split_cell = NULL;
dstype* split_forget = NULL;
dstype* split_out = NULL;
dstype* cell_state_prog = NULL;
uint32_t input_length;
uint32_t* lstm_temp_holder_first_matmul = NULL;
bool INPUT_QUANT = false;
static U8 check = 0;
int pool_index = 0 ;

uint32_t *v_ACCUMULATE_RESULT_DNN;
uint32_t *v_ACCUMULATE_RESULT;

// extern int ENABLE_PACKER_OUT_DEFAULT_31_DOWN_0;

void AMBS_ReadPreg_cnn(const uint32_t out_neurons,
                                  const int32_t fMapNoValues, dstype *data,
                                  int offset, int fMap,int outputs_for_core);
void AMBS_ReadPreg_dnn(const int NPC, const uint32_t out_neurons,
                             const int32_t preg_start_loc, dstype *data);


void AMBS_ReadPreg_cnn_32bit_data(const uint32_t out_neurons,
        const int32_t fMapNoValues, int32_t *data,
        int offset, int fMap, int outputs_per_core);

void AMBS_ReadPreg_dnn_32bit_data(const int NPC, const uint32_t out_neurons,
        const int32_t preg_start_loc, int32_t *data);



bool AMBS_writeToOPM_Ex(dtype *v_data_2, const int data_size,
                               const uint32_t *v_Shape_, const int shape_size,
                               int st_loc_, bool b_log, int opm_delay);

dstype relu(dstype val);
float relu_f(float val);
int32_t relu_i(int32_t val);
float fast_sigmoid(float x);
float fast_tanh(float x);
float leaky_relu(float val, float leakage_const);
void leaky_relu_act(int featureH, int featureW, int activation, int out_neurons, float leakage_const);

void maxpool_api(int featureH, int featureW, int pool_height, int pool_width,
                 int pool_stride_h, int pool_stride_w, int out_neurons,
                 const dstype int_max_to_use);
int *softmax_helper(int *input, int input_len);

void prePool(int layer, int pool_index, int IN_DIM_H, int IN_DIM_W, int OUTPUT_NEURON, bool maxpool);
void postPool(int i);
void avgpool_api(int featureH, int featureW, int pool_height, int pool_width,
                 int pool_stride_h, int pool_stride_w, int out_neurons, int top_pad,
				 int right_pad,int bottom_pad, int left_pad);
int softmax(int featureH, int featureW, int act_type, int out_neurons);

dstype saturate(int32_t x);
dstype saturate32Bit(int32_t x);
dstype saturate16Bit(int32_t x);
dstype saturate8Bit(int32_t x);

void applyPooling(int pool_dim_X, int pool_dim_Y, uint32_t i) {
	  if(load_Models[model_ind].LAYER_POOL_FLAG[i] == 1) {
	      	prePool(i,pool_index, IN_DIM_H, IN_DIM_W, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], true);
	          maxpool_api(IN_DIM_H, IN_DIM_W, load_Models[model_ind].POOL_DIM[pool_dim_X],
	        		  load_Models[model_ind].POOL_DIM[pool_dim_Y], load_Models[model_ind].POOL_STRIDE[pool_dim_X],
					  load_Models[model_ind].POOL_STRIDE[pool_dim_Y], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], INT_MIN);
	          postPool(pool_index);
	          pool_index++;
	  } else if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 2) {
		 prePool(i,pool_index, IN_DIM_H, IN_DIM_W, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], false);
		 avgpool_api(IN_DIM_H, IN_DIM_W, load_Models[model_ind].POOL_DIM[pool_dim_X],
				 load_Models[model_ind].POOL_DIM[pool_dim_Y], load_Models[model_ind].POOL_STRIDE[pool_dim_X],
				 load_Models[model_ind].POOL_STRIDE[pool_dim_Y], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4] , load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4+3],
				 load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4+2], load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4+1]);
		 postPool(pool_index);
		 pool_index++;
	 }
}

// uint16: [0, 65535]
// int16: [-32768, 32767]
// uint8: [0, 255]
// int8: [-128, 127]
// uint4: [0, 15]
// int4: [-8, 7]
dstype saturate32Bit(int32_t x) {
	return x;
}

dstype saturate16Bit(int32_t x) {
    if (x < -32768) {
        return -32768;
    } else if (x > 32767) {
        return 32767;
    } else {
        return x;
    }
}

dstype saturate8Bit(int32_t x) {
    if (x < -128) {
        return -128;
    } else if (x > 127) {
        return 127;
    } else {
        return x;
    }
}

dstype saturate(int32_t x) {
#if ENABLE_OPM_8BIT
	return saturate8Bit(x);
#elif ENABLE_OPM_16BIT
	return saturate16Bit(x);
#elif ENABLE_OPM_32BIT
	return saturate32Bit(x);
#endif
}

void computeLayerOutputConv(int32_t* convOutput, int layerIndex, int numChannels, int height, int width, dtype* layerOut) {
	struct LayerQuantization lqd = load_Models[model_ind].layerquantDetails[layerIndex];

	float *effectiveScale = lqd.effectiveScale;
	float *effectiveBias = lqd.effectiveBiasDefault;
	int activationType = lqd.activationType;
	int effectiveBiasSparseSize = lqd.effectiveBiasSparseSize;
	int *effBiasSparseIndex = lqd.effectiveBiasIndex;
	float *effBiasSparseVals = lqd.effectiveBiasVal;
	int spatialSize = height*width;
	float actScale = lqd.actScale[0];
	int actZeroPoint = lqd.actZeroPoint[0];
	int effBiasSparsePtr = 0;
	bool hasConv1d = (lqd.layerType == 3);

#if GC_LAYER_PRINT_CNN
	if (hasConv1d)
		rprintf_color(br_cyan_fg "Conv1d pre Add NCHW: %d, %d, %d\n", numChannels, height, width);
#endif

	for (int c = 0; c < numChannels; ++c) {
		float effective_bias = effectiveBias[c];
	    float effective_scale = effectiveScale[c];

    	float effective_scale2 = lqd.effectiveScale2[c];
    	float effective_bias2 =  lqd.effectiveBias2[c];

	    for (int i = 0; i < spatialSize; ++i) {
	        int index = c * spatialSize + i;

	        if ((effectiveBiasSparseSize > 0) &&
	        	(effBiasSparseIndex[effBiasSparsePtr] == index)) {
	        	effective_bias = effBiasSparseVals[effBiasSparsePtr];
	        	effBiasSparsePtr++;
	        } else {
	        	effective_bias = effectiveBias[c];
	        }

	        float input = 0;
	        if (lqd.layerType == 2) {
			    // Adjust effective bias and scale based on activation type
	        	input = convOutput[index] * effective_scale + effective_bias;
	        	if (activationType != 2)
	        		input = saturate8Bit(roundf(input));

#if GC_LAYER_PRINT_CNN
        		rprintf_color("%d, ", (dstype)(input));
#endif


			    if (activationType == 1 || activationType == 3 || activationType == 4 || activationType == 5) {
	        		input = (input - lqd.outputZeroPoint[0]) * lqd.outputScale[0];
			    }
	        } else if (lqd.layerType == 3) {
        		input = convOutput[index] * effective_scale + effective_bias;
        		input = saturate8Bit(roundf(input));

#if GC_LAYER_PRINT_CNN
        		rprintf_color("%d, ", (dstype)(input));
#endif

        		input = saturate8Bit(roundf(input * effective_scale2 + effective_bias2));

	        	if (activationType == 1 || activationType == 3 || activationType == 4 || activationType == 5) {
	        		input = (input - lqd.outputZeroPoint[0]) * lqd.outputScale[0];
	        	}
	        }

	        int32_t res = 0;

	    	//5 = Leaky relu, 4 = Tanh, 3 = Softmax, 2 = Relu, 1 = Sigmoid, 0 = no Act
	        switch (activationType) {
	            case 1: {
	            	// Sigmoid
	            	res = (int32_t)roundf(fast_sigmoid(input) / actScale) + actZeroPoint;
	                break;
	            }
	            case 2: {
	            	if (lqd.layerType == 2) {
	            		input = relu_f(input) + actZeroPoint;
	            	}
	            	res = (int32_t)roundf(input);
	                break;
	            }
	            case 3: {
	            	// Softmax is handled separately
	            	res = (int32_t)roundf(input);
	                break;
	            }
	            case 4: {
	            	// Tanh
	            	res = (int32_t)roundf(fast_tanh(input) / lqd.actScale[0]) + lqd.actZeroPoint[0];
	                break;
	            }
	            case 5: {
	            	// Leaky Relu
	            	res = (int32_t)roundf(leaky_relu(input, lqd.leakageCoeff) / lqd.actScale[0]) + lqd.actZeroPoint[0];
	            	break;
	            }
	            case 0: {
	            	// Pass through to default.
	            }
	            default : {
	            	// No activation
	            	res = (int32_t)roundf(input);
	                break;
	            }
	        }
	        res = saturate8Bit(res);
	        // If the BatchNorm layer is present after the Activation layer.
		    if (lqd.bnMulOpSize > 0 ) {
		      float mulEffScale = lqd.bnMulOpEScale[c];
		      float mulEffBias = lqd.bnMulOpEBias[c];
		      float inputTemp = (float)res * mulEffScale;
		      int32_t roundedVal = (int32_t)roundf(inputTemp + mulEffBias);
	 	      res = roundedVal;
 	          if (lqd.bnAddOpSize > 0) {
 	            float addEffScale = lqd.bnAddOpEScale[c];
 	            float addEffBias = lqd.bnAddOpEBias[c];
 	            float addOpInput = (float)res*addEffScale;
 	            int32_t addOpRoundVal = (int32_t)roundf(addOpInput + addEffBias);
 	            res = addOpRoundVal;
 	          }
 	          res = saturate8Bit(res);
	        }
	        layerOut[index] = res;
	    }
	}

	// Handle softmax separately if required.
	softmax(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[layerIndex], numChannels*spatialSize);

	// The relu optimization cannot be used without dequantization and we should not apply relu
	// after dequantization
	int pool_dim_X = pool_index * 2;
	int pool_dim_Y = pool_index * 2 + 1;

#if GC_LAYER_PRINT_CNN
    if (load_Models[model_ind].LAYER_POOL_FLAG[layerIndex] == 1 || load_Models[model_ind].LAYER_POOL_FLAG[layerIndex] == 2) {
      rprintf_color(br_cyan_fg "\nPre pool, act applied, CNN Dims NCHW: %d, %d, %d\n", numChannels, height, width);
      for (int j = 0; j < spatialSize * numChannels; j++) {
    	  rprintf_color("%d, ", (dstype)(layerOut[j]));
      }
      rprintf_color("\n");
    }
#endif

	applyPooling(pool_dim_X, pool_dim_Y, layerIndex);

#if GC_LAYER_PRINT_CNN
	if (load_Models[model_ind].LAYER_POOL_FLAG[layerIndex] == 1 || load_Models[model_ind].LAYER_POOL_FLAG[layerIndex] == 2) {
      rprintf_color(br_cyan_fg "Post pool CNN Dims NCHW: %d, %d, %d\n", numChannels, IN_DIM_H, IN_DIM_W);
      for (int j = 0; j < IN_DIM_H * IN_DIM_W * numChannels; j++) {
    	  rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
      }
      rprintf_color("\n");
	}
#endif

}

int32_t applyActivationDNNqdq(int activationType, float input, struct LayerQuantization *lqd) {
	//5 = LeakyRelu, 4 = Tanh, 3 = Softmax, 2 = Relu, 1 = Sigmoid, 0 = no Act
    switch (activationType) {
        case 0: {
            return (int32_t)roundf(input);
        }
        case 1: {
            input = (input - lqd->outputZeroPoint[0]) * lqd->outputScale[0];
            float sigmoid_out = roundf(fast_sigmoid(input) / lqd->actScale[0]) + lqd->actZeroPoint[0];
            return (int32_t)sigmoid_out;
        }
        case 2: {
            int32_t relu_input = (int32_t)roundf(input - lqd->actZeroPoint[0]);
            return relu_i(relu_input) + lqd->actZeroPoint[0];
        }
        case 3: {
            return (int32_t)roundf(input);
        }
        case 4: {
            input = (input - lqd->outputZeroPoint[0]) * lqd->outputScale[0];
            float tanh_out = roundf(fast_tanh(input) / lqd->actScale[0]) + lqd->actZeroPoint[0];
            return (int32_t)tanh_out;
        }
        case 5: {
        	input = (input - lqd->outputZeroPoint[0])  * (lqd->outputScale[0]);
        	float lrelu_out = roundf(leaky_relu(input, lqd->leakageCoeff) / lqd->actScale[0]) + lqd->actZeroPoint[0];
        	return (int32_t)lrelu_out;
        }
        default: {
            // Handle invalid activation type, return original input
            return (int32_t)roundf(input);
        }
    }
}

void computeLayerOutputDNN(int32_t* layerIn, int layerIndex, int spatialSize, dstype* layerOut) {
	struct LayerQuantization lqd = load_Models[model_ind].layerquantDetails[layerIndex];
	float leakageCoeff = load_Models[model_ind].coeffOfLeakage[layerIndex];

	float *effectiveScale = lqd.effectiveScale;
	float *effectiveBias = lqd.effectiveBiasDefault;
	int activationType = lqd.activationType;

	//5 = LeakyRelu, 4 = Tanh, 3 = Softmax, 2 = Relu, 1 = Sigmoid, 0 = no Act
    for (int i = 0; i < spatialSize; ++i) {
        float input = ((float)layerIn[i] * effectiveScale[i] + effectiveBias[i]);
        if (activationType !=2)
        	input = saturate8Bit(roundf(input));
        int32_t res = applyActivationDNNqdq(activationType, input, &lqd);
        layerOut[i] = saturate8Bit(res);
    }

    // Extra handling required for softmax
    if (activationType == 3) {
#if GC_LAYER_PRINT_CNN
    rprintf_color("\npre softmax act DNN Dims: %d, %d\n", 1, spatialSize);

    for (int i = 0; i < spatialSize; ++i) {
    	rprintf_color("%d, ", layerOut[i]);
    }
    rprintf_color("\n");
#endif
    	float *softmax_in = (float*)malloc(sizeof(float) * spatialSize);
    	float *softmax_out = (float*)malloc(sizeof(float) * spatialSize);

    	for (int i = 0; i < spatialSize; ++i) {
    		softmax_in[i] = (layerOut[i] - lqd.outputZeroPoint[0]) * lqd.outputScale[0];
    	}

    	float_softmax(softmax_in, softmax_out, spatialSize);
    	for (int i = 0; i < spatialSize; ++i) {
    		softmax_out[i] = roundf(softmax_out[i] / lqd.actScale[0]) + lqd.actZeroPoint[0];
    		layerOut[i] = saturate8Bit(softmax_out[i]);
    	}

		// If BN layer is present after the Act layer.
		if (lqd.bnMulOpSize > 0) {
			applyFuseBNWithDense (layerOut, spatialSize, layerIndex);
		}
    	free(softmax_in);
    	free(softmax_out);
    }
}

void computeLayerActDNN(uint32_t i) {
      relu_act(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      sigmoid_act(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      tanh_act(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      int softmaxOutput = softmax(1,1,load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      leaky_relu_act(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], load_Models[model_ind].coeffOfLeakage[i]);
}

void applyFuseBNWithDense(int32_t* layerIn, int out_neurons, int layer) {
	struct LayerQuantization lqd = load_Models[model_ind].layerquantDetails[layer];
    dstype input;
	for (int i = 0; i < out_neurons; i++) {
      // If the BatchNorm layer is present before the Actrivation layer.
      if (lqd.bnMulOpSize > 0 ) {
        float mulEffScale = lqd.bnMulOpEScale[i];
        float mulEffBias = lqd.bnMulOpEBias[i];
        input = layerIn[i];

        float inputTemp = (float)input * mulEffScale;
        int32_t roundedVal = (int32_t)roundf(inputTemp + mulEffBias);
         input = saturate(roundedVal);
         // If Batch Norm have Add Op layer.
         if (lqd.bnAddOpSize > 0) {
           float addEffScale = lqd.bnAddOpEScale[i];
           float addEffBias = lqd.bnAddOpEBias[i];
           float addOpInput = (float)input*addEffScale;
           int32_t addOpRoundVal = (int32_t)roundf(addOpInput + addEffBias);
           input = saturate(addOpRoundVal);
         }
      }
      layerIn[i] = input;
	}
}

void computeLayerOutputQdq(int32_t* layerIn, int layerIndex, int numChannels, int height, int width, dtype* layerOut) {
	struct LayerQuantization lqd = load_Models[model_ind].layerquantDetails[layerIndex];
	if (lqd.layerType == 1) {
		computeLayerOutputDNN(layerIn, layerIndex, width, layerOut);
	} else if (lqd.layerType == 2 || lqd.layerType == 3) {
		computeLayerOutputConv(layerIn, layerIndex, numChannels, height, width, layerOut);
	}
}

void computeLayerActCNN(uint32_t i, char* actName) {
      // We combine the maxpool and relu into one operator to save on
      // number of cycles spent.
      int pool_dim_X = pool_index * 2;
      int pool_dim_Y = pool_index * 2 + 1;
      if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 1 &&
          (load_Models[model_ind].LAYER_ACT_FLAG[i] == 2 && load_Models[model_ind].IS_MODEL_HAVE_BN != 1)) {
        prePool(i,pool_index, IN_DIM_H, IN_DIM_W, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], true);
        maxpool_api(IN_DIM_H, IN_DIM_W, load_Models[model_ind].POOL_DIM[pool_dim_X],
        		load_Models[model_ind].POOL_DIM[pool_dim_Y], load_Models[model_ind].POOL_STRIDE[pool_dim_X],
				load_Models[model_ind].POOL_STRIDE[pool_dim_Y], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], 0);
        postPool(pool_index);
        pool_index++;
        return;
      }

      relu_act(IN_DIM_H,IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      sigmoid_act(IN_DIM_H, IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      tanh_act(IN_DIM_H, IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      int softmaxOutput = softmax(IN_DIM_H, IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
	  leaky_relu_act(IN_DIM_H,IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], load_Models[model_ind].coeffOfLeakage[i]);

      if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2) && load_Models[model_ind].layerBatchNormDetails[i].actLayerPos == 2) {
		#if GC_LAYER_PRINT_CNN
		  rprintf_color(br_cyan_fg "post %s act and pre Batch Norm: %d, %d, %d\n", actName, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W);
		  for (int j = 0; j< IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
			rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
		  }
		  rprintf_color("\n");
		#endif
    	  fuse_bn_layer_with_prev_layer(IN_DIM_H, IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], i);
		#if GC_LAYER_PRINT_CNN
        char* poolFlag = "";
    	if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 1 || load_Models[model_ind].LAYER_POOL_FLAG[i] == 2)  {
    	  if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 1 && load_Models[model_ind].LAYER_ACT_FLAG[i] != 2)
    		  poolFlag = "and pre MaxPool";
    	  else if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 2) {
    		  poolFlag = "and pre AveragePool";
    	  }
    	  rprintf_color(br_cyan_fg "post %s act and post Batch Norm %s: %d, %d, %d\n", actName, poolFlag, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W);
    	  for (int j = 0; j< IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
            rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
    	  }
    	  rprintf_color("\n");
    	}
		#endif
      }

		#if GC_LAYER_PRINT_CNN
		if (load_Models[model_ind].BNLayerInfoFromH5File[i] == 0 &&
				load_Models[model_ind].LAYER_ACT_FLAG[i] != 0)  {
		  char* layerPoolFlag = "";
		  if (load_Models[model_ind].LAYER_ACT_FLAG[i] != 2 && load_Models[model_ind].LAYER_POOL_FLAG[i] == 1) {
			  layerPoolFlag = "and pre MaxPool ";
		  } else if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 2) {
			  layerPoolFlag = "and pre Average pool ";
		  }
		  rprintf_color(br_cyan_fg "post %s act %s: %d, %d, %d\n", actName, layerPoolFlag, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W);
		  for (int j = 0; j< IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
			rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
		  }
		  rprintf_color("\n");
		}
		#endif
	  applyPooling(pool_dim_X, pool_dim_Y, i);
}

// Get the smallest negative number that can be represented within the given number of bits
int getMinBoundary(int numOfBits)
{
	switch(numOfBits)
	{
		case 8:
			return _8_BIT_MIN;

		case 16:
			return _16_BIT_MIN;

		// default is 32 bits
		default:
			return _32_BIT_MIN;
	}
}

void setup_packerout_settings() {
	// Packer out is the default in CNN mode.
	// In DNN mode, its not set so 0, 31 is selected by default.
if (load_Models[model_ind].SHIFT_ALGO == 2)
	neuron_bit_select(7, 38);
else if (load_Models[model_ind].SHIFT_ALGO == 4)
	neuron_bit_select(0, 31);
else if (load_Models[model_ind].SHIFT_ALGO == 1)
	neuron_bit_select(0, 31);
else if (load_Models[model_ind].SHIFT_ALGO == 3)
	neuron_bit_select(0, 31);
}

// Perform some hardware setup before execution
void setup_hardware_device_S9_() {
#if GC_PRINTF_OUT
  rprintf_color(br_blue_fg "\r\n-----------------------------------------------"
                           "---------------------------------------------------"
                           "--------------------------------------\r\n");
  rprintf_color(br_cyan_fg
                "THIS TASK-CODE IS AUTO-GENARATED on 2022-02-03 19:44:28+0530 "
                "BY THE GPX-COMPILER Version: 7.3002\r\n");
  rprintf_color(cyan_fg "AUTHOR: channa@ambientscientific.ai\r\n");
#endif
  WIDTH_BITS = Get_OPM_WTM_WidthBits(OPM_WIDTH, WTM_WIDTH);
#ifndef ADC_PIPE
#ifdef CNN_MODEL
  SETUP_HARDWARE_REGS(WIDTH_BITS, load_Models[model_ind].packer_out, true);
#else
  SETUP_HARDWARE_REGS(WIDTH_BITS, load_Models[model_ind].packer_out, false);
#endif
#endif


#if defined(CNN_MODEL)
  setup_packerout_settings();
#endif

#ifdef DNN_MODEL
  AI_CORE_SigmoidWorkAround(); /* use this if sigmoid activation fn used for
                                  inference */
#endif

  HWREG_WRITE32(0x3A800000, WIDTH_BITS);

  NEURONS_PER_CORE = MAX_WTM_WIDTH / WTM_WIDTH;

  // PREG_ZEROIN_ALL_CORES(false);
  //	WTM_ZEROIN_ALL_CORES();    //AI_CORE_ClearWeightMemory();

  //	NVIC_EnableIRQ(AON_IRQn);
  // rprintf_color(br_blue_fg "\r\n------------------\r\n");

} //! END OF THE MAIN TASK... SUCCESS!!

#ifndef USE_COMPILER_MICROCODE
void wr_generic_ucode_c(int k) {
  int depth;
  uint32_t address = 0x100;
  uint32_t ucode[256] = {0};

  uint32_t ucode_size =
      sizeof(ucode_hex_generic[k]) / sizeof(ucode_hex_generic[k][0]);

  /*for(int i=0; i< ucode_size ; i++)
  {
          ucode[i] = ucode_hex_generic[k][i];
  }*/

  for (depth = 0; depth < 256; depth++) {
    volatile uint8_t *addr = 0x3A600000 + ((address + depth) << 2);
    *(uint32_t *)(addr) = ucode_hex_generic[k][depth];
    //*(uint32_t *)(addr) = ucode[depth];
    // print_two("\n\rUCODE DBG:", ( addr ), "", ucode_hex_generic[k][depth]);
  }
}
#endif

// These two dummy functions are present for legacy reasons in DNN path
void print_pregs() {}
void print_ucode() {}

// Note: Don't place print statements within this function because
// We are executing at a lower frequency
//
// This function writes the ucode for the batch and then executes it.

#pragma GCC push_options
#pragma GCC optimize("-O0")
extern uint8_t mx8_rt_yield(void);
extern void mx8_rt_clear_aon(void);
void execute_generic_ucode(int batch) {

#ifdef SENSOR_SIM_DEMO
#ifdef ADC_PIPE
  WIDTH_BITS = Get_OPM_WTM_WidthBits(OPM_WIDTH, WTM_WIDTH);
  AI_CORE_LoadBias(expRes, sizeof(expRes) / sizeof(U32), WT_WIDTH_16, 0x8,
                   core);
#endif
#endif

#ifdef INCREASE_FREQUENCY
  HWREG_WRITE32(0X2F000054, 2); // restoring previous clock to 10Mhz

  // TRACE_Init(10000000);
#endif

#ifndef USE_COMPILER_MICROCODE
  wr_generic_ucode_c(batch);
#else
  wr_generic_ucode(batch); // use mcode from the compiler
#endif

  // HWREG_WRITE32(0x3A800000, WIDTH_BITS);			//! Stop the
  // uCode engine

  uint32_t start_mc_bits =
      WIDTH_BITS | EN_UNCTR; //! command to start uCode engine

  mx8_rt_clear_aon();   /* [rt] a late AON interrupt from an interleaved ADC sample must not end this run */
  HWREG_WRITE32(0x3A800000, start_mc_bits);

  while (1 != AON_int)
    ; // WAIT FOR INTERRUPT
  // DO_INFERENCE_LOGIC();
  AON_int = 0;

  // After interupt also sensor values are updating if we not disable ADC sensor.
//  SADC_DISABLE();

  //    reg_delay(1000);
  /*Stop the uCode engine */
  HWREG_WRITE32(0x3A800000, WIDTH_BITS);
  if (mx8_rt_yield()) setup_hardware_device_S9_();   /* [rt] ECG sample after the run; then redo the gc AON setup */

#ifdef INCREASE_FREQUENCY
  HWREG_WRITE32(0X2F000054, 0); // increased clock to 40Mhz to increase speed
  // TRACE_Init(40000000); // This trace is required only when there is a change
  // in frequency
#endif
}
#pragma GCC pop_options

#if defined(CNN_MODEL)
// Print intermediate CNN or DNN layer in CNN path
void result_validation_conv(int j, int out_neurons) {
  int32_t valuecol1, valuecol2, valuecol3, valuecol4, valuecol5, valuecol6,
      valuecol7, valuecol8;
  uint32_t core_addr = 0x3A100000;
#if GC_CNN_LAYER_PRINTF_OUT
  rprintf_color("READING THE GENERATED RESULT...\r\n\n");
#endif
  // print more than 8 neurons with 8 bit WTM.
  uint32_t core_count = out_neurons / (MAX_WTM_WIDTH / WTM_WIDTH);
  if ((out_neurons % (MAX_WTM_WIDTH / WTM_WIDTH)) > 0)
    core_count = core_count + 1;

  for (int core = 0; core < core_count; core++) {
#if GC_CNN_LAYER_PRINTF_OUT
    rprintf_color("CORE %d\r\n", core);
#endif
    int off1 = 0x48;
    int off2 = 0xC8;

    for (int preg = 18; preg <= 30; preg++) {
      HWREG_READ32((core_addr + (0x100000 * (core)) + off1), valuecol1);
      HWREG_READ32((core_addr + (0x100000 * (core)) + off2), valuecol2);
      HWREG_READ32((core_addr + (0x100000 * (core)) + off1 + 0x100), valuecol3);
      HWREG_READ32((core_addr + (0x100000 * (core)) + off2 + 0x100), valuecol4);
      if (WTM_WIDTH == 8) {
        HWREG_READ32((core_addr + (0x100000 * (core)) + off1 + 0x200),
                     valuecol5);
        HWREG_READ32((core_addr + (0x100000 * (core)) + off2 + 0x200),
                     valuecol6);
        HWREG_READ32((core_addr + (0x100000 * (core)) + off1 + 0x300),
                     valuecol7);
        HWREG_READ32((core_addr + (0x100000 * (core)) + off2 + 0x300),
                     valuecol8);
      }

#if GC_CNN_LAYER_PRINTF_OUT
      if (WTM_WIDTH == 8) {
        rprintf_color(magenta_fg bold_ "%08X : ",
                      (core_addr + (0x100000 * (core)) + off1));
        rprintf_color(cyan_fg bold_
                      " %08X\t%08X\t%08X\t%08X\t%08X\t%08X\t%08X\t%08X\r\n",
                      valuecol1, valuecol2, valuecol3, valuecol4, valuecol5,
                      valuecol6, valuecol7, valuecol8);
      } else {
        rprintf_color(magenta_fg bold_ "%08X : ",
                      (core_addr + (0x100000 * (core)) + off1));
        rprintf_color(cyan_fg bold_ " %08X\t%08X\t%08X\t%08X\r\n", valuecol1,
                      valuecol2, valuecol3, valuecol4);
      }
#endif
      off1 = off1 + 4;
      off2 = off2 + 4;
    }
  }
}
#endif

// Print intermediate output for DNN path
void result_validation(int j, int32_t actFlag) {
  int32_t valuecol1, valuecol2, valuecol3, valuecol4;
  int32_t valuecol5, valuecol6, valuecol7, valuecol8;
  uint32_t core_addr = 0x3A100000;
#if GC_DNN_LAYER_PRINTF_OUT
  rprintf_color("\r\nREADING THE GENERATED RESULT...\r\n");
#endif
  int T_CORES = NO_OF_CORES;

  // Change the DNN layers result PREG from PREG 1 to PREG 0.
  // With Activation case, changed the PREG from PREG 2 to PREG 0.
  // Now Both With Activation and Without Activation results will be store in
  // PREG 0.
  for (int core = 0; core < T_CORES; core++) {
    HWREG_READ32((core_addr + (0x100000 * core) + 0x0), valuecol1);
    HWREG_READ32((core_addr + (0x100000 * core) + 0x80), valuecol2);
    HWREG_READ32((core_addr + (0x100000 * core) + 0x100), valuecol3);
    HWREG_READ32((core_addr + (0x100000 * core) + 0x180), valuecol4);
    if (WTM_WIDTH == 8) {
      HWREG_READ32((core_addr + (0x100000 * core) + 0x200), valuecol5);
      HWREG_READ32((core_addr + (0x100000 * core) + 0x280), valuecol6);
      HWREG_READ32((core_addr + (0x100000 * core) + 0x300), valuecol7);
      HWREG_READ32((core_addr + (0x100000 * core) + 0x380), valuecol8);
    }
#if GC_DNN_LAYER_PRINTF_OUT
    if (WTM_WIDTH == 8) {
      rprintf_color(magenta_fg bold_ "%08X : ",
                    (core_addr + (0x100000 * core) + 0x4));
      rprintf_color(cyan_fg bold_ " %08X\t%08X\t%08X\t%08X\t", valuecol1,
                    valuecol2, valuecol3, valuecol4);
      rprintf_color(cyan_fg bold_ " %08X\t%08X\t%08X\t%08X\r\n", valuecol5,
                    valuecol6, valuecol7, valuecol8);
    } else {
      rprintf_color(magenta_fg bold_ "%08X : ",
                    (core_addr + (0x100000 * core) + 0x4));
      rprintf_color(cyan_fg bold_ " %08X\t%08X\t%08X\t%08X\r\n", valuecol1,
                    valuecol2, valuecol3, valuecol4);
    }
#endif
  }
}

#if defined(CNN_MODEL)
// Read preg for CNN layer in CNN path
void read_continuous_preg(int fMap, int fMapNoValues, int batch,
                          int numInputGridsPerBatchC, int kSplits,
                          int out_neurons, dtype *v_KERNEL) {
  int offset = batch * numInputGridsPerBatchC +
               kSplits * MAX_KERNELS_PER_SPLIT * IN_DIM_H * IN_DIM_W;
  int output_per_core = 64/WTM_WIDTH;
  AMBS_ReadPreg_cnn(out_neurons, fMapNoValues, v_KERNEL, offset, fMap, output_per_core);
}

// Read preg for DNN layer in CNN path
void read_continuous_preg_dnn(uint32_t neuronSplitInd,
                              uint32_t neurons_per_batch) {
  int offset = neuronSplitInd * MAX_INPUTS_PER_OPM_LOC_DNN;

  AMBS_ReadPreg_dnn(NEURONS_PER_CORE, neurons_per_batch, PREG_ZERO,
		  v_OUTPUTS + offset);
}

// Read preg for DNN layer in CNN path if ARM Side Shift Enabled
void read_continuous_preg_dnn_arm_shift(uint32_t neuronSplitInd,
                              uint32_t neurons_per_batch, uint32_t *ACCUMLATE_RESULT_DNN) {
  int offset = neuronSplitInd * MAX_INPUTS_PER_OPM_LOC_DNN;

  AMBS_ReadPreg_dnn_32bit_data(NEURONS_PER_CORE, neurons_per_batch, PREG_ZERO,
		  ACCUMLATE_RESULT_DNN + offset);
}

void read_continuous_preg_cnn_arm_shift(int fMap, int fMapNoValues, int batch,
                          int numInputGridsPerBatchC, int kSplits,
                          int out_neurons, uint32_t *v_KERNEL) {
  int offset = batch * numInputGridsPerBatchC +
               kSplits * MAX_KERNELS_PER_SPLIT * IN_DIM_H * IN_DIM_W;
  int output_per_core = 64/WTM_WIDTH;
  AMBS_ReadPreg_cnn_32bit_data(out_neurons, fMapNoValues, v_KERNEL, offset, fMap, output_per_core);
}
#endif

#if defined(CNN_MODEL)
// Perform maxpool for the input image
// Combine relu with Maxpool when
void maxpool_api(int featureH, int featureW, int pool_height, int pool_width,
                 int pool_stride_h, int pool_stride_w, int out_neurons,
                 const dstype int_max_to_use) {

  if (pool_height != 0 && pool_width != 0) {
    uint32_t pool_dimension_h = ((featureH - pool_height) / pool_stride_h) + 1;
    uint32_t pool_dimension_w = ((featureW - pool_width) / pool_stride_w) + 1;
    dtype *v_POOL = (dtype *)malloc(sizeof(dtype) * pool_dimension_h *
                                    pool_dimension_w * out_neurons);
    dstype *v_SIGNED_OUTS = (dstype *)v_INPUTS_PAD;

#if GC_MAX_POOL_LAYER_PRINTF_OUT
    rprintf_color(cyan_fg bold_ "\r\nMAX OUT: %dx%dx%d\r\n", out_neurons,
                  pool_dimension_h, pool_dimension_w);
#endif

    uint32_t index = 0;
    dstype int_max = int_max_to_use;

    int ks = pool_height * featureW;
    int feature_sq = featureH * featureW;

    for (int ch = 0; ch < feature_sq * out_neurons; ch += feature_sq) {
      for (int i = 0; i + ks <= feature_sq; i += featureW * pool_stride_h) {
        for (int j = 0; j < (featureW - pool_width + 1); j += pool_stride_w) {
          for (int k = 0; k < ks; k += featureW) {
            for (int l = 0; l < pool_width; l++) {
              int_max = MAX(int_max, v_SIGNED_OUTS[i + j + k + l + ch]);
            }
          }
          v_POOL[index++] = int_max;
          int_max = int_max_to_use;
        }
      }
    }

#if GC_MAX_POOL_LAYER_PRINTF_OUT
    for (int i = 0; i < pool_dimension_h * pool_dimension_w * out_neurons;
         i++) {
      rprintf_color("%d ", (dstype)v_POOL[i]);
    }
    rprintf_color(cyan_fg bold_ "\n");
#endif
    if(!POOL_FREE)
    {
    	free(v_OUTPUTS);
    }
    v_OUTPUTS = v_POOL;
    IN_DIM_H = pool_dimension_h;
    IN_DIM_W = pool_dimension_w;
  }
}

dstype relu(dstype val) {
	return (val <= 0) ? 0 : val;
}

int32_t relu_i(int32_t val) {
	return (val <= 0) ? 0 : val;
}

float relu_f(float val) {
	return (val <= 0) ? 0 : val;
}

// Handle relu activation
void relu2(int H, int W, int C, dstype* arr) {
    // IF RELU ACT ENABLED
    for (int i = 0; i < H * W * C; i++) {
      dstype val = arr[i];
      arr[i] = relu(val);
    }
}

//Perform average pool for the input image.
void avgpool_api(int featureH, int featureW, int pool_height, int pool_width,
                 int pool_stride_h, int pool_stride_w, int out_neurons, int top_pad,
				 int right_pad,int bottom_pad, int left_pad) {

  if (pool_height != 0 && pool_width != 0) {
    uint32_t pool_dimension_h = ((featureH - pool_height) / pool_stride_h) + 1;
    uint32_t pool_dimension_w = ((featureW - pool_width) / pool_stride_w) + 1;

    // Gives dimensions to be considered valid elements to
    // include in number of elements in average.
    uint16_t valid_dim_height_start = top_pad;
    uint16_t valid_dim_height_end = featureH - bottom_pad;
    uint16_t valid_dim_width_start = left_pad;
    uint16_t valid_dim_width_end = featureW - right_pad;

    dtype *v_POOL = (dtype *)malloc(sizeof(dtype) * pool_dimension_h *
                                    pool_dimension_w * out_neurons);
    dstype *v_SIGNED_OUTS = (dstype *)v_INPUTS_PAD;

#if GC_AVG_POOL_LAYER_PRINTF_OUT
    rprintf_color(cyan_fg bold_ "\r\nMAX OUT: %dx%dx%d\r\n", out_neurons,
                  pool_dimension_h, pool_dimension_w);
#endif

    uint32_t index = 0;
    long avg_val = 0;
    int valid_elements = 0;

    int ks = pool_height * featureW;
    int feature_sq = featureH * featureW;

    for (int ch = 0; ch < feature_sq * out_neurons; ch += feature_sq) {
    	int h_at = 0;
      for (int i = 0; i + ks <= feature_sq; i += featureW * pool_stride_h) {
    	  int w_at = 0;
        for (int j = 0; j < (featureW - pool_width + 1); j += pool_stride_w) {
        	 avg_val = 0;
        	 valid_elements = 0;
        	 int pool_h = h_at;
          for (int k = 0; k < ks; k += featureW) {
        	  int pool_w = w_at;
            for (int l = 0; l < pool_width; l++) {
            	if((pool_h >= valid_dim_height_start && pool_h < valid_dim_height_end) &&
            			(pool_w >= valid_dim_width_start && pool_w < valid_dim_width_end))
            		valid_elements++;
              avg_val += v_SIGNED_OUTS[i + j + k + l + ch];
              pool_w++;
            }
            pool_h++;
          }
          if (load_Models[model_ind].size_quant > 0) {
            int32_t acc = 0;
            acc = avg_val > 0 ? (avg_val + valid_elements / 2) / valid_elements
                   : (avg_val - valid_elements / 2) / valid_elements;
            v_POOL[index++] =  (dstype)acc;
          } else {
            v_POOL[index++] =  (dstype)roundf((float)avg_val/(float)valid_elements);
          }
          w_at += pool_stride_w;
        }
        h_at += pool_stride_h;
      }
    }

#if GC_AVG_POOL_LAYER_PRINTF_OUT
    for (int i = 0; i < pool_dimension_h * pool_dimension_w * out_neurons;
         i++) {
      rprintf_color(cyan_fg bold_ "%08X ", v_POOL[i]);
      if ((i + 1) % pool_dimension_w == 0)
        rprintf_color(br_yellow_fg bold_ "\r\n");
      if ((i + 1) % (pool_dimension_h * pool_dimension_w) == 0)
        rprintf_color(br_yellow_fg bold_ "\r\n");
    }
#endif
    if(!POOL_FREE)
    {
    	free(v_OUTPUTS);
    }
    v_OUTPUTS = v_POOL;
    IN_DIM_H = pool_dimension_h;
    IN_DIM_W = pool_dimension_w;
  }
}

//Handle padding for pooling layers
void prePool(int layer, int pool_index, int IN_DIM_H, int IN_DIM_W,
											   int OUTPUT_NEURON, bool maxpool)
{
	//Call padding input
	padding_input(layer+1,load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4] , load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4+3],
			load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4+2], load_Models[model_ind].POOL_PADDING_SIZE[pool_index*4+1],
	      			  IN_DIM_H, IN_DIM_W,0,OUTPUT_NEURON, maxpool);
	//free output memory
	if (load_Models[model_ind].POOL_PADDING_SIZE[pool_index * 4] != 0 || load_Models[model_ind].POOL_PADDING_SIZE[pool_index * 4 + 1] != 0 ||
			load_Models[model_ind].POOL_PADDING_SIZE[pool_index * 4 + 2] != 0 || load_Models[model_ind].POOL_PADDING_SIZE[pool_index * 4 + 3] != 0)
	{
		POOL_FREE=true;
	    free(v_OUTPUTS);
	    v_OUTPUTS = NULL;
	}
	else {
		POOL_FREE=false;
	}
}

//Handle post pool memory management
void postPool(int i)
{
	if (load_Models[model_ind].POOL_PADDING_SIZE[i * 4] != 0 || load_Models[model_ind].POOL_PADDING_SIZE[i * 4 + 1] != 0 ||
			load_Models[model_ind].POOL_PADDING_SIZE[i * 4 + 2] != 0 || load_Models[model_ind].POOL_PADDING_SIZE[i * 4 + 3] != 0) {
	    	  	  	  free(v_INPUTS_PAD);
	    	  	  	  v_INPUTS_PAD = NULL;
	      }
}

// Handle relu activation
void relu_act(int featureH, int featureW, int activation, int out_neurons) {
  if (activation == 2) {
	  relu2(featureH, featureW, out_neurons, v_OUTPUTS);
  }
}

float leaky_relu(float val, float leakage_const) {
    // IF LEAKY-RELU ACT ENABLED
	if (val >= 0) {
    	  return val;
	} else {
    	  return ((float)val * leakage_const);
	}
}

void leaky_relu2(int featureH, int featureW, int out_neurons, float leakage_const) {
    // IF LEAKY-RELU ACT ENABLED
    for (int i = 0; i < featureH * featureW * out_neurons; i++) {
      dstype val = v_OUTPUTS[i];
      v_OUTPUTS[i] = (dstype)roundf(leaky_relu(val, leakage_const));
    }
}

// Handle leaky-relu activation
void leaky_relu_act(int featureH, int featureW, int activation, int out_neurons, float leakage_const) {
  if (activation == 5) {
	  leaky_relu2(featureH, featureW, out_neurons, leakage_const);
  }
}

// Custom fast sigmoid function using the exp function
float fast_sigmoid(float x) {
    if (x <= -7.0) return 0.0;
    else if (x >= 7.0) return 1.0;
    return 1.0 / (1.0 + expf(-x));
}

// Custom fast tanh function using the exp function
float fast_tanh(float x) {
    if (x <= -4.0f) return -1.0f;
    if (x >= 4.0f)  return 1.0f;
    float exp_2x = expf(2 * x);
    return (exp_2x - 1) / (exp_2x + 1);
}

// Multiply the Conv/Dense layer output with BN layer Mul op Constants in Conv1D/Gemm case.
// Add op constants will add the Multiplication result if trainable true case in Conv1D/Gemm case.
// Conv1D->Mul and Conv1D->Mul->Add (if trainable true)
// Gemm->Mul and Gemm->Mul->Add (if trainable true)
// Fusing Batch Norm layer with Conv layer using python script in Conv2D case.
void fuse_bn_layer_with_prev_layer(int featureH, int featureW, int activation, int out_neurons, int layer) {
    int eachSplitVals = out_neurons;
    dstype val;
    int numInputValues = featureH * featureW;
    float mulConstVal;
      if (load_Models[model_ind].convLayerBNStatus[layer] == 2) {
    	if (load_Models[model_ind].layerBatchNormDetails[layer].layerDepth ==1 && out_neurons > 1) {
    	  numInputValues = featureH * featureW * out_neurons;
    	}
        int l = 0;
        for ( int i = 0; i < load_Models[model_ind].layerBatchNormDetails[layer].layerDepth; i++) {
          float mulConstVal = load_Models[model_ind].layerBatchNormDetails[layer].bnMulOpValues[i];
          float AddConstValue = load_Models[model_ind].layerBatchNormDetails[layer].bnAddOpValues[i];
          for (int j = numInputValues*i; j < numInputValues*(i+1); j++) {
            val = v_OUTPUTS[l];
            float mulRes = (float)val * mulConstVal;
            v_OUTPUTS[l] =  (int)roundf(mulRes + AddConstValue);
            l++;
          }
        }
      } else {
        for (int i = 0; i < featureH * featureW * out_neurons; i++) {
          val = v_OUTPUTS[i];
          mulConstVal = load_Models[model_ind].layerBatchNormDetails[layer].bnMulOpValues[0];
         v_OUTPUTS[i] =  (int)roundf((float)val * mulConstVal);
        }
      }
}

void lstm_fuse_bn_layer_with_prev_layer(int out_neurons, int layer, int lstm_layer) {
    dstype val;
    float mulConstVal;
      if (load_Models[model_ind].convLayerBNStatus[layer] == 2) {
        int l = 0;
        int LSTM_Time_Step_Count = load_Models[model_ind].LSTM_TIME_STEP_COUNT[lstm_layer];
        int LSTM_Hidden_Shape_Count = load_Models[model_ind].LSTMHiddenStateShape[lstm_layer];
        if (load_Models[model_ind].RETURN_SEQUENCES[lstm_layer] == 0) {
        	LSTM_Time_Step_Count = 1;
        }
        for ( int i = 0; i < LSTM_Time_Step_Count; i++) {
          for (int j = 0; j < LSTM_Hidden_Shape_Count; j++) {
            float mulConstVal = load_Models[model_ind].layerBatchNormDetails[layer].bnMulOpValues[j];
            float AddConstValue = load_Models[model_ind].layerBatchNormDetails[layer].bnAddOpValues[j];
            val = v_OUTPUTS[l];
            float mulRes = (float)val * mulConstVal;
            v_OUTPUTS[l] =  (int)roundf(mulRes + AddConstValue);
            l++;
          }
        }
      } else {
        for (int i = 0; i < out_neurons; i++) {
          val = v_OUTPUTS[i];
          mulConstVal = load_Models[model_ind].layerBatchNormDetails[layer].bnMulOpValues[0];
         v_OUTPUTS[i] =  (int)roundf((float)val * mulConstVal);
        }
      }
}

dstype generic_relu_act(dstype input) {
	return ((input>0) ? input:0);
}


dstype generic_sigmoid_act(dstype input) {
      dstype result;

      if (input < -896) {
    	  result = 0;
      } else if (input >= 896) {
    	  result = 128;
      } else {
    	  result = lookup_sigmoid[input+896];
      }
      return result;
}

dstype generic_hardsigmoid_act(dstype input) {
	float val = input / 128.0;
	dstype result;
	if (val <= -3) {
		result = 0;
	}
	else if (val >= 3)
	{
		result = 128;
	}
	else {
		result = (val/6 + 0.5) * 128;
	}

    return result;
}

dstype generic_tanh_act(dstype input) {
      dstype result;
      int32_t x = input+384;

      if (x < 0) {
    	  result = -128;
      } else if (x >= 768) {
    	  result = 128;
      } else {
    	  uint8_t raw = lookup_tanh[x];
    	  result = (int8_t)raw;     // cast to signed
      }
      return (dstype)result;
}

dstype generic_lstm_recurrent_act(int input, int layer)
{
	switch(load_Models[model_ind].LSTM_RECACTIVATION[layer])
	{
	case 1: return generic_sigmoid_act(input);
	case 2: return generic_relu_act(input);
	case 4: return generic_tanh_act(input);
	case 6: return generic_hardsigmoid_act(input);
	}
}

dstype generic_lstm_act(int input,int layer)
{
	switch(load_Models[model_ind].LSTM_ACTIVATION[layer])
	{
	case 1: return generic_sigmoid_act(input);
	case 2: return generic_relu_act(input);
	case 4: return generic_tanh_act(input);
	case 6: return generic_hardsigmoid_act(input);
	}

}

void hardsigmoid_act(int featureH, int featureW, int activation, int out_neurons) {
	  if (activation == 6) {
	    for (int i = 0; i < featureH * featureW * out_neurons; i++) {
	      v_OUTPUTS[i] = generic_hardsigmoid_act(v_OUTPUTS[i]);
	    }
	  }
}
void sigmoid_act(int featureH, int featureW, int activation, int out_neurons) {
  if (activation == 1) {
    for (int i = 0; i < featureH * featureW * out_neurons; i++) {
      v_OUTPUTS[i] = generic_sigmoid_act(v_OUTPUTS[i]);
    }
  }
}

void tanh_act(int featureH, int featureW, int activation, int out_neurons) {
  if (activation == 4) {
    for (int i = 0; i < featureH * featureW * out_neurons; i++) {
    	v_OUTPUTS[i] = generic_tanh_act(v_OUTPUTS[i]);
    }
  }
}

// Helper function for computing softmax
// We don't perform softmax computation, we use a "expf" table instead.

void float_softmax(float* input, float* output, int length) {
    float max_val = input[0];
    float sum = 0.0;

    // Find the maximum value in the input array for numerical stability
    for (int i = 1; i < length; i++) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }

    // Calculate the exponentials and their sum
    for (int i = 0; i < length; i++) {
        output[i] = expf(input[i] - max_val); // Subtract max_val for numerical stability
        sum += output[i];
    }

    // Normalize the values to make them sum to 1
    for (int i = 0; i < length; i++) {
        output[i] /= sum;
    }
}

int softmax(int featureH, int featureW, int act_type, int out_neurons) {
    if (act_type != 3) {
    	return -1;
    }

	int spatialSize = featureH * featureW * out_neurons;
	float *softmax_in = (float*)malloc(sizeof(float) * spatialSize);
	float *softmax_out = (float*)malloc(sizeof(float) * spatialSize);

	for (int i = 0; i < spatialSize; i++) {
		if(load_Models[model_ind].SHIFT_ALGO == 2) {
		  int softmaxInput = v_OUTPUTS[i];
		  softmax_in[i] = roundf((float)softmaxInput/128.0);
		} else {
		  softmax_in[i] = (dstype)v_OUTPUTS[i];
		}
	}

	float_softmax(softmax_in, softmax_out, spatialSize);

	int32_t maxv = _8_BIT_MIN;
	int di = 0;

	for (int i = 0; i < spatialSize; i++) {
		v_OUTPUTS[i] = (dstype)(128*softmax_out[i]);
		if ((dstype)v_OUTPUTS[i] > (dstype)maxv) {
			di = i;
			maxv = v_OUTPUTS[i];
		}
	}
#if (SOFTMAX_OBJECT_DESCRIPTION && GC_PROFILE)

    get_object_decription(di);

#endif

    free(softmax_in);
    free(softmax_out);

    return di;
}


// Channel_Last Changes start here
dstype* input_transpose(dstype* inp, uint32_t inputDimH, uint32_t inputDimW,
                        uint32_t channels, bool channel_first, int layer)

{
	uint32_t flattenedSize = inputDimH * inputDimW * channels;
	uint32_t totalSize = sizeof(dtype) * flattenedSize;
	dstype* transpose_out;
	transpose_out = (dstype*) malloc(totalSize);
    if(channel_first)
	{
		for(int i=0; i<flattenedSize ; i++)
		{
			int h_nhwc = i / (inputDimW * channels);
			int w_nhwc = (i % (inputDimW * channels)) / channels;
			int c_nhwc = i % channels;

			int j = (c_nhwc*inputDimH*inputDimW)+w_nhwc+(h_nhwc * inputDimW);
			transpose_out[j]=inp[i];
		}
	}
    else
    {
    	for(int i=0; i<flattenedSize ; i++)
    	{
    		int c_nchw = i / (inputDimH * inputDimW);
    		int h_nchw = (i % (inputDimH * inputDimW)) / inputDimW;
    		int w_nchw = i % inputDimW;

    		int j = h_nchw * inputDimW * channels + w_nchw * channels + c_nchw;
    		transpose_out[j]=inp[i];
    	}
    }
    if(layer == 0) {
// freeing memory of first layer is only done when the data is copied. This
// should not happen when there is sensor data in any case.
    	if ((GC_ENABLE_MULTI_RUN_SAME_INPUT) || (inp != inputs[model_ind].v_INPUTS)) {
#ifndef SENSOR_SIM_DEMO
    		free(inp);
#endif
    	}
    } else {
    	free(inp); //freeing memory, to avoid multiple copies.
    }
	return transpose_out;
}
//Channel_Last Changes end here

// In this function, we skip the padding if it is not there, we copy the data
// from start channel offset to end channel offset into v_INPUTS_PAD.
//
// If we have padding, we perform padding along with copy data from start and
// end channel offset.
//
// TODO: Eliminate this padding, while taking a 5x5 part of image for 5x5
// kernel, add the padding there to optimize for space.
//
// The below example is not flattened for to make it easier to understand.
//
// Example:
//
// Input:
// [[ 1  2  3  4  5]
//  [ 6  7  8  9 10]
//  [11 12 13 14 15]
//  [16 17 18 19 20]]
//
// Output:
// [[ 0  0  0  0  0  0  0]
//  [ 0  1  2  3  4  5  0]
//  [ 0  6  7  8  9 10  0]
//  [ 0 11 12 13 14 15  0]
//  [ 0 16 17 18 19 20  0]
//  [ 0  0  0  0  0  0  0]]
void padding_input(int layer, uint32_t padding_top, uint32_t padding_right,
                   uint32_t padding_bottom, uint32_t padding_left,
                   uint32_t inputDimH, uint32_t inputDimW,
                   uint32_t startChannel, uint32_t endChannel,bool MAX_POOL) {

  uint32_t numberOfChannels = endChannel - startChannel;
  uint32_t PaddedDimH = inputDimH + padding_top + padding_bottom;
  uint32_t PaddedDimW = inputDimW + padding_left + padding_right;

  uint32_t flattenedSize = PaddedDimH * PaddedDimW * numberOfChannels;
  uint32_t totalSize = sizeof(dtype) * flattenedSize;
  uint32_t totalElementsInInputImage = inputDimH * inputDimW;

  int copy_offset = startChannel * totalElementsInInputImage;
  int is_valid_padding =
      !(padding_top | padding_right | padding_bottom | padding_left);

  if (is_valid_padding && layer == 0) {
    v_INPUTS_PAD = p_INPUTS_FLAT_GLOBAL + copy_offset;
    return;
  } else if (is_valid_padding) {
    v_INPUTS_PAD = v_OUTPUTS + copy_offset;
    return;
  } else {
	  if (check != 0) {
		  free(v_INPUTS_PAD);
		  v_INPUTS_PAD = NULL;
	  }
    v_INPUTS_PAD = (dtype *)malloc(totalSize);
    if(MAX_POOL)
    {
    	for (int i = 0; i < flattenedSize; i++) {
    	  v_INPUTS_PAD[i]=INT_MIN;
    }
    }
    else
    {
    	for (int i = 0; i < flattenedSize; i++) {
    		v_INPUTS_PAD[i] = 0;
    	}
    }
  }

  int index = 0, pos = 0;

  // This loop steps from the first channel to the next until all channels are
  // exhausted
  for (int i = startChannel * totalElementsInInputImage;
       i < startChannel * totalElementsInInputImage +
               totalElementsInInputImage * numberOfChannels;
       i += totalElementsInInputImage) {
    // Skipping the top rows of padding
    index += PaddedDimW * padding_top;

    for (int dimX = i; dimX < i + totalElementsInInputImage;
         dimX += inputDimW) {
      // Skipping the padding on the left side
      index += padding_left;
      for (int dimY = dimX; dimY < dimX + inputDimW; dimY++) {
        if (layer == 0) {
          v_INPUTS_PAD[index++] = p_INPUTS_FLAT_GLOBAL[dimY];
        } else {
          v_INPUTS_PAD[index++] = v_OUTPUTS[dimY];
        }
      }
      // Skipping the padding on the right side
      index += padding_right;
    }
    // Skipping the padding on the bottom of the image
    index += PaddedDimW * padding_bottom;
  }
  IN_DIM_H = PaddedDimH;
  IN_DIM_W = PaddedDimW;
}

#endif

void stop_ucode_engine() {

  HWREG_WRITE32(0x3A800000, WIDTH_BITS); //! Stop the uCode engine
}

#if defined(CNN_MODEL)
// Perform padding for input image if applicable and
// pre-calculate the constants required.
void cnn_opm_layout(uint32_t layer, int32_t kernelHeight, uint32_t kernelWidth,
                    uint32_t stride_h, uint32_t stride_w, uint32_t channelsStart,
                    uint32_t channelsEnd, uint32_t padding_top,
                    uint32_t padding_right, uint32_t padding_bottom,
                    uint32_t padding_left) {

  padding_input(layer, padding_top, padding_right, padding_bottom, padding_left,
                IN_DIM_H, IN_DIM_W, channelsStart, channelsEnd,false);

  uint32_t numberOfChannels = channelsEnd - channelsStart;
  uint32_t kernelArea = kernelHeight * kernelWidth;

  uint32_t featureRow = (IN_DIM_H - kernelHeight) / stride_h + 1;
  uint32_t featureColumn = (IN_DIM_W - kernelWidth) / stride_w + 1;

  uint32_t ind = 0;
  uint32_t elementsPerInputGrid = kernelArea * numberOfChannels;
  uint32_t numInputGrids = featureRow * featureColumn;

  uint32_t numInputGridSplits =
      (elementsPerInputGrid + MAX_INPUTS_PER_OPM_LOC_CNN - 1) /
      MAX_INPUTS_PER_OPM_LOC_CNN;

  // Get the number of input grids supported per batch
  uint32_t numInputGridsPerBatch =
      MAX_INPUTGRIDS_PER_FRAME / numInputGridSplits;

  // Calculate the number of input batches
  uint32_t numInputBatches =
      (numInputGrids + numInputGridsPerBatch - 1) / numInputGridsPerBatch;
  N_OF_FRAMES = numInputBatches;

  TOTAL_INPUTS = elementsPerInputGrid * numInputGrids;
  MAX_INPUTS_PER_BATCH = numInputGridsPerBatch * elementsPerInputGrid;

#if GC_CNN_INFO_PRINT
  rprintf_color(br_cyan_fg "INPUT_DIM: %d X %d\r\n", IN_DIM_H, IN_DIM_W);
  rprintf_color(br_cyan_fg "KERNEL_DIM: %d X %d\r\n", kernelHeight,
                kernelWidth);
  rprintf_color(br_cyan_fg "FEATURE_MAP_DIM: %d X %d\r\n\r\n", featureRow,
                featureColumn);
  rprintf_color(br_cyan_fg "MAX_INPUTGRIDS_PER_FRAME: %d\r\n",
                MAX_INPUTGRIDS_PER_FRAME);
  rprintf_color(br_cyan_fg "NO_OF_INPUT_GRIDS: %d\r\n", numInputGrids);
  rprintf_color(br_cyan_fg "NO_OF_INPUT_GRID_SPLITS: %d\r\n",
                numInputGridSplits);
  rprintf_color(br_cyan_fg "NO_OF_INPUT_GRIDS_PER_BATCH: %d\r\n",
                numInputGridsPerBatch);
  rprintf_color(br_cyan_fg "NO_OF_FRAMES: %d\r\n", N_OF_FRAMES);
#endif
}
#endif

// Runs one DNN layer in DNN path. This way of execution is applicable
// Only to DNN models without Relu activation. This can only handle
// Sigmoid and Tanh.
// Here are the steps performed:
// 1. It handles 2's complement for the input
// 2. Handles splits if any
// 3. Writes the input to OPM
// 4. Write preg and WTM
// 5. Execute ucode
// 6. Print the layer output if required
// 7. The the preg output for it to be used as input for next layer
void run_model(int32_t actFlag) //! Function Definition
{
#if GC_PRINTF_OUT
  rprintf_color(br_cyan_fg "\r\nExecuting the Model...\r\n");
#endif
  int32_t opm_delay_ = 100;
  int OPM_OFFSET = OPM_WIDTH / 8;

  int bi = 0;

  for (int i = 0; i < load_Models[model_ind].N_OF_FEATURES; i++) {
    dstype x_data = p_INPUTS_FLAT_GLOBAL[i];
    if (x_data < 0) {
      if(x_data == Int_Min) {
          x_data++;
      }
      p_INPUTS_FLAT_GLOBAL[i] = ((~x_data + 1) | (sign_bit << OPM_WIDTH - 1));
    }
  }

  for (int j = 0; j < N_OF_FRAMES; j++) {
#ifndef ADC_PIPE
    uint16_t opm_s_loc = 0;

    int numOfOPMSplits = load_Models[model_ind].N_OF_FEATURES / MAX_INPUTS_PER_OPM_LOC_DNN;

    int TOTAL_VALUES = load_Models[model_ind].N_OF_FEATURES;

    if ((load_Models[model_ind].N_OF_FEATURES % MAX_INPUTS_PER_OPM_LOC_DNN) > 0)
      numOfOPMSplits += 1;

    const uint32_t v_frame_shape[] = {1, MAX_INPUTS_PER_OPM_LOC_DNN};

    for (int ns = 0; ns < numOfOPMSplits; ns++, opm_s_loc++) {

      // Second last flag (OPM FLAG)
      AMBS_writeToOPM_Ex(_P2((p_INPUTS_FLAT_GLOBAL + bi), v_frame_shape),
                         opm_s_loc * OPM_OFFSET, false, opm_delay_);

      bi += MAX_INPUTS_PER_OPM_LOC_DNN < TOTAL_VALUES
                ? MAX_INPUTS_PER_OPM_LOC_DNN
                : TOTAL_VALUES;

      TOTAL_VALUES = TOTAL_VALUES - MAX_INPUTS_PER_OPM_LOC_DNN;
    }
#endif // ADC_PIPE

    for (int k = 0; k < N_OF_MC_BLOCKS; k++) {
#if GC_PRINTF_OUT
      rprintf_color(br_cyan_fg
                    "\r\nInitializing Hardware Device for Block %d ...\r\n",
                    k);
#endif

      WTM_ZEROIN_ALL_CORES();

      PREG_ZEROIN_ALL_CORES(0);

      write_pregs(k);

      write_wtm(k);

      // WRITE_ACT(pBuf);

#if GC_PRINTF_OUT
      rprintf_color("WRITTEN BIASES, WEIGHTS, ACTIVATION...\r\n");
      rprintf_color("EXECUTING MICROCODE...\r\n");
#endif
      //				reg_delay(200);

      execute_generic_ucode(k);
    }

#if GC_DNN_LAYER_PRINTF_OUT
      result_validation(j, actFlag);
#endif // GC_DNN_LAYER_PRINTF_OUT
  }

#ifdef ADC_PIPE
  I2S_DISABLE(core);
  SADC_DISABLE();
#endif
}

#if defined(CNN_MODEL)

void process_lstm_gate_arm(int index, int layer,int num_of_inputs, dstype* preg_addr, int (*activation_func)(int,int)) {
	int pos = index * num_of_inputs;
	int ind = 0;
    for (int k = pos; k < pos + num_of_inputs; k++) {
    	preg_addr[ind]=activation_func(v_LSTMAddResult[k],layer);
    	ind++;
    }
}

void lstm_split_add_result_arm(int layer) {
	    process_lstm_gate_arm(0, layer,num_of_act_input, split_inp, generic_lstm_act);   // Input gate
	    process_lstm_gate_arm(1, layer,num_of_act_input, split_out, generic_lstm_act);   // Output gate
	    process_lstm_gate_arm(2, layer,num_of_act_input, split_forget, generic_lstm_act);   // Forget gate
	    process_lstm_gate_arm(3, layer,num_of_act_input, split_cell, generic_lstm_recurrent_act);      // Cell gate
}


/* Steps:
*  1. Split the result of Add from the previous batch and call activations on them,
*     thus creating 4 gates.
*  2. Execute the UCode of the last batch which will have Mul, Mul and Add on
*     Forget Gate, Input Gate and Cell Gate.
*  3. The Cell State after the current iteration = Result of the above Add op
*  4. The last Tanh and Mul of Output Gate will be done here on Arm
*  5. The Hidden State after the current iteration = Result of the above Mul op on Arm
*/
void run_lstm_mul_layer(uint32_t *pUCODE_Index, uint32_t BLOCKS, uint32_t in_neurons,
        uint32_t out_neurons, uint32_t actFlag, uint32_t layer, uint32_t Sequence)
{
	// Step 1

	lstm_split_add_result_arm(layer);
    second_add_op_result = (dstype *)malloc(sizeof(dstype) * num_of_act_input);

    for(int i = 0; i<num_of_act_input; i++)
    {
    	//cell_state_prog[i]=(split_forget[i] * cell_state_prog[i])>>7;
    	//split_cell[i]= (split_cell[i] * split_inp[i])>>7;
    	second_add_op_result[i] = ((split_forget[i] * cell_state_prog[i]) + (split_cell[i] * split_inp[i])) >> 7 ;
    }
    free(cell_state_prog);
    cell_state_prog = NULL;
    cell_state_prog= second_add_op_result;

    // Step 4
    dstype second_tanh_result[num_of_act_input];
    final_mul_op_result = (dstype *)malloc(sizeof(dstype) * num_of_act_input);

    for(int i = 0; i < num_of_act_input; i++) {
    	second_tanh_result[i] = generic_lstm_recurrent_act(second_add_op_result[i],layer);
        final_mul_op_result[i] = (second_tanh_result[i] * split_out[i])>>7;
    }

    free(hiddenValue);
    hiddenValue = final_mul_op_result;
    if(load_Models[model_ind].RETURN_SEQUENCES[layer] == 1) {
   		  int ind=0;
   		  for(int s = Sequence * load_Models[model_ind].LSTMHiddenStateShape[layer]; s < load_Models[model_ind].LSTMHiddenStateShape[layer] * (Sequence + 1); s++)
   		  {
   			  FinalLSTMOut[s]= hiddenValue[ind];
   		  	  ind++;
   		  }
   	  }
   	  else
   	  {
   		  FinalLSTMOut = hiddenValue;
   	  }
    free(v_LSTMAddResult);
    v_LSTMAddResult = NULL;
}


void arm_shift_helper(uint32_t *v_ACCUMULATE_RESULT, uint32_t out_neurons, dstype *v_OUT, int layer) {
	int prev_layer = layer - 1;
	/* [ecg-noise-classifier] fix: ArmShift drops biases (Conv bias written to PREG as Q7 into
	 * a Q14 accumulator, Gemm bias compiled as zeros). Add the missing Q14 part per output
	 * channel/neuron before the >>7. Accumulator layout is NCHW, so channel = i / spatial.
	 * Table generated by gpx_compile/gen_bias_fix.py; regenerate after every recompile. */
	const int32_t *bias_corr = 0;
	uint32_t bias_spatial = 1;
	if (layer >= 0 && layer < ECG_BIAS_FIX_LAYERS && load_Models[model_ind].LAYER_TYPE[layer] != 3 &&
	    load_Models[model_ind].N_OF_OUTPUT_NEURONS[layer] == ecg_bias_corr_n[layer]) {
		bias_corr = ecg_bias_corr[layer];
		bias_spatial = out_neurons / ecg_bias_corr_n[layer];
	}
	for(int i = 0; i < out_neurons; i++) {
		int element = v_ACCUMULATE_RESULT[i];
		if (bias_corr)
			element += bias_corr[i / bias_spatial];
		int32_t res = 0;
		if(load_Models[model_ind].LAYER_TYPE[layer] == 3)
		{
			res = (dstype)(element >> 7);
			INPUT_QUANT = true;
		}
		else {
		if ((prev_layer >= 0) &&
		    ((load_Models[model_ind].LAYER_ACT_FLAG[layer] == 1 || load_Models[model_ind].LAYER_ACT_FLAG[layer] == 4 || load_Models[model_ind].BNLayerInfoFromH5File[layer] == 1 ) &&
		    (load_Models[model_ind].LAYER_ACT_FLAG[prev_layer] == 1 || load_Models[model_ind].LAYER_ACT_FLAG[prev_layer] == 4 || load_Models[model_ind].LAYER_TYPE[prev_layer] == 3 ||
		    		load_Models[model_ind].BNLayerInfoFromH5File[prev_layer] == 1))) {
		  if (load_Models[model_ind].IS_MODEL_HAVE_BN == 1) {
			float deqRes = element / 128.0;
			res = roundf(deqRes);
		  } else  {
			res = (element >> 7);
		  }
		  INPUT_QUANT = true;
		} else if ((prev_layer >= 0) &&
		    (load_Models[model_ind].LAYER_ACT_FLAG[prev_layer] == 1 || load_Models[model_ind].LAYER_ACT_FLAG[prev_layer] == 4 || load_Models[model_ind].LAYER_TYPE[prev_layer] == 3 ||
		     load_Models[model_ind].BNLayerInfoFromH5File[prev_layer] == 1) ) {
		  if (load_Models[model_ind].IS_MODEL_HAVE_BN == 1) {
			float deqRes = element / 128.0;
			deqRes = deqRes / 128.0;
		    res = roundf(deqRes);
		  } else {
		    res = (element >> 14);
		  }
		  INPUT_QUANT = false;
		} else if (load_Models[model_ind].LAYER_ACT_FLAG[layer] == 1 || load_Models[model_ind].LAYER_ACT_FLAG[layer] == 4 || load_Models[model_ind].BNLayerInfoFromH5File[layer] == 1) {
			/* [ecg-noise-classifier] fix: a sigmoid/tanh layer fed by a ReLU/linear layer gets a
			 * Q7*Q7 = Q14 accumulator here. The SDK passed it unshifted to the Q7 sigmoid/tanh LUT
			 * (valid range +/-896 = +/-7.0), so every non-tiny logit saturated. Shift to Q7 like the
			 * ReLU path does. Only for float-trained, non-BN models (the case this project uses). */
			if (prev_layer >= 0 && load_Models[model_ind].IS_MODEL_HAVE_BN != 1 &&
			    load_Models[model_ind].BNLayerInfoFromH5File[layer] != 1) {
				res = (element >> 7);
			} else {
				res = (element);
			}
			INPUT_QUANT = true;
		} else {
		  if (load_Models[model_ind].IS_MODEL_HAVE_BN == 1) {
			float deqRes = element / 128.0;
			res = roundf(deqRes);
		  } else {
			res = (element >> 7);
		  }
		  INPUT_QUANT = false;
		}
		v_OUT[i] = saturate(res);
	  }
	}
	free(v_ACCUMULATE_RESULT);
	v_ACCUMULATE_RESULT = NULL;
	lstm_temp_holder_first_matmul = NULL;
}


// Runs one DNN layer in CNN path.
// Here are the steps performed:
// 1. It handles 2's complement for the input
// 2. Handles splits if any
// 3. Writes the input to OPM
// 4. Write preg and WTM
// 5. Execute ucode
// 6. Print the layer output if required
// 7. The the preg output for it to be used as input for next layer
void run_dnn_layer(uint32_t *pUCODE_Index, uint32_t BLOCKS, uint32_t in_neurons,
                   uint32_t out_neurons, uint32_t actFlag,
                   uint32_t layer, bool lstm_second, bool lstm_ind) //! Function Definition
{
  uint32_t total_size = sizeof(dtype) * out_neurons;
  int i =0;
  if(load_Models[model_ind].SHIFT_ALGO == 4 || load_Models[model_ind].SHIFT_ALGO == 1) {
    if(!lstm_second) {
      v_ACCUMULATE_RESULT_DNN = (uint32_t *)malloc(sizeof(uint32_t) * out_neurons);
      lstm_temp_holder_first_matmul = v_ACCUMULATE_RESULT_DNN;
  	  for (; i < out_neurons - (out_neurons % 4); i += 4) {
  		v_ACCUMULATE_RESULT_DNN[i] = 0x0;
  		v_ACCUMULATE_RESULT_DNN[i + 1] = 0x0;
  		v_ACCUMULATE_RESULT_DNN[i + 2] = 0x0;
  		v_ACCUMULATE_RESULT_DNN[i + 3] = 0x0;
  	  }
  	  for (; i < out_neurons; i++) {
  		v_ACCUMULATE_RESULT_DNN[i] = 0x0;
  	  }
  }
  else
  {
	  v_ACCUMULATE_RESULT_DNN = lstm_temp_holder_first_matmul;
  }
 }

  // Multiply the input by 128 is only required for PackerOut.
if(load_Models[model_ind].SHIFT_ALGO == 2) {
  if (layer == 0 && (!lstm_second)) {
	  for (int i = 0; i< in_neurons; i++) {
		  v_INPUTS_PAD[i] *= 128;
	  }
  }
}

  if((!((load_Models[model_ind].SHIFT_ALGO == 2) && lstm_second)) && !((load_Models[model_ind].SHIFT_ALGO == 4) && lstm_second))
  {
  v_OUTPUTS = (dtype *)malloc(total_size);
  i = 0;
  for (; i < out_neurons - (out_neurons % 4); i += 4) {
    v_OUTPUTS[i] = 0x0;
    v_OUTPUTS[i + 1] = 0x0;
    v_OUTPUTS[i + 2] = 0x0;
    v_OUTPUTS[i + 3] = 0x0;
  }
  for (; i < out_neurons; i++) {
    v_OUTPUTS[i] = 0;
  }
  }
#if GC_PRINTF_OUT
  rprintf_color(br_cyan_fg "\r\nExecuting the Model...\r\n");
#endif
  int32_t opm_delay_ = 100;
  int OPM_OFFSET = OPM_WIDTH / 8;

  int neuronSplits = (out_neurons + MAX_INPUTS_PER_OPM_LOC_DNN - 1) /
                     MAX_INPUTS_PER_OPM_LOC_DNN;

  uint32_t neurons_per_batch = MAX_INPUTS_PER_OPM_LOC_DNN;

  if (load_Models[model_ind].LAYER_ACT_FLAG[layer - 1] != 2 || load_Models[model_ind].LAYER_ACT_FLAG[layer - 1] != 1) {
    for (int i = 0; i < in_neurons; i++) {
      dstype x_data = v_INPUTS_PAD[i];
      if (x_data < 0) {
        if(x_data == Int_Min) {
            x_data++;
        }
        x_data = ((~x_data + 1) | (sign_bit << OPM_WIDTH - 1));
        v_INPUTS_PAD[i] = x_data;
      }
    }
  }
  for (int j = 0; j < neuronSplits; j++) {
    if (j == (neuronSplits - 1)) {
      neurons_per_batch = out_neurons - (j * MAX_INPUTS_PER_OPM_LOC_DNN);
    }

    uint32_t maxOpmValuesPerBatch = MAX_INPUTS_PER_OPM_LOC_CNN * MAX_OPM_LOCS;

    uint32_t opmBatches =
        (in_neurons + maxOpmValuesPerBatch - 1) / maxOpmValuesPerBatch;

    int bi = 0;

    uint32_t opmBatchSplits = maxOpmValuesPerBatch;

    for (int opmBatchIterator = 0; opmBatchIterator < opmBatches;
         opmBatchIterator++) {

      if (opmBatchIterator == (opmBatches - 1)) {
        opmBatchSplits = in_neurons - (opmBatchIterator * maxOpmValuesPerBatch);
      }

      uint16_t opm_s_loc = 0;

      int TOTAL_VALUES = opmBatchSplits;

      int numOfOPMSplits = (opmBatchSplits + MAX_INPUTS_PER_OPM_LOC_CNN - 1) /
                           MAX_INPUTS_PER_OPM_LOC_CNN;
      const uint32_t v_frame_shape[] = {1, MAX_INPUTS_PER_OPM_LOC_CNN};

      for (int ns = 0; ns < numOfOPMSplits; ns++, opm_s_loc++) {

        AMBS_writeToOPM_Ex(_P2((v_INPUTS_PAD + bi), v_frame_shape),
                           opm_s_loc * OPM_OFFSET, false, opm_delay_);

        bi += MAX_INPUTS_PER_OPM_LOC_CNN < TOTAL_VALUES
                  ? MAX_INPUTS_PER_OPM_LOC_CNN
                  : TOTAL_VALUES;

        TOTAL_VALUES = TOTAL_VALUES - MAX_INPUTS_PER_OPM_LOC_CNN;
      }

#ifndef GC_DEBUG_MODE
      main_graph();
      result_validation(j, actFlag);
#else
      for (int k = 0; k < BLOCKS; k++) {
        int UCODE_INC = *pUCODE_Index;
#if GC_PRINTF_OUT
        rprintf_color(br_cyan_fg
                      "\r\nInitializing Hardware Device for Block %d ...\r\n",
                      k);
#endif

        WTM_ZERO_CUSTOM_SLICES(numOfOPMSplits);
        PREG_ZERO_CLEAR(0, NEURONS_PER_CORE);
        write_pregs(UCODE_INC);
        write_wtm(UCODE_INC);

#if GC_PRINTF_OUT
        rprintf_color("WRITTEN BIASES, WEIGHTS, ACTIVATION...\r\n");
        rprintf_color("EXECUTING MICROCODE...\r\n");
#endif

        execute_generic_ucode(UCODE_INC);

        (*pUCODE_Index)++;
#if GC_DNN_LAYER_PRINTF_OUT
        result_validation(j, actFlag);
#endif
      }

if(load_Models[model_ind].SHIFT_ALGO == 4 || load_Models[model_ind].SHIFT_ALGO == 1)
    read_continuous_preg_dnn_arm_shift(j,neurons_per_batch, v_ACCUMULATE_RESULT_DNN);
else
    read_continuous_preg_dnn(j, neurons_per_batch);

#endif
    }
  }

if (load_Models[model_ind].SHIFT_ALGO == 4) {
    if(lstm_ind)
    {
       if(lstm_second) {
 	    arm_shift_helper(v_ACCUMULATE_RESULT_DNN, out_neurons, v_OUTPUTS, layer); // Frees v_ACCUMULATE
       }
       else
       {
    	   if(!(INPUT_QUANT)) {
    		   for(int i =0; i<out_neurons;i++)
    		   {
    			   v_ACCUMULATE_RESULT_DNN[i] = v_ACCUMULATE_RESULT_DNN[i]*128;
    		   }
    	   }
       }
    }
    else
      arm_shift_helper(v_ACCUMULATE_RESULT_DNN, out_neurons, v_OUTPUTS, layer);
}

  // Don't free the memory allocation when getting static input data and input
  // from sensors


  if (layer == 0) {
#if GC_ENABLE_MULTI_RUN_SAME_INPUT
#ifndef SENSOR_SIM_DEMO
   if(!lstm_ind)
	  free(p_INPUTS_FLAT_GLOBAL);
   	  p_INPUTS_FLAT_GLOBAL = NULL;
#endif
#endif
  } else if (layer > 0) {
    if(!lstm_ind) {
    	free(v_INPUTS_PAD);
    	v_INPUTS_PAD = NULL;
    }
  }

#endif
}


// If there is a 5x5 kernel, extract it from the Input image for CNN to write to
// OPM
void get_flattened_values(uint32_t inputDimH, uint32_t inputDimW,
                          uint32_t kernelHeight, uint32_t kernelWidth,
                          uint32_t stride_h,uint32_t stride_w, uint32_t channelsStart,
                          uint32_t channelsEnd, dtype *v_FRAME, int *xOffset,
                          int *yOffset, uint32_t fMap, uint32_t iter_bounds) {
  int i = *xOffset;
  int j = *yOffset;

  uint32_t ind = 0;

  int loc_p = i + j;

  for (int ch = channelsStart; ch < channelsEnd; ch++) {
    for (int k = 0; k < kernelHeight * inputDimW; k += inputDimW) {
      int loc = loc_p + k + ch * fMap;
      for (int l = 0; l < kernelWidth; l++) {
        v_FRAME[ind++] = v_INPUTS_PAD[loc + l];
      }
    }
  }

  *yOffset += stride_w;

  if (*yOffset >= iter_bounds) {
    *yOffset = 0;
    *xOffset += inputDimW * stride_h;
  }
}

void get_flattened_values5(uint32_t inputDimH, uint32_t inputDimW,
                           uint32_t kernelHeight, uint32_t kernelWidth,
                           uint32_t stride_h, uint32_t stride_w, uint32_t channelsStart,
                           uint32_t channelsEnd, dtype *v_FRAME, int *xOffset,
                           int *yOffset, uint32_t fMap, uint32_t iter_bounds) {
  int i = *xOffset;
  int j = *yOffset;

  uint32_t ind = 0;

  int loc_p = i + j;

  for (int ch = channelsStart; ch < channelsEnd; ch++) {
    int loc = loc_p + 0 + ch * fMap;
    int loc1 = loc + inputDimW;
    int loc2 = loc1 + inputDimW;
    int loc3 = loc2 + inputDimW;
    int loc4 = loc3 + inputDimW;

    v_FRAME[ind++] = v_INPUTS_PAD[loc];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 3];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 4];

    v_FRAME[ind++] = v_INPUTS_PAD[loc1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 3];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 4];

    v_FRAME[ind++] = v_INPUTS_PAD[loc2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2 + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2 + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2 + 3];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2 + 4];

    v_FRAME[ind++] = v_INPUTS_PAD[loc3];
    v_FRAME[ind++] = v_INPUTS_PAD[loc3 + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc3 + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc3 + 3];
    v_FRAME[ind++] = v_INPUTS_PAD[loc3 + 4];

    v_FRAME[ind++] = v_INPUTS_PAD[loc4];
    v_FRAME[ind++] = v_INPUTS_PAD[loc4 + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc4 + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc4 + 3];
    v_FRAME[ind++] = v_INPUTS_PAD[loc4 + 4];
  }

  *yOffset += stride_w;

  if (*yOffset >= iter_bounds) {
    *yOffset = 0;
    *xOffset += inputDimW * stride_h;
  }
}

void get_flattened_values3(uint32_t inputDimH, uint32_t inputDimW,
                           uint32_t kernelHeight, uint32_t kernelWidth,
                           uint32_t stride_h, uint32_t stride_w, uint32_t channelsStart,
                           uint32_t channelsEnd, dtype *v_FRAME, int *xOffset,
                           int *yOffset, uint32_t fMap, uint32_t iter_bounds) {
  int i = *xOffset;
  int j = *yOffset;

  uint32_t ind = 0;

  int loc_p = i + j;

  for (int ch = channelsStart; ch < channelsEnd; ch++) {
    int loc = loc_p + ch * fMap;
    int loc1 = loc + inputDimW;
    int loc2 = loc1 + inputDimW;
    v_FRAME[ind++] = v_INPUTS_PAD[loc];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2 + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc2 + 2];
  }

  *yOffset += stride_w;

  if (*yOffset >= iter_bounds) {
    *yOffset = 0;
    *xOffset += inputDimW * stride_h;
  }
}

void get_flattened_values2(uint32_t inputDimH, uint32_t inputDimW,
                           uint32_t kernelHeight, uint32_t kernelWidth,
                           uint32_t stride_h, uint32_t stride_w, uint32_t channelsStart,
                           uint32_t channelsEnd, dtype *v_FRAME, int *xOffset,
                           int *yOffset, uint32_t fMap, uint32_t iter_bounds) {
  int i = *xOffset;
  int j = *yOffset;

  uint32_t ind = 0;

  int loc_p = i + j;

  for (int ch = channelsStart; ch < channelsEnd; ch++) {
    int loc = loc_p + ch * fMap;
    int loc1 = loc + inputDimW;
    v_FRAME[ind++] = v_INPUTS_PAD[loc];
    v_FRAME[ind++] = v_INPUTS_PAD[loc + 1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1];
    v_FRAME[ind++] = v_INPUTS_PAD[loc1 + 1];
  }

  *yOffset += stride_w;

  if (*yOffset >= iter_bounds) {
    *yOffset = 0;
    *xOffset += inputDimW * stride_h;
  }
}


// Run CNN Layer.
void run_cnn_model_helper(uint32_t *pUCODE_Index, uint32_t layer,
                   uint32_t kernelHeight, uint32_t kernelWidth, uint32_t stride_h, uint32_t stride_w ,
                   uint32_t activation_flag, uint32_t out_neurons,
                   uint32_t channels, uint32_t BLOCKS, uint32_t padding_top,
                   uint32_t padding_left, uint32_t padding_bottom,
                   uint32_t padding_right, int inputDimCurrentLayerH, int inputDimCurrentLayerW,
				   uint32_t MAX_CHANNELS_PER_BATCH,  int32_t opm_delay_, uint32_t kernelArea,
				   int OPM_OFFSET, uint32_t featureMapDimensionH, uint32_t featureMapDimensionW,
				   dtype *v_KERNEL, uint32_t* v_ACCUMULATE_RESULT_LOCAL) {

	  // Allocate memory for all kernels
	  uint32_t totalSizeForKernel =
	      sizeof(dtype) * featureMapDimensionH * featureMapDimensionW * out_neurons;

	#if GC_DEBUG
	  HWREG_WRITE32(0x40000400, DEBUG_COUNTER);
	  DEBUG_COUNTER++;
	#endif

	  uint32_t elementsPerChannel = kernelArea;
	  MAX_CHANNELS_PER_BATCH =
	      (MAX_INPUTGRIDS_PER_FRAME * MAX_INPUTS_PER_OPM_LOC_CNN) /
	      elementsPerChannel;

	  uint32_t channelSplits =
	      (channels + MAX_CHANNELS_PER_BATCH - 1) / MAX_CHANNELS_PER_BATCH;

	  int kernelSplits =
	      (out_neurons + MAX_KERNELS_PER_SPLIT - 1) / MAX_KERNELS_PER_SPLIT;

	#if GC_CNN_INFO_PRINT
	  rprintf_color(br_cyan_fg "FEATURE_MAP_DIMENSION: %d\r\n",
	                featureMapDimension);
	  rprintf_color(br_cyan_fg "SIZE_OF_KERNEL: %d\r\n", totalSizeForKernel);
	  rprintf_color(br_cyan_fg "KERNEL_SPLITS: %d\r\n\r\n", kernelSplits);
	#endif
	  // LOOPING OVER KERNEL_SPLITS
	  uint32_t neurons_to_read;
	  if (out_neurons <= MAX_KERNELS_PER_SPLIT)
	    neurons_to_read = out_neurons;
	  else
	    neurons_to_read = MAX_KERNELS_PER_SPLIT;

	  for (int kSplits = 0; kSplits < kernelSplits; kSplits++) {

	    if (kSplits < (kernelSplits - 1)) {
	    } else {
	      neurons_to_read = out_neurons - (kSplits * MAX_KERNELS_PER_SPLIT);
	    }

	    int TOTAL_VALUES;

	    uint32_t lastChannel = channels;
	    uint32_t firstChannel = 0;

	#if GC_CNN_INFO_PRINT
	    rprintf_color(br_cyan_fg "ELEMENTS_PER_CHANNEL: %d\r\n",
	                  elementsPerChannel);
	    rprintf_color(br_cyan_fg "MAX_CHANNELS_PER_BATCH: %d\r\n",
	                  MAX_CHANNELS_PER_BATCH);
	    rprintf_color(br_cyan_fg "CHANNEL_SPLITS: %d\r\n\r\n", channelSplits);
	#endif
	    uint32_t numberOfChannels;
	    for (int channelSplitIndex = 0; channelSplitIndex < channelSplits;
	         channelSplitIndex++) {
	      int indexTrackerX = 0;
	      int indexTrackerY = 0;

	      IN_DIM_H = inputDimCurrentLayerH;
	      IN_DIM_W = inputDimCurrentLayerW;

	      if (channelSplitIndex < (channelSplits - 1)) {
	        numberOfChannels = MAX_CHANNELS_PER_BATCH;
	        firstChannel = channelSplitIndex * numberOfChannels;
	        lastChannel = firstChannel + numberOfChannels;
	      } else {
	        numberOfChannels =
	            channels - (channelSplitIndex * MAX_CHANNELS_PER_BATCH);
	        firstChannel = channelSplitIndex * MAX_CHANNELS_PER_BATCH;
	        lastChannel = firstChannel + numberOfChannels;
	      }

	      uint32_t elementsPerInputGridC = kernelArea * numberOfChannels;

	      uint32_t numInputGridSplitsC =
	          (elementsPerInputGridC + MAX_INPUTS_PER_OPM_LOC_CNN - 1) /
	          MAX_INPUTS_PER_OPM_LOC_CNN;

	      // Get the number of input grids supported per batch
	      uint32_t numInputGridsPerBatchC =
	          MAX_INPUTGRIDS_PER_FRAME / numInputGridSplitsC;

	      cnn_opm_layout(layer, kernelHeight, kernelWidth, stride_h, stride_w, firstChannel,
	                     lastChannel, padding_top, padding_right, padding_bottom,
	                     padding_left);

	      check = 1;
	      uint32_t fMapH = (IN_DIM_H - kernelHeight) / stride_h + 1;
	      uint32_t fMapW = (IN_DIM_W - kernelWidth) / stride_w + 1;

	      int padded_dimension_h = IN_DIM_H;
	      int padded_dimension_w = IN_DIM_W;

	      uint32_t padded_dim_sq = padded_dimension_h * padded_dimension_w;
	      uint32_t iter_bounds = IN_DIM_W - kernelWidth + 1;
	      // FOR THE NEXT LAYER
	      IN_DIM_H = fMapH;
	      IN_DIM_W = fMapW;
	      uint32_t fMap = fMapH * fMapW;

	      TOTAL_VALUES = MAX_INPUTS_PER_BATCH;
	      uint32_t fMapNoValues = numInputGridsPerBatchC;

	      // LOOPING OVER FRAMES(BATCHES IN CNN)

	      for (int j = 0; j < N_OF_FRAMES; j++) {
	        uint16_t opm_s_loc = 0;

	        if (j == (N_OF_FRAMES - 1)) {
	          TOTAL_VALUES = TOTAL_INPUTS - (j * MAX_INPUTS_PER_BATCH);
	          fMapNoValues = fMap - (j * numInputGridsPerBatchC);
	        }

	        int numInputGridsPerBatch =
	            (TOTAL_VALUES + (kernelArea * numberOfChannels) - 1) /
	            (kernelArea * numberOfChannels);

	        uint32_t N_OF_INPUTS_PER_GRID = kernelArea * numberOfChannels;

	        int requiredElements = kernelArea * (lastChannel - firstChannel);
	        dtype v_GRID[requiredElements];

	        void (*get_flat_vals)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,uint32_t,
	                              uint32_t, uint32_t, dtype *, int *, int *,
	                              uint32_t, uint32_t);

	        if (kernelHeight == 5 && kernelWidth == 5) {
	          get_flat_vals = get_flattened_values5;
	        } else if (kernelHeight == 3 && kernelWidth == 3) {
	          get_flat_vals = get_flattened_values3;
	        } else if (kernelHeight == 2 && kernelWidth == 2) {
	          get_flat_vals = get_flattened_values2;
	        } else {
	          get_flat_vals = get_flattened_values;
	        }


	        // LOOPING OVER GRIDS
	        for (int grid = 0; grid < numInputGridsPerBatch; grid++) {
	          get_flat_vals(padded_dimension_h, padded_dimension_w, kernelHeight,
	                        kernelWidth, stride_h, stride_w, 0, lastChannel - firstChannel,
	                        v_GRID, &indexTrackerX, &indexTrackerY, padded_dim_sq,
	                        iter_bounds);
	          int gridIndex = 0;

	          if (grid == (numInputGridsPerBatch - 1)) {
	            N_OF_INPUTS_PER_GRID =
	                TOTAL_VALUES - (grid * kernelArea * numberOfChannels);
	          }

	          int gridSplits =
	              (N_OF_INPUTS_PER_GRID + MAX_INPUTS_PER_OPM_LOC_CNN - 1) /
	              MAX_INPUTS_PER_OPM_LOC_CNN;

	          uint32_t finalOPMSplit = MAX_INPUTS_PER_OPM_LOC_CNN;
	          uint32_t v_frame_shape[] = {1, finalOPMSplit};

	          // LOOPING OVER SPLIT GRIDS
	          for (int in_grid = 0; in_grid < gridSplits; in_grid++) {

	            if (in_grid == (gridSplits - 1)) {
	              finalOPMSplit =
	                  N_OF_INPUTS_PER_GRID - (in_grid * MAX_INPUTS_PER_OPM_LOC_CNN);
	            }

	#if GC_DISABLE_OPM_DELAY
	            opm_delay_ = 0;
	#endif

	            AMBS_writeToOPM_Ex(_P2((v_GRID + gridIndex), v_frame_shape),
	                               opm_s_loc * OPM_OFFSET, true, opm_delay_);

	            gridIndex +=
	                finalOPMSplit < TOTAL_INPUTS ? finalOPMSplit : TOTAL_INPUTS;
	            opm_s_loc++;
	          }
	        }

	#ifndef GC_DEBUG_MODE
	        for (int i = 0; i < 5; i++) {
	          main_graph();
	          result_validation(j);
	        }
	#else

	        for (int k = 0; k < BLOCKS; k++) {
	          int UCODE_INC = *pUCODE_Index;
	#if GC_PRINTF_OUT
	          rprintf_color(br_cyan_fg
	                        "\r\nInitializing Hardware Device for frame %d ...\r\n",
	                        j);
	#endif

	          if (j == 0) {

	            WTM_ZEROIN_ALL_CORES();

	            PREG_ZEROIN_ALL_CORES(0);

	            write_pregs(UCODE_INC);

	            write_wtm(UCODE_INC);
	          }

	#if GC_PRINTF_OUT
	          rprintf_color("WRITTEN BIASES, WEIGHTS, ACTIVATION...\r\n");
	          rprintf_color("EXECUTING MICROCODE... %d\r\n", UCODE_INC);
	#endif

	          execute_generic_ucode(UCODE_INC);

	#if GC_CNN_LAYER_PRINTF_OUT
	          result_validation_conv(j, neurons_to_read);
	#endif
	        }

if(load_Models[model_ind].SHIFT_ALGO == 4 || load_Models[model_ind].SHIFT_ALGO == 1)
	read_continuous_preg_cnn_arm_shift(fMap, fMapNoValues, j, numInputGridsPerBatchC,
	                             kSplits, neurons_to_read, v_ACCUMULATE_RESULT_LOCAL);
else
	  read_continuous_preg(fMap, fMapNoValues, j, numInputGridsPerBatchC,
	        	                             kSplits, neurons_to_read, v_KERNEL);

#endif
	      }

	      (*pUCODE_Index)++;
	    }
	  }
}

// Run one CNN layer. This does the following actions
// 1. Convert to two's complement
// 2. Handle OPM and kernel splits
// 3. Write to OPM
// 4. Write preg and WTM
// 6. Execute ucode
// 7. Print the layer output if required
// 8. The the preg output for it to be used as input for next layer
void run_cnn_model(uint32_t *pUCODE_Index, uint32_t layer,
                   uint32_t kernelHeight, uint32_t kernelWidth, uint32_t stride_h, uint32_t stride_w ,
                   uint32_t activation_flag, uint32_t out_neurons,
                   uint32_t channels, uint32_t BLOCKS, uint32_t padding_top,
                   uint32_t padding_left, uint32_t padding_bottom,
                   uint32_t padding_right) {
#if GC_PRINTF_OUT
  rprintf_color(br_cyan_fg "\r\nExecuting CNN LAYER...\r\n");
#endif

  // To store the intermediate kernelSplit output.
  dtype *v_KERNEL = 0;
  uint32_t MAX_CHANNELS_PER_BATCH;

  int OPM_OFFSET = OPM_WIDTH / 8;
  int32_t opm_delay_ = 100;

  int inputDimCurrentLayerH = IN_DIM_H;
  int inputDimCurrentLayerW = IN_DIM_W;

  uint32_t kernelArea = kernelHeight * kernelWidth;

// Multiply the input by 128 is only required for PackerOut.
if(load_Models[model_ind].SHIFT_ALGO == 2) {
  if (layer == 0) {
	  for (int i = 0; i< IN_DIM_H * IN_DIM_W * channels; i++) {
		  p_INPUTS_FLAT_GLOBAL[i] *= 128;
	  }
  }
}


  // If the previous layer had activation of relu,
  // no need to handle negative numbers and overflows
  // Sigmoid and Tanh have the same implementation and this optimization only
  // applies to sigmoid as tanh can produce negative results
  if ((layer != 0) &&
      ((load_Models[model_ind].LAYER_ACT_FLAG[layer - 1] != 2) || (load_Models[model_ind].LAYER_ACT_FLAG[layer - 1] != 1))) {
    for (int i = 0; i < IN_DIM_H * IN_DIM_W * channels; i++) {
      // Handle negative numbers and overflows
      dstype x_data = v_OUTPUTS[i];
      if (x_data < 0) {
        if(x_data == Int_Min) {
            x_data++;
        }
        v_OUTPUTS[i] = ((~x_data + 1) | (sign_bit << OPM_WIDTH - 1));
      }
    }
  }
//Handle transpose.
if (layer == 0 && load_Models[model_ind].TRANSPOSE_INPUT==1 && load_Models[model_ind].CHANNEL_OPTION!=1 && load_Models[model_ind].CHANNEL_OPTION!=3 && load_Models[model_ind].CHANNEL_OPTION!=4) {
	p_INPUTS_FLAT_GLOBAL = input_transpose(p_INPUTS_FLAT_GLOBAL,IN_DIM_H,IN_DIM_W,channels,true,layer);
}

#ifndef FIRST_LAYER_IS_NEGATIVE_INT
  if (layer == 0) {
    for (int i = 0; i < IN_DIM_H * IN_DIM_W * channels; i++) {
      // Handle negative numbers and overflows
      dstype x_data = p_INPUTS_FLAT_GLOBAL[i];
      if (x_data < 0) {
        if(x_data == Int_Min) {
            x_data++;
        }
        p_INPUTS_FLAT_GLOBAL[i] =
            ((~x_data + 1) | (sign_bit << OPM_WIDTH - 1));
      }
    }
  }
#endif

#if GC_LAYER_PRINT_CNN
  rprintf_color("Pre processed input: %d, %d, %d\n", channels, IN_DIM_H, IN_DIM_W);
  for (int i = 0; i < IN_DIM_H * IN_DIM_W * channels; i++) {
      dstype x_data = p_INPUTS_FLAT_GLOBAL[i];
      rprintf_color("%d, ", x_data);
  }
  rprintf_color("\n");
#endif

  uint32_t featureMapDimensionH =
      (inputDimCurrentLayerH - kernelHeight + padding_top + padding_bottom) /
          stride_h +
      1;
  uint32_t featureMapDimensionW =
      (inputDimCurrentLayerW - kernelWidth + padding_left + padding_right) /
          stride_w +
      1;

  // Allocate memory for all kernels
  uint32_t dims = (featureMapDimensionH * featureMapDimensionW);
  uint32_t full_dims = (dims * out_neurons);

  uint32_t size_v_KERNEL = sizeof(dtype) * full_dims;
  v_KERNEL = (dtype *)malloc(size_v_KERNEL);
  int i;

  if ((load_Models[model_ind].SHIFT_ALGO == 4) || (load_Models[model_ind].SHIFT_ALGO == 1)) {
      uint32_t size_v_ACCUMULATE_RESULT = sizeof(uint32_t) * full_dims;
      v_ACCUMULATE_RESULT = (uint32_t*)malloc(size_v_ACCUMULATE_RESULT);
      i = 0;
      for (; i < full_dims - (full_dims % 4); i += 4) {
          v_ACCUMULATE_RESULT[i] = 0x0;
          v_ACCUMULATE_RESULT[i + 1] = 0x0;
          v_ACCUMULATE_RESULT[i + 2] = 0x0;
          v_ACCUMULATE_RESULT[i + 3] = 0x0;
      }
      for (; i < full_dims; i++) {
          v_ACCUMULATE_RESULT[i] = 0x0;
      }
  }
  else {
      i = 0;
      for (; i < full_dims - (full_dims % 4); i += 4) {
          v_KERNEL[i] = 0x0;
          v_KERNEL[i + 1] = 0x0;
          v_KERNEL[i + 2] = 0x0;
          v_KERNEL[i + 3] = 0x0;
      }
      for (; i < full_dims; i++) {
          v_KERNEL[i] = 0x0;
      }
  }

  // if Current CNN layer is Depthwise CNN Layer.
  if (load_Models[model_ind].LAYER_DEPTH[layer] > 1) {
	INPUT_TEMP_COPY =  (layer == 0) ? p_INPUTS_FLAT_GLOBAL : v_OUTPUTS;

	// Number of inputs need to send each Depth layer.
	int numInputsForEachDepthSplit =  inputDimCurrentLayerH * inputDimCurrentLayerW;

	dstype *eachIterInputValues = 0;

	// get the Depth multiplier of Depthwise COnv layer.
	int DepthMultiplier = load_Models[model_ind].LAYER_DEPTH[layer] / load_Models[model_ind].N_OF_CHANNELS[layer];


	// iterate through number of channels (Depth) of CNN layer.
	for (int depthCount = 0; depthCount < load_Models[model_ind].N_OF_CHANNELS[layer]; depthCount++ ) {
	  // iterating through number of Depth multiplier.
	  for (int j = 0; j < DepthMultiplier; j++) {

	    // split the input into number of Depth channels.
	    eachIterInputValues = INPUT_TEMP_COPY + (numInputsForEachDepthSplit * depthCount);
	    // Allocate memory for all kernels
	    dtype *v_KERNEL_DEPTH = v_KERNEL + (dims * (depthCount * DepthMultiplier + j));
	    uint32_t *v_ACCUMULATE_RESULT_DEPTH = v_ACCUMULATE_RESULT + (dims * (depthCount * DepthMultiplier + j));

	    if (layer == 0) {
	      p_INPUTS_FLAT_GLOBAL = eachIterInputValues;
	    } else {
		  v_OUTPUTS = eachIterInputValues;
	    }

	    // Run Depthwise CNN layer. Run the number of Depth Channels layers in loop and Combined the output at each loop
	    // and assign the combined output to v_OUTPUTS after run all the Depth splits layers.
	    run_cnn_model_helper(pUCODE_Index, layer,
	                     kernelHeight, kernelWidth, stride_h, stride_w ,
	                     activation_flag, 1, 1,  BLOCKS,  padding_top,
	                      padding_left,  padding_bottom,
	                      padding_right,  inputDimCurrentLayerH,  inputDimCurrentLayerW,
	  				    MAX_CHANNELS_PER_BATCH,   opm_delay_,  kernelArea,
	  				    OPM_OFFSET, featureMapDimensionH, featureMapDimensionW, v_KERNEL_DEPTH, v_ACCUMULATE_RESULT_DEPTH);
	  }
	}

	if (layer == 0) {
		// Assign back the original ptr, so it can be freed if required.
		p_INPUTS_FLAT_GLOBAL = INPUT_TEMP_COPY;
  	} else {
		v_OUTPUTS = INPUT_TEMP_COPY;
	}
	INPUT_TEMP_COPY = NULL;

  } else {
	  // If CNN layer is Conv layer.
      // free(v_KERNEL);
	  // Allocate memory for all kernels
	  run_cnn_model_helper(pUCODE_Index, layer,
    		                     kernelHeight, kernelWidth, stride_h, stride_w ,
    		                     activation_flag, out_neurons, channels,  BLOCKS,  padding_top,
    		                      padding_left,  padding_bottom,
    		                      padding_right,  inputDimCurrentLayerH,  inputDimCurrentLayerW,
    		  				    MAX_CHANNELS_PER_BATCH,   opm_delay_,  kernelArea,
    		  				    OPM_OFFSET, featureMapDimensionH, featureMapDimensionW, v_KERNEL, v_ACCUMULATE_RESULT);
  }


 if(load_Models[model_ind].SHIFT_ALGO == 4)
	  arm_shift_helper(v_ACCUMULATE_RESULT, (featureMapDimensionH * featureMapDimensionW * out_neurons), v_KERNEL, layer);

  if (layer != 0) {
	free(v_OUTPUTS);
  }

  v_OUTPUTS = v_KERNEL;
  v_KERNEL = NULL;

  if (layer == 0) {
	  if((GC_ENABLE_MULTI_RUN_SAME_INPUT) || (p_INPUTS_FLAT_GLOBAL != inputs[model_ind].v_INPUTS)) {
#ifndef SENSOR_SIM_DEMO
		  free(p_INPUTS_FLAT_GLOBAL);
		  p_INPUTS_FLAT_GLOBAL = NULL;
#else
      if(load_Models[model_ind].TRANSPOSE_INPUT==1 && load_Models[model_ind].CHANNEL_OPTION == 0) {
        free(p_INPUTS_FLAT_GLOBAL);
        p_INPUTS_FLAT_GLOBAL = NULL;
      }
#endif
	  }
  }
  check = 0;
}

// To be used only when layer_index==0
void pre_process_qdq_input(int j, uint32_t channel) {
    // Input type handling
    // 0, 1 = int8
    // 2 = uint8
    // 3 = f32
	switch (load_Models[model_ind].inputFuncType) {
		case 0:
			break;
		case 1:
			break;
		case 2: {
			p_INPUTS_FLAT_GLOBAL[j] += load_Models[model_ind].layerquantDetails[0].inputZeroPoint[0];
			p_INPUTS_FLAT_GLOBAL[j] = saturate8Bit(p_INPUTS_FLAT_GLOBAL[j]);
			break;
		}
		case 3: {
		    dstype x_data = p_INPUTS_FLAT_GLOBAL[j];
			dstype out = (dstype)roundf(x_data/load_Models[model_ind].layerquantDetails[0].inputScale[channel]) + load_Models[model_ind].layerquantDetails[0].inputZeroPoint[channel];
			p_INPUTS_FLAT_GLOBAL[j] = saturate8Bit(out);
			break;
		}
	}
}

// To be used only when layer_index==0
void pre_process_qdq_input_dnn(int layer_index, int in_neurons) {
    for (int j = 0; j < in_neurons; j++) {
    	// There is no channel, so this is zero.
    	pre_process_qdq_input(j, 0);
    }
}

// To be used only when layer_index==0
void pre_process_qdq_input_cnn(int layer_index, uint32_t c, uint32_t h, uint32_t w) {
    for (int j = 0; j < c*h*w; j++) {
    	uint32_t channel_count = (load_Models[model_ind].layerquantDetails[0].inputSize > 1) ? (j/(h*w)) : 0;
    	pre_process_qdq_input(j, channel_count);
    }
}

#ifdef CNN_MODEL
void run_lstm_main_layer(uint32_t *pUCODE_Index, uint32_t BLOCKS, uint32_t actFlag,
        uint32_t layer, uint32_t all_layer) {
	  uint32_t UCODE_INDEX = *pUCODE_Index;
	  uint32_t START_INDEX = UCODE_INDEX;
	  uint32_t LSTMHiddenStateShapeL = load_Models[model_ind].LSTMHiddenStateShape[layer];
	  hiddenValue = (dtype *)malloc(sizeof(dtype) * LSTMHiddenStateShapeL);
	  cell_state_prog = (dtype *)malloc(sizeof(dtype) * LSTMHiddenStateShapeL);
	  int memVal = sizeof(dstype) * LSTMHiddenStateShapeL;
	  split_inp = (dstype *)malloc(memVal);
	  split_out = (dstype *)malloc(memVal);
	  split_forget = (dstype *)malloc(memVal);
	  split_cell = (dstype *)malloc(memVal);
	  bool input_flag = true;
	  dtype inputStateValues[load_Models[model_ind].LSTM_INPUTS_PER_EACH_TIME[layer]];
	  if(load_Models[model_ind].RETURN_SEQUENCES[layer] == 1)
	  {
		  FinalLSTMOut = (dtype *)malloc(sizeof(dtype) * load_Models[model_ind].LSTM_TIME_STEP_COUNT[layer] * LSTMHiddenStateShapeL);
	  }
	  for (int k = 0; k < LSTMHiddenStateShapeL; k++) {
		  hiddenValue[k] = 0x0;
		  cell_state_prog[k] = 0x0;
	  }

	  num_of_act_input = load_Models[model_ind].N_OF_LSTM_OUTPUT_NEURONS[layer*3] / num_of_gates;
	  int inputCount = 0;
#if GC_DEBUG
    HWREG_WRITE32(0x40000400, DEBUG_COUNTER);
    DEBUG_COUNTER++;
#endif
    for (int k = 0; k < load_Models[model_ind].LSTM_TIME_STEP_COUNT[layer]; k++) {   // iterate time step count times
	  for (int i = 0; i < 3; i++) {  // iterate LSTM 3 batch files at each time step count
	    if (i == 0 || i == 1) {
		      int in_neurons;
		      if (i == 0) {
		        for (int l = inputCount, m = 0; l < inputCount + load_Models[model_ind].LSTM_INPUTS_PER_EACH_TIME[layer]; l++, m++) {
		        	inputStateValues[m] = LSTM_LAYER_INPUT[l];
		        }
		        inputCount = inputCount + load_Models[model_ind].LSTM_INPUTS_PER_EACH_TIME[layer];
		        v_INPUTS_PAD = inputStateValues;
		        in_neurons = load_Models[model_ind].LSTM_INPUTS_PER_EACH_TIME[layer];
if(load_Models[model_ind].SHIFT_ALGO == 4) {
		        if(k==0){
		       	      input_flag = INPUT_QUANT;
		        }
}
		        INPUT_QUANT = input_flag;
		        run_dnn_layer(&UCODE_INDEX, load_Models[model_ind].N_OF_BLOCKS[all_layer], in_neurons, load_Models[model_ind].N_OF_LSTM_OUTPUT_NEURONS[layer*3], load_Models[model_ind].LAYER_ACT_FLAG[all_layer], all_layer, false, true);
		      } else {
	            v_INPUTS_PAD = hiddenValue;
		        in_neurons = LSTMHiddenStateShapeL;
		        run_dnn_layer(&UCODE_INDEX, load_Models[model_ind].N_OF_BLOCKS[all_layer], in_neurons, load_Models[model_ind].N_OF_LSTM_OUTPUT_NEURONS[layer*3+1], load_Models[model_ind].LAYER_ACT_FLAG[all_layer], all_layer, true, true);
		      }

		} else if (i == 2) {
			  v_LSTMAddResult = v_OUTPUTS;
		      run_lstm_mul_layer(&UCODE_INDEX, load_Models[model_ind].N_OF_BLOCKS[i], LSTMHiddenStateShapeL,
		    		  load_Models[model_ind].N_OF_LSTM_OUTPUT_NEURONS[layer*3+2], load_Models[model_ind].LAYER_ACT_FLAG[i], layer, k);
		}
	  }
	  if(k != load_Models[model_ind].LSTM_TIME_STEP_COUNT[layer]-1)
		  UCODE_INDEX = START_INDEX;
    }

    *pUCODE_Index = UCODE_INDEX;
    if(load_Models[model_ind].RETURN_SEQUENCES[layer] == 1)
    	free(hiddenValue);
    free(cell_state_prog);
    cell_state_prog = NULL;
    if(all_layer == 0) {
#if GC_ENABLE_MULTI_RUN_SAME_INPUT
#ifndef SENSOR_SIM_DEMO
    	free(LSTM_LAYER_INPUT);
#endif
#endif
    }
    else {
    	free(LSTM_LAYER_INPUT);
    }
    free(split_out);
    free(split_cell);
    free(split_inp);
    free(split_forget);
    LSTM_LAYER_INPUT = NULL;
    v_OUTPUTS = FinalLSTMOut;
#if GC_LSTM_LAYER_PRINTF_OUT
    		int size;
    		int dim1;
        	if(load_Models[model_ind].RETURN_SEQUENCES[layer] == 1) {
            	size = LSTMHiddenStateShapeL * load_Models[model_ind].LSTM_TIME_STEP_COUNT[layer];
        		dim1 = load_Models[model_ind].LSTM_TIME_STEP_COUNT[layer]; }
        	else {
        		dim1 = 1;
        		size = LSTMHiddenStateShapeL; }
        rprintf_color(br_cyan_fg "LSTM layer , dim: %d %d\n",  dim1, LSTMHiddenStateShapeL);
    	for (int j = 0; j < size; j++) {
        	 rprintf_color("%d, ", (dstype)(FinalLSTMOut[j]));
          }
          rprintf_color("\n");
#endif
}
#endif

#ifdef CNN_MODEL
// Layer wise execute the model, for CNN layer, DNN layer, activations etc.
// The function is run for the CNN PATH.
void run_cnn_main() {
  uint32_t UCODE_INDEX = 0;
  IN_DIM_H = load_Models[model_ind].INPUT_DIM_H;
  IN_DIM_W = load_Models[model_ind].INPUT_DIM_W;
  uint32_t kernel_index = 0;
  uint32_t stride_index = 0;
  uint32_t pad_index = 0;
  int prev_layer = 0;
  int lstm_layer = 0;
  pool_index = 0;

  for (int i = 0; i < load_Models[model_ind].N_OF_LAYERS; i++) {

#if GC_DEBUG
    HWREG_WRITE32(0x40000400, DEBUG_COUNTER);
    DEBUG_COUNTER++;
#endif
	prev_layer = i - 1;
	WTM_ZEROIN_ALL_CORES();
	PREG_ZEROIN_ALL_CORES(0);
    // To print the activation name.
    char *actName;
    //4 = Tanh, 3 = Softmax, 2 = Relu, 1 = Sigmoid, 0 = no Act
    if (load_Models[model_ind].LAYER_ACT_FLAG[i] == 0)
  	  actName = "No";
    else if (load_Models[model_ind].LAYER_ACT_FLAG[i] == 1)
  	  actName = "Sigmoid";
    else if (load_Models[model_ind].LAYER_ACT_FLAG[i] == 2)
      actName = "Relu";
    else if (load_Models[model_ind].LAYER_ACT_FLAG[i] == 3)
      actName = "Softmax";
    else if (load_Models[model_ind].LAYER_ACT_FLAG[i] == 4)
      actName = "Tanh";
    else if (load_Models[model_ind].LAYER_ACT_FLAG[i] == 5)
          actName = "LeakyRelu";

    /* rprintf_color(br_yellow_fg "\r\nRUNNING LAYER: %d...\r\n", i); */
    if (load_Models[model_ind].LAYER_TYPE[i] == 1) {

      // DNN LAYER
      int in_neurons;
      if (i == 0) {
        v_INPUTS_PAD = p_INPUTS_FLAT_GLOBAL;

        in_neurons = load_Models[model_ind].INPUT_DIM_H;
        if (load_Models[model_ind].size_quant > 0) {
        	pre_process_qdq_input_dnn(i, in_neurons);
        }
      } else {
        if (load_Models[model_ind].LAYER_TYPE[i - 1] == 2) {
        	load_Models[model_ind].N_OF_FEATURES = IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i - 1];
          //transpose changes.
          if(load_Models[model_ind].TRANSPOSE_INPUT==1 && load_Models[model_ind].CHANNEL_OPTION!=1 && load_Models[model_ind].CHANNEL_OPTION!=3 && load_Models[model_ind].CHANNEL_OPTION!=4){
        	  v_OUTPUTS = input_transpose(v_OUTPUTS,IN_DIM_H,IN_DIM_W,load_Models[model_ind].N_OF_OUTPUT_NEURONS[i - 1],false,i);
          }
         } else if (load_Models[model_ind].LAYER_TYPE[i - 1] == 3) {
        	 if(load_Models[model_ind].RETURN_SEQUENCES[lstm_layer-1] == 1)
        		 load_Models[model_ind].N_OF_FEATURES = load_Models[model_ind].N_OF_OUTPUT_NEURONS[i - 1] * load_Models[model_ind].LSTM_TIME_STEP_COUNT[lstm_layer-1];
        	 else
        		 load_Models[model_ind].N_OF_FEATURES = load_Models[model_ind].N_OF_OUTPUT_NEURONS[i - 1];
        }
         else
         {
        	 load_Models[model_ind].N_OF_FEATURES = load_Models[model_ind].N_OF_OUTPUT_NEURONS[i - 1];
         }

        v_INPUTS_PAD = NULL;
        v_INPUTS_PAD = v_OUTPUTS;
        v_OUTPUTS = NULL;
        in_neurons = load_Models[model_ind].N_OF_FEATURES;
      }
       run_dnn_layer(&UCODE_INDEX, load_Models[model_ind].N_OF_BLOCKS[i], in_neurons,
    		   load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], load_Models[model_ind].LAYER_ACT_FLAG[i], i,false,false);

#if GC_LAYER_PRINT_CNN
      char* bnLayerPrintDNN = "";
      if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2))
    	  bnLayerPrintDNN = "and pre Batch Norm";
      rprintf_color(br_cyan_fg "DNN layer pre %s act %s, dim: %d %d\n", actName, bnLayerPrintDNN, 1, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      for (int j = 0; j < load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
    	  if (load_Models[model_ind].size_quant > 0) {
    		  rprintf_color("%d, ", (int32_t)(v_ACCUMULATE_RESULT_DNN[j]));
    	  } else {
    		  rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
    	  }
      }
      rprintf_color("\n");
#endif
      if (load_Models[model_ind].size_quant > 0) {
    	  // DeQuantization and Activation
    	  computeLayerOutputQdq(v_ACCUMULATE_RESULT_DNN, i, 1, 1, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], v_OUTPUTS);
    	  free(v_ACCUMULATE_RESULT_DNN);
    	  v_ACCUMULATE_RESULT_DNN = NULL;
      } else {
          if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2) && load_Models[model_ind].layerBatchNormDetails[i].actLayerPos == 1) {
        	// Apply Batch Norm
        	fuse_bn_layer_with_prev_layer(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], i);
        	#if GC_LAYER_PRINT_CNN
        	if (load_Models[model_ind].LAYER_ACT_FLAG[i] != 0) {
        	  rprintf_color(br_cyan_fg "\nDNN Layer pre %s Act and post BatchNorm: %d %d\n", actName,  1, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
        	  for (int j = 0; j < load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
        	    rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
        	  }
        	rprintf_color("\n");
         	}
        	#endif
          }
          //Apply Activation if have
    	  computeLayerActDNN(i);

          if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2) && load_Models[model_ind].layerBatchNormDetails[i].actLayerPos == 2) {
            #if GC_LAYER_PRINT_CNN
            rprintf_color(br_cyan_fg "\nDNN Layer post %s Act and pre BatchNorm  dim: %d %d\n", actName, 1, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
            for (int j = 0; j < load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
              rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
            }
            rprintf_color("\n");
            #endif
        	  fuse_bn_layer_with_prev_layer(1, 1, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], i);
          }
      }

#if GC_LAYER_PRINT_CNN
      if (load_Models[model_ind].convLayerBNStatus[i] == 0 && load_Models[model_ind].BNLayerInfoFromH5File[i] == 1 &&
    		  load_Models[model_ind].size_quant > 0) {
    	  rprintf_color("\nDNN Layer: Batch Norm layer is fused/merged with previous layer.\n");
      }
      char* bnLayerPrint = "";
      if (load_Models[model_ind].convLayerBNStatus[i] == 1 && load_Models[model_ind].BNLayerInfoFromH5File[i] == 1) {
    	  bnLayerPrint = "and post batch norm ";
      }
      rprintf_color(br_cyan_fg "\nDNN layer post %s act %s dim: %d %d\n", actName, bnLayerPrint, 1, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      for (int j = 0; j < load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
        rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
      }
      rprintf_color("\n");
#endif

    } else if (load_Models[model_ind].LAYER_TYPE[i] == 2) {


#if GC_DEBUG
      HWREG_WRITE32(0x40000400, DEBUG_COUNTER);
      DEBUG_COUNTER++;
#endif
      if ((i==0) && (load_Models[model_ind].size_quant > 0)) {
          pre_process_qdq_input_cnn(i, load_Models[model_ind].N_OF_CHANNELS[0], IN_DIM_H, IN_DIM_W);
      }

	  if(i > 0 && load_Models[model_ind].LAYER_TYPE[i-1] == 3)
      {
    	  IN_DIM_H = load_Models[model_ind].LSTM_TIME_STEP_COUNT[lstm_layer-1];
    	  IN_DIM_W = load_Models[model_ind].LSTMHiddenStateShape[lstm_layer-1];
      }
      // CNN LAYER
      run_cnn_model(&UCODE_INDEX, i, load_Models[model_ind].KERNEL_DIM[kernel_index++],
    		  load_Models[model_ind].KERNEL_DIM[kernel_index++], load_Models[model_ind].KERNEL_STRIDE[stride_index++], load_Models[model_ind].KERNEL_STRIDE[stride_index++],
			  load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], load_Models[model_ind].N_OF_CHANNELS[i],
			  load_Models[model_ind].N_OF_BLOCKS[i], load_Models[model_ind].PADDING_SIZE[pad_index*4],
			  load_Models[model_ind].PADDING_SIZE[pad_index*4 + 1], load_Models[model_ind].PADDING_SIZE[pad_index*4+2],
			  load_Models[model_ind].PADDING_SIZE[pad_index*4+3]);

#if GC_LAYER_PRINT_CNN
      char* bnLayerPrintCNN = "";
      if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2)) {
    	  bnLayerPrintCNN = "and pre Batch Norm";
      }
      rprintf_color(br_cyan_fg "Pre %s act %s CNN Dims NCHW : %d, %d, %d\n", actName, bnLayerPrintCNN, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W);
      for (int j = 0; j< IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
    	  if (load_Models[model_ind].size_quant > 0) {
    		  rprintf_color("%d, ", (dstype)(v_ACCUMULATE_RESULT[j]));
    	  } else {
    		  rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
    	  }
      }
      rprintf_color("\n");
#endif
     if(load_Models[model_ind].PADDING_SIZE[pad_index*4 + 1] != 0 || load_Models[model_ind].PADDING_SIZE[pad_index*4+2] != 0 ||
    		 load_Models[model_ind].PADDING_SIZE[pad_index*4+3] !=0 || load_Models[model_ind].PADDING_SIZE[pad_index*4] !=0 )
     {
    	 free(v_INPUTS_PAD);
    	 v_INPUTS_PAD = NULL;
       check = 0;
     }
     pad_index++;

      if (load_Models[model_ind].size_quant > 0) {
    	  // DeQuantization and Activation
          computeLayerOutputQdq(v_ACCUMULATE_RESULT, i, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W, v_OUTPUTS);
          free(v_ACCUMULATE_RESULT);
          v_ACCUMULATE_RESULT = NULL;
      } else {
          if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2) && load_Models[model_ind].layerBatchNormDetails[i].actLayerPos == 1) {
        	fuse_bn_layer_with_prev_layer(IN_DIM_H, IN_DIM_W, load_Models[model_ind].LAYER_ACT_FLAG[i], load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], i);
            #if GC_LAYER_PRINT_CNN
            char* poolFlag = "";
            if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 1 || load_Models[model_ind].LAYER_POOL_FLAG[i] == 2 ||
            		load_Models[model_ind].layerBatchNormDetails[i].actLayerPos == 1)  {
              if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 1 && load_Models[model_ind].LAYER_ACT_FLAG[i] != 2)
                poolFlag = "and Pre MaxPool";
              else if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 2) {
                poolFlag = "and Pre AveragePool";
              }
            rprintf_color(br_cyan_fg "pre %s act and post Batch Norm %s: %d, %d, %d\n", actName, poolFlag, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W);
            for (int j = 0; j< IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
              rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
            }
            rprintf_color("\n");
            }
            #endif
          }
    	  computeLayerActCNN(i, actName);
      }
      N_OF_FRAMES = 1;
      //Add transpose condition
      bool transposeOutput = (i== load_Models[model_ind].N_OF_LAYERS-1 && load_Models[model_ind].TRANSPOSE_INPUT==1 && load_Models[model_ind].CHANNEL_OPTION!=2 && load_Models[model_ind].CHANNEL_OPTION!=3 && load_Models[model_ind].CHANNEL_OPTION!=4);
      if (transposeOutput) {
    	  v_OUTPUTS  = input_transpose(v_OUTPUTS,IN_DIM_H,IN_DIM_W,load_Models[model_ind].N_OF_OUTPUT_NEURONS[i],false,i);
      }
#if GC_LAYER_PRINT_CNN
      if (load_Models[model_ind].convLayerBNStatus[i] == 0 && load_Models[model_ind].BNLayerInfoFromH5File[i] == 1) {
    	  rprintf_color(br_cyan_fg "\nCNN Layer: Batch Norm layer is fused/merged with previous layer.\n");
      }
      // if Conv followed by MaxPool layer.
      char* PoolEnable = "";
      if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 1) {
    	  PoolEnable = "and post MaxPool";
      }
      else if (load_Models[model_ind].LAYER_POOL_FLAG[i] == 2) {
    	  PoolEnable = "and post AveragePool";
      } else if (load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2) {
    	  PoolEnable = "and Post Batch Norm ";
      }

      char printMsg[512];
      if (transposeOutput) {
    	  sprintf(printMsg, "\npost %s act %s CNN Dims NHWC : %d, %d, %d\n", actName, PoolEnable, IN_DIM_H, IN_DIM_W, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]);
      } else {
    	  sprintf(printMsg, "\npost %s act %s CNN Dims NCHW : %d, %d, %d\n", actName, PoolEnable, load_Models[model_ind].N_OF_OUTPUT_NEURONS[i], IN_DIM_H, IN_DIM_W);
      }

      rprintf_color(br_cyan_fg "%s", printMsg);
      for (int j = 0; j< IN_DIM_H * IN_DIM_W * load_Models[model_ind].N_OF_OUTPUT_NEURONS[i]; j++) {
    	  rprintf_color("%d, ", (dstype)v_OUTPUTS[j]);
      }
      rprintf_color("\n");
#endif
    }
    else if (load_Models[model_ind].LAYER_TYPE[i] == 3) {
    	    if(i==0) {
    	    	LSTM_LAYER_INPUT = p_INPUTS_FLAT_GLOBAL; }
    	    else {
    	    	if(load_Models[model_ind].LAYER_TYPE[i-1] == 2){
    	    		if(load_Models[model_ind].TRANSPOSE_INPUT==1 && load_Models[model_ind].CHANNEL_OPTION!=1 && load_Models[model_ind].CHANNEL_OPTION!=3 && load_Models[model_ind].CHANNEL_OPTION!=4){
    	    		    v_OUTPUTS = input_transpose(v_OUTPUTS,IN_DIM_H,IN_DIM_W,load_Models[model_ind].N_OF_OUTPUT_NEURONS[i - 1],false,i);
    	    		}
    	    }
    	    	LSTM_LAYER_INPUT = v_OUTPUTS;
    	   }
    	    run_lstm_main_layer(&UCODE_INDEX, load_Models[model_ind].N_OF_BLOCKS[i], load_Models[model_ind].LAYER_ACT_FLAG[i], lstm_layer,i);

      if ((load_Models[model_ind].convLayerBNStatus[i] == 1 || load_Models[model_ind].convLayerBNStatus[i] == 2) && load_Models[model_ind].layerBatchNormDetails[i].actLayerPos == 1) {
    	  int size = load_Models[model_ind].LSTMHiddenStateShape[lstm_layer];
    	  if (load_Models[model_ind].RETURN_SEQUENCES[lstm_layer] == 1) {
    		  size = load_Models[model_ind].LSTMHiddenStateShape[lstm_layer] * load_Models[model_ind].LSTM_TIME_STEP_COUNT[lstm_layer];
    	  }
    	  lstm_fuse_bn_layer_with_prev_layer( size, i, lstm_layer);
#if GC_LSTM_LAYER_PRINTF_OUT
        rprintf_color(br_cyan_fg "LSTM Layer results after Batch Norm: \n");
    	for (int j = 0; j < size; j++) {
        	 rprintf_color("%d, ", (dstype)(v_OUTPUTS[j]));
          }
          rprintf_color("\n");
#endif
      }
                lstm_layer++;
    }

#if GC_DEBUG
    HWREG_WRITE32(0x40000400, DEBUG_COUNTER);
    DEBUG_COUNTER++;
#endif
  }


  /* [ecg-noise-classifier] keep the final layer outputs for the application */
  {
    int last = load_Models[model_ind].N_OF_LAYERS - 1;
    int n = load_Models[model_ind].N_OF_OUTPUT_NEURONS[last];
    if (n > GC_APP_MAX_OUTPUTS) n = GC_APP_MAX_OUTPUTS;
    for (int k = 0; k < n; k++) gc_app_outputs[k] = (int32_t)(dstype)v_OUTPUTS[k];
    gc_app_num_outputs = n;
  }
  // Free for the last layer softmax
  free(v_OUTPUTS);
  v_INPUTS_PAD = NULL;
  v_OUTPUTS = NULL;
}
#endif

// Entry point for any project
// Data can either come from the sensor or
// it can come from input.txt
void RunTest(t_GPX_SENSOR_DATA *receive_msg, uint8_t model_index) //! Function Definition
{
  Int_Min = getMinBoundary(OPM_WIDTH);
  INPUT_QUANT = false;
  model_ind = model_index;
  lstm_temp_holder_first_matmul = NULL;

  write_wtm = wtm_ptr[model_ind];
  write_pregs = preg_ptr[model_ind];
  wr_generic_ucode = ucode_ptr[model_ind];
#if GC_DEBUG
  HWREG_WRITE32(0x40000400, DEBUG_COUNTER);
  DEBUG_COUNTER++;
#endif

#ifdef INCREASE_FREQUENCY
  HWREG_WRITE32(0X2F000054, 0); // increased clock to 40Mhz to increase speed
#endif

#if (GC_PROFILE && INCREASE_FREQUENCY)
  TRACE_Init(40000000);
#endif

  setup_hardware_device_S9_();

#ifdef CNN_MODEL
  if (load_Models[model_ind].LAYER_TYPE[0] == 2) {
	  input_length = load_Models[model_ind].INPUT_DIM_H * load_Models[model_ind].INPUT_DIM_W * load_Models[model_ind].N_OF_CHANNELS[0];
  } else if (load_Models[model_ind].LAYER_TYPE[0] == 1) {
	  input_length = load_Models[model_ind].INPUT_DIM_H;
  }
  else if(load_Models[model_ind].LAYER_TYPE[0] == 3) {
	  input_length = load_Models[model_ind].LSTM_TIME_STEP_COUNT[0] * load_Models[model_ind].LSTM_INPUTS_PER_EACH_TIME[0];
  }
#endif

#ifdef SENSOR_SIM_DEMO
  p_INPUTS_FLAT_GLOBAL = receive_msg->sensor_data;
#else
#if GC_ENABLE_MULTI_RUN_SAME_INPUT
  v_INPUTS_COPY = (dstype *)malloc(sizeof(dstype) * input_length);
  for (int i = 0; i < input_length ; i++) {
	  v_INPUTS_COPY[i] = inputs[model_ind].v_INPUTS[i];
  }
  p_INPUTS_FLAT_GLOBAL = v_INPUTS_COPY;
#else
  p_INPUTS_FLAT_GLOBAL = inputs[model_ind].v_INPUTS;
#endif
#endif

#if defined(CNN_MODEL)
  run_cnn_main();
#else
  run_model(act_flag);
#endif
}
#pragma GCC pop_options
