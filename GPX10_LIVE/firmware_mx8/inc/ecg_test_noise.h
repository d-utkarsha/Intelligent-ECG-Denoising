/* [noise-inject] Test-noise generator: added to the ADC sample before the AI and the filters (PC command N,1 / N,0). */
#ifndef ECG_TEST_NOISE_H
#define ECG_TEST_NOISE_H
#include <stdint.h>
#include <stdbool.h>

#define NOISE_BIT_BW   0x01U
#define NOISE_BIT_EMG  0x02U
#define NOISE_BIT_PLI  0x04U
#define NOISE_BIT_MA   0x08U

void    ecg_test_noise_enable(bool on);
bool    ecg_test_noise_enabled(void);
uint8_t ecg_test_noise_scene(void);                 /* NOISE_BIT_* mix currently added (0 when off) */
#define NOISE_RET_SCENE       0x01U   /* a new noise scene started */
#define NOISE_RET_LEVEL_JUMP  0x02U   /* baseline level stepped (noise switched on/off): re-centre the filters */
/* Track the signal and add the current noise to one sample (q15 ADC counts); call for every sample. */
uint8_t ecg_test_noise_add(int16_t *q15);

#endif
