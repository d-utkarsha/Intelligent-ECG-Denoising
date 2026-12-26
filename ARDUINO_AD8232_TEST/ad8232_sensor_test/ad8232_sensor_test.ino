/*
 * AD8232 Standalone ECG Sensor Verification Sketch (Arduino Uno / Nano / Mega)
 * --------------------------------------------------------------------------
 * Purpose:
 *   Test the SparkFun / HW-827 / generic red AD8232 module completely
 *   independently from the Cranium CRTPRO board to verify:
 *     1. AD8232 power & 1.65V mid-rail virtual ground
 *     2. Hardware Lead-Off pins (LO+ -> D10, LO- -> D11)
 *     3. Analog OUTPUT waveform on A0 @ 128 Hz (5V ADC reference = 4.88 mV/count)
 *
 * Wiring (IMPORTANT: Power AD8232 from Arduino 3.3V, NEVER 5V):
 *   AD8232 Pin   ->  Arduino Uno / Nano Pin
 *   3.3V         ->  3.3V
 *   GND          ->  GND
 *   OUTPUT       ->  A0
 *   LO+          ->  D10
 *   LO-          ->  D11
 *   SDN          ->  Leave disconnected (or connect to 3.3V to keep awake)
 *
 * Output Modes:
 *   PLOTTER_MODE 0 (default):
 *     Emits "ECG_ARD,<ms>,<raw_0_1023>,<mv>,<lo_plus>,<lo_minus>" at 128 Hz.
 *     Use with ad8232_pc_viewer.py or Arduino IDE Serial Monitor @ 115200 baud.
 *   PLOTTER_MODE 1:
 *     Emits a single number per line (for Arduino IDE -> Tools -> Serial Plotter).
 */

#define PLOTTER_MODE 0

static const uint8_t PIN_ECG_OUT  = A0;
static const uint8_t PIN_LO_PLUS  = 10;
static const uint8_t PIN_LO_MINUS = 11;

/* 128 Hz sampling period = 7812.5 microseconds */
static const uint32_t SAMPLE_PERIOD_US = 7812UL;
static uint32_t g_next_sample_us = 0;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_ECG_OUT, INPUT);
  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);
  pinMode(LED_BUILTIN, OUTPUT);

  /* Brief discard reads so Uno/Nano ADC mux settles */
  analogRead(PIN_ECG_OUT);
  delay(5);
  analogRead(PIN_ECG_OUT);

#if PLOTTER_MODE == 0
  Serial.println(F("AD8232_TEST_READY,FS=128,VREF_MV=5000"));
#endif
  g_next_sample_us = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - g_next_sample_us) < 0) {
    return;
  }
  g_next_sample_us += SAMPLE_PERIOD_US;
  if ((int32_t)(now - g_next_sample_us) > 50000L) {
    g_next_sample_us = now + SAMPLE_PERIOD_US;
  }

  int lo_plus  = digitalRead(PIN_LO_PLUS) ? 1 : 0;
  int lo_minus = digitalRead(PIN_LO_MINUS) ? 1 : 0;
  int raw_adc  = analogRead(PIN_ECG_OUT);
  uint32_t mv  = ((uint32_t)raw_adc * 5000UL) / 1023UL;

  /* Onboard LED blinks fast if leads are off, solid dim pulse if connected */
  static uint16_t tick = 0;
  tick++;
  if (lo_plus || lo_minus) {
    digitalWrite(LED_BUILTIN, ((tick >> 4) & 1U) ? HIGH : LOW);
  } else {
    digitalWrite(LED_BUILTIN, ((tick & 0x7FU) < 8U) ? HIGH : LOW);
  }

#if PLOTTER_MODE == 1
  if (lo_plus || lo_minus) {
    Serial.println(512);
  } else {
    Serial.println(raw_adc);
  }
#else
  Serial.print(F("ECG_ARD,"));
  Serial.print(millis());
  Serial.print(',');
  Serial.print(raw_adc);
  Serial.print(',');
  Serial.print(mv);
  Serial.print(',');
  Serial.print(lo_plus);
  Serial.print(',');
  Serial.println(lo_minus);
#endif
}
