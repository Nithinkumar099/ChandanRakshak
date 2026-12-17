/*
 * Vibration-Based Smart Anti-Poaching System for High-Value Trees
 * Target MCU : Arduino Uno R3 (ATmega328P)
 * Sensor     : ADXL345 (GY-291) 3-axis accelerometer over I2C (0x53)
 *
 * Wiring:
 *   ADXL345 VCC -> 3.3V (do NOT connect to 5V unless board has onboard regulator & level shifter)
 *   ADXL345 GND -> GND
 *   ADXL345 SDA -> A4
 *   ADXL345 SCL -> A5
 *
 * Optional HC-05 Bluetooth Wiring (when USE_BLUETOOTH is true):
 *   HC-05 VCC -> 5V
 *   HC-05 GND -> GND
 *   HC-05 TXD -> D10 (Arduino RX)
 *   HC-05 RXD -> D11 (Arduino TX) via 1k/2k voltage divider (5V -> ~3.3V)
 */

#include <Wire.h>

// Set to true for HC-05 Bluetooth mode (50 Hz @ 9600 baud).
// Keep false for USB Serial mode (200 Hz @ 57600 baud).
#define USE_BLUETOOTH false

#if USE_BLUETOOTH
  #include <SoftwareSerial.h>
  static const uint8_t BT_RX_PIN = 10;
  static const uint8_t BT_TX_PIN = 11;
  static const long COMM_BAUD = 9600;
  // NOTE: To upgrade Bluetooth mode to 200 Hz, configure HC-05 via AT command:
  //   AT+UART=57600,0,0
  // then change COMM_BAUD to 57600 and SAMPLE_INTERVAL_US to 5000 (200 Hz).
  static const unsigned long SAMPLE_INTERVAL_US = 20000UL; // 50 Hz
  static const int STREAM_HZ = 50;
  SoftwareSerial btSerial(BT_RX_PIN, BT_TX_PIN);
  Stream &commPort = btSerial;
#else
  static const long COMM_BAUD = 57600; // Do not use 115200 (USB-serial byte corruption on this board)
  static const unsigned long SAMPLE_INTERVAL_US = 5000UL; // 200 Hz
  static const int STREAM_HZ = 200;
  Stream &commPort = Serial;
#endif

static const uint8_t ADXL345_ADDR       = 0x53;
static const uint8_t REG_DEVID          = 0x00;
static const uint8_t REG_BW_RATE        = 0x2C;
static const uint8_t REG_POWER_CTL      = 0x2D;
static const uint8_t REG_DATA_FORMAT    = 0x31;
static const uint8_t REG_DATAX0         = 0x32;
static const uint8_t EXPECTED_DEVID     = 0xE5;

static unsigned long nextSampleUs = 0;

static void writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

static uint8_t readRegister(uint8_t reg) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {
    return 0x00;
  }
  uint8_t received = Wire.requestFrom(ADXL345_ADDR, (uint8_t)1);
  if (received < 1 || !Wire.available()) {
    return 0x00;
  }
  return Wire.read();
}

static bool readBytes(uint8_t startReg, uint8_t count, uint8_t *buffer) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(startReg);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  uint8_t received = Wire.requestFrom(ADXL345_ADDR, count);
  if (received < count) {
    while (Wire.available()) {
      Wire.read();
    }
    return false;
  }
  for (uint8_t i = 0; i < count; i++) {
    buffer[i] = Wire.read();
  }
  return true;
}

void setup() {
#if USE_BLUETOOTH
  btSerial.begin(COMM_BAUD);
#else
  Serial.begin(COMM_BAUD);
#endif
  delay(800); // Allow USB-Serial / link to stabilize after reset

  Wire.begin(); // Default 100 kHz I2C for jumper-wire reliability

  while (readRegister(REG_DEVID) != EXPECTED_DEVID) {
    commPort.println(F("ERR:ADXL345_NOT_FOUND"));
    delay(1000);
  }

  // Configure ADXL345 registers:
  // 0x2D = 0x08 -> Measurement mode
  // 0x31 = 0x0B -> Full-resolution +/-16g (~256 LSB/g)
  // 0x2C = 0x0B -> 200 Hz output data rate
  writeRegister(REG_POWER_CTL, 0x08);
  writeRegister(REG_DATA_FORMAT, 0x0B);
  writeRegister(REG_BW_RATE, 0x0B);

  delay(20);

  commPort.print(F("READY:"));
  commPort.println(STREAM_HZ);

  nextSampleUs = micros();
}

void loop() {
  unsigned long nowUs = micros();
  long elapsed = (long)(nowUs - nextSampleUs);

  if (elapsed >= 0) {
    // Catch-up burst protection: reset timer if drifted by more than 4 intervals
    if ((unsigned long)elapsed > (4UL * SAMPLE_INTERVAL_US)) {
      nextSampleUs = nowUs + SAMPLE_INTERVAL_US;
    } else {
      nextSampleUs += SAMPLE_INTERVAL_US;
    }

    uint8_t raw[6];
    if (readBytes(REG_DATAX0, 6, raw)) {
      int16_t x = (int16_t)((uint16_t)raw[0] | ((uint16_t)raw[1] << 8));
      int16_t y = (int16_t)((uint16_t)raw[2] | ((uint16_t)raw[3] << 8));
      int16_t z = (int16_t)((uint16_t)raw[4] | ((uint16_t)raw[5] << 8));

      commPort.print(x);
      commPort.print(',');
      commPort.print(y);
      commPort.print(',');
      commPort.println(z);
    }
  }
}
