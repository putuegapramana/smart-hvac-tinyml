
#include <Arduino.h>
#include <DHT.h>
#include "model.h"
#include "preprocessing.h"
#include <tflm_esp32.h>
#include <eloquent_tinyml.h>

// ==================================================
// 1. CONFIGURATION
// ==================================================

#define DHTPIN 27
#define DHTTYPE DHT22
#define ARENA_SIZE 16000

#define NUM_INPUTS 7
#define NUM_OUTPUTS 3

// Pin output hasil klasifikasi
#define PIN_OFF 26
#define PIN_HEATING 25
#define PIN_COOLING 33

// Interval pembacaan sensor
#define READ_INTERVAL 3000

// Rentang dataset
#define TEMP_MIN 17.03f
#define TEMP_MAX 29.90f
#define HUM_MIN 52.00f
#define HUM_MAX 85.00f

// ==================================================
// 2. OBJECT INITIALIZATION
// ==================================================

DHT dht(DHTPIN, DHTTYPE);

// Tiga operator:
// Fully Connected, Logistic, Softmax
Eloquent::TF::Sequential<3, ARENA_SIZE> tf;

const char* rooms[] = {
    "Living_Room",
    "Bedroom",
    "Kitchen",
    "Bathroom"
};

const char* labels[] = {
    "OFF",
    "HEATING",
    "COOLING"
};

int room = -1;
int occupancy = -1;

unsigned long lastRead = 0;

String command;

// ==================================================
// 3. RESET OUTPUT
// ==================================================

// Menonaktifkan seluruh output
void resetOutput() {
    digitalWrite(PIN_OFF, LOW);
    digitalWrite(PIN_HEATING, LOW);
    digitalWrite(PIN_COOLING, LOW);
}

// ==================================================
// 4. ARGMAX FUNCTION
// ==================================================

// Menentukan kelas dengan probabilitas tertinggi
int argmax(const float* probabilities) {

    int maxIndex = 0;

    for (int i = 1; i < NUM_OUTPUTS; i++) {

        if (probabilities[i] > probabilities[maxIndex]) {
            maxIndex = i;
        }

    }

    return maxIndex;
}

// ==================================================
// 5. OUTPUT CONTROL
// ==================================================

void controlOutput(int predictedClass) {

    // Pastikan seluruh output LOW terlebih dahulu
    resetOutput();

    switch (predictedClass) {

        case 0:
            // OFF
            digitalWrite(PIN_OFF, HIGH);
            break;

        case 1:
            // HEATING
            digitalWrite(PIN_HEATING, HIGH);
            break;

        case 2:
            // COOLING
            digitalWrite(PIN_COOLING, HIGH);
            break;

        default:
            resetOutput();
            break;
    }
}

// ==================================================
// 6. SETUP
// ==================================================


void setup() {

    Serial.begin(115200);
    delay(1000);

    Serial.println("[DEBUG 1] Setup started");

    pinMode(PIN_OFF, OUTPUT);
    pinMode(PIN_HEATING, OUTPUT);
    pinMode(PIN_COOLING, OUTPUT);

    resetOutput();
    Serial.println("[DEBUG 2] GPIO initialized");

    dht.begin();
    Serial.println("[DEBUG 3] DHT22 initialized");

    tf.setNumInputs(NUM_INPUTS);
    tf.setNumOutputs(NUM_OUTPUTS);
    Serial.println("[DEBUG 4] Input/output configured");

    tf.resolver.AddFullyConnected();
    Serial.println("[DEBUG 5] FullyConnected added");

    tf.resolver.AddLogistic();
    Serial.println("[DEBUG 6] Logistic added");

    tf.resolver.AddSoftmax();
    Serial.println("[DEBUG 7] Softmax added");

    Serial.println("[DEBUG 8] Starting model initialization");

    if (!tf.begin(hvac_model).isOk()) {

        Serial.println("Model initialization failed");
        Serial.println(tf.exception.toString());

        resetOutput();

        while (true) {
            delay(1000);
        }
    }

    Serial.println("[DEBUG 9] Model initialized successfully");

    Serial.println();
    Serial.println("================================");
    Serial.println("SMART HOME HVAC CLASSIFICATION");
    Serial.println("ANN Architecture: 7-8-3");
    Serial.println("Model initialized successfully");
    Serial.println("================================");

    Serial.println("Room selection:");
    Serial.println("0 = Living_Room");
    Serial.println("1 = Bedroom");
    Serial.println("2 = Kitchen");
    Serial.println("3 = Bathroom");

    Serial.println();
    Serial.println("Occupancy: 0, 1, or 2");
    Serial.println("Enter room,occupancy");
    Serial.println("Example: 1,2");
    Serial.println("Enable Newline in Serial Monitor");
    Serial.println("--------------------------------");
}


// ==================================================
// 7. MAIN LOOP
// ==================================================

void loop() {

    // ------------------------------------------------
    // A. Membaca input manual dari Serial Monitor
    // ------------------------------------------------

    while (Serial.available()) {

        char c = Serial.read();

        if (c == '\r') continue;

        if (c == '\n') {

            command.trim();

            int r, o;
            char extra;

            if (sscanf(command.c_str(), "%d,%d %c",
                       &r, &o, &extra) == 2 &&
                r >= 0 && r < 4 &&
                o >= 0 && o <= 2) {

                room = r;
                occupancy = o;

                resetOutput();

                Serial.println();
                Serial.println("Input accepted");

                Serial.printf(
                    "Room: %s | Occupancy: %d\n",
                    rooms[room],
                    occupancy
                );

            } else {

                Serial.println(
                    "Invalid input; use room,occupancy"
                );

            }

            command = "";

        } else if (command.length() < 64) {

            command += c;

        }
    }

    // ------------------------------------------------
    // B. Interval pembacaan sensor
    // ------------------------------------------------

    if (room < 0 || occupancy < 0 ||
        millis() - lastRead < READ_INTERVAL) {

        return;
    }

    lastRead = millis();

    // ------------------------------------------------
    // C. Akuisisi data sensor
    // ------------------------------------------------

    float temp = dht.readTemperature();
    float hum = dht.readHumidity();

    // ------------------------------------------------
    // D. Validasi pembacaan sensor
    // ------------------------------------------------

    if (!isfinite(temp) || !isfinite(hum)) {

        Serial.println("DHT22 read failed");

        resetOutput();
        return;
    }

    // ------------------------------------------------
    // E. Validasi rentang dataset
    // ------------------------------------------------

    if (temp < TEMP_MIN || temp > TEMP_MAX ||
        hum < HUM_MIN || hum > HUM_MAX) {

        Serial.printf(
            "Outside dataset range: T=%.2f H=%.2f\n",
            temp,
            hum
        );

        Serial.println("Prediction skipped");

        resetOutput();
        return;
    }

    // ------------------------------------------------
    // F. Standardisasi fitur numerik
    // ------------------------------------------------

    float input[NUM_INPUTS] = {

        (temp - MEAN[0]) / SCALE[0],

        (hum - MEAN[1]) / SCALE[1],

        (occupancy - MEAN[2]) / SCALE[2],

        0.0f,
        0.0f,
        0.0f,
        0.0f

    };

    // One-hot encoding untuk Room
    input[3 + room] = 1.0f;

    // ------------------------------------------------
    // G. Inferensi ANN
    // ------------------------------------------------

    if (!tf.predict(input).isOk()) {

        Serial.println("ANN inference failed");
        Serial.println(tf.exception.toString());

        resetOutput();
        return;
    }

    // ------------------------------------------------
    // H. Mengambil tiga probabilitas output
    // ------------------------------------------------

    float probabilities[NUM_OUTPUTS] = {

        tf.output(0), // OFF

        tf.output(1), // HEATING

        tf.output(2)  // COOLING

    };

    // ------------------------------------------------
    // I. Validasi output ANN
    // ------------------------------------------------

    float totalProbability = 0.0f;

    for (int i = 0; i < NUM_OUTPUTS; i++) {

        if (!isfinite(probabilities[i]) ||
            probabilities[i] < 0.0f ||
            probabilities[i] > 1.0f) {

            Serial.println("Invalid ANN output");

            resetOutput();
            return;
        }

        totalProbability += probabilities[i];
    }

    // Validasi jumlah probabilitas Softmax
    if (fabsf(totalProbability - 1.0f) > 0.01f) {

        Serial.println("Invalid Softmax probability");

        resetOutput();
        return;
    }

    // ------------------------------------------------
    // J. Menentukan kelas menggunakan Argmax
    // ------------------------------------------------

    int predictedClass = argmax(probabilities);

    float confidence = probabilities[predictedClass];

    // ------------------------------------------------
    // K. Pengendalian output
    // ------------------------------------------------

    controlOutput(predictedClass);

    // ------------------------------------------------
    // L. Menampilkan hasil inferensi
    // ------------------------------------------------

    Serial.println();
    Serial.println("========== SENSOR DATA ==========");

    Serial.printf(
        "Room       : %s\n",
        rooms[room]
    );

    Serial.printf(
        "Occupancy : %d\n",
        occupancy
    );

    Serial.printf(
        "Temperature : %.2f C\n",
        temp
    );

    Serial.printf(
        "Humidity : %.2f %%\n",
        hum
    );

    Serial.println();
    Serial.println("========== ANN OUTPUT ===========");

    Serial.printf(
        "P(OFF) : %.5f (%.2f%%)\n",
        probabilities[0],
        probabilities[0] * 100.0f
    );

    Serial.printf(
        "P(HEATING) : %.5f (%.2f%%)\n",
        probabilities[1],
        probabilities[1] * 100.0f
    );

    Serial.printf(
        "P(COOLING) : %.5f (%.2f%%)\n",
        probabilities[2],
        probabilities[2] * 100.0f
    );

    Serial.printf(
        "Total : %.5f\n",
        totalProbability
    );

    Serial.println();
    Serial.println("========== PREDICTION ===========");

    Serial.printf(
        "Class ID : %d\n",
        predictedClass
    );

    Serial.printf(
        "HVAC Status : %s\n",
        labels[predictedClass]
    );

    Serial.printf(
        "Confidence : %.2f%%\n",
        confidence * 100.0f
    );

    Serial.printf(
        "Inference : %lu us\n",
        (unsigned long)tf.benchmark.microseconds()
    );

    // ------------------------------------------------
    // M. Menampilkan kondisi pin output
    // ------------------------------------------------

    Serial.println();
    Serial.println("========== GPIO STATUS ==========");

    Serial.printf(
        "GPIO26 (OFF) : %s\n",
        digitalRead(PIN_OFF) ? "HIGH" : "LOW"
    );

    Serial.printf(
        "GPIO25 (HEATING) : %s\n",
        digitalRead(PIN_HEATING) ? "HIGH" : "LOW"
    );

    Serial.printf(
        "GPIO33 (COOLING) : %s\n",
        digitalRead(PIN_COOLING) ? "HIGH" : "LOW"
    );

    Serial.println("=================================");
}
