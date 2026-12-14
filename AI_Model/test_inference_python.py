from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

# ==================================================
# 1. KONFIGURASI
# ==================================================
BASE = Path(__file__).resolve().parent
OUT = BASE / 'ESP32_HVAC'
OUT.mkdir(exist_ok=True)

SEED = 42
EPOCHS = 300
BATCH_SIZE = 1

ROOMS = ['Living_Room', 'Bedroom', 'Kitchen', 'Bathroom']
NUM = ['Temp_C', 'Humidity_Pct', 'Occupancy']
LABELS = ['OFF', 'HEATING', 'COOLING']
CLASS_IDS = [0, 1, 2]
NUM_INPUTS = 7
NUM_OUTPUTS = 3

tf.keras.utils.set_random_seed(SEED)

# ==================================================
# 2. LOAD & SPLIT DATASET
# ==================================================
data = pd.read_csv(BASE / 'smart_home_iot_for_esp32.csv')
X = data[NUM + ['Room']]
y = data['HVAC_Status'].map({'OFF': 0, 'HEATING': 1, 'COOLING': 2}).astype(np.int32)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.15, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.15 / 0.85, random_state=SEED, stratify=y_dev
)

scaler = StandardScaler().fit(X_train[NUM])

def preprocess(frame):
    numeric = scaler.transform(frame[NUM])
    room = np.column_stack([(frame.Room == r).to_numpy() for r in ROOMS])
    return np.concatenate([numeric, room], axis=1).astype(np.float32)

Xtr, Xva, Xte = map(preprocess, [X_train, X_val, X_test])

# ==================================================
# 3. ARSITEKTUR ANN (DENSE 8 NEURON)
# ==================================================
model = tf.keras.Sequential([
    tf.keras.Input(shape=(NUM_INPUTS,)),
    tf.keras.layers.Dense(8, activation='sigmoid'),
    tf.keras.layers.Dense(NUM_OUTPUTS, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callback untuk menyimpan bobot terbaik
class BestMacroF1(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best = (-1., -float('inf'))
        self.weights = None
        self.epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        p = self.model(Xva, training=False).numpy()
        pred = np.argmax(p, axis=1)
        score = f1_score(y_val, pred, labels=CLASS_IDS, average='macro', zero_division=0)
        key = (score, -logs['val_loss'])
        if key > self.best:
            self.best = key
            self.weights = self.model.get_weights()
            self.epoch = epoch + 1

best = BestMacroF1()
model.fit(Xtr, y_train, validation_data=(Xva, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, callbacks=[best], verbose=0)
model.set_weights(best.weights)

# ==================================================
# 4. EVALUASI AKURASI (TARGET >= 85%) & EKSPOR TFLITE
# ==================================================
_, test_acc = model.evaluate(Xte, y_test, verbose=0)
print(f"Best Epoch: {best.epoch} | Test Accuracy: {test_acc * 100:.2f}% (Target: >= 85.00%)")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_content = converter.convert()
(BASE / 'ann_hvac_dense8.tflite').write_bytes(tflite_content)

# Ekspor ulang model.h & preprocessing.h untuk Wokwi/ESP32
lines = [', '.join(f'0x{b:02x}' for b in tflite_content[i:i + 12]) for i in range(0, len(tflite_content), 12)]
(OUT / 'model.h').write_text(
    '#pragma once\n\n'
    'alignas(16) const unsigned char hvac_model[] = {\n '
    + ',\n '.join(lines)
    + '\n};\n\n'
    + f'const unsigned int hvac_model_len = {len(tflite_content)};\n',
    encoding='utf-8'
)

# ==================================================
# 5. INFERENSI 10 DATA UJI LENGKAP
# ==================================================
interpreter = tf.lite.Interpreter(model_content=tflite_content)
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

data_uji = pd.DataFrame([
    {'Temp_C': 29.40, 'Humidity_Pct': 79.40, 'Room': 'Bedroom',     'Occupancy': 2},
    {'Temp_C': 26.30, 'Humidity_Pct': 58.00, 'Room': 'Kitchen',     'Occupancy': 1},
    {'Temp_C': 29.90, 'Humidity_Pct': 83.50, 'Room': 'Living_Room', 'Occupancy': 1},
    {'Temp_C': 23.10, 'Humidity_Pct': 52.00, 'Room': 'Living_Room', 'Occupancy': 1},
    {'Temp_C': 18.50, 'Humidity_Pct': 45.00, 'Room': 'Bedroom',     'Occupancy': 1},
    {'Temp_C': 17.20, 'Humidity_Pct': 40.50, 'Room': 'Living_Room', 'Occupancy': 2},
    {'Temp_C': 24.00, 'Humidity_Pct': 60.00, 'Room': 'Bathroom',    'Occupancy': 0},
    {'Temp_C': 22.40, 'Humidity_Pct': 50.20, 'Room': 'Kitchen',     'Occupancy': 0},
    {'Temp_C': 31.20, 'Humidity_Pct': 75.00, 'Room': 'Kitchen',     'Occupancy': 2},
    {'Temp_C': 19.00, 'Humidity_Pct': 65.00, 'Room': 'Bathroom',    'Occupancy': 1},
])

X_uji = preprocess(data_uji)
hasil_baris = []

for idx, row in data_uji.iterrows():
    interpreter.set_tensor(inp['index'], X_uji[idx].reshape(1, 7))
    interpreter.invoke()
    probs = interpreter.get_tensor(out['index'])[0]
    pred_label = LABELS[int(np.argmax(probs))]

    hasil_baris.append({
        'No.': idx + 1,
        'Suhu (°C)': f"{row['Temp_C']:.2f}".replace('.', ','),
        'RH (%)': f"{row['Humidity_Pct']:.2f}".replace('.', ','),
        'Room': row['Room'].replace('_', ' '),
        'Occupancy': int(row['Occupancy']),
        'P(OFF)': f"{probs[0]*100:.2f}%".replace('.', ','),
        'P(HEATING)': f"{probs[1]*100:.2f}%".replace('.', ','),
        'P(COOLING)': f"{probs[2]*100:.2f}%".replace('.', ','),
        'Prediksi': pred_label
    })

df_hasil = pd.DataFrame(hasil_baris)
print('\n========== HASIL 10 PENGUJIAN INFERENSI (DENSE 8) ==========')
print(df_hasil.to_string(index=False))
df_hasil.to_csv(BASE / 'tabel_10_uji_dense8.csv', sep=';', index=False)