import os
import wfdb
import numpy as np
import joblib
import json

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout,
    Input, BatchNormalization, Flatten, Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping

# =========================================================
# SETTINGS
# =========================================================
DATA_PATH = "data/mitbih"
WINDOW_SIZE = 90

# =========================================================
# GET ALL RECORDS
# =========================================================
records = sorted(list(set([
    f.replace(".dat", "") for f in os.listdir(DATA_PATH) if f.endswith(".dat")
])))

print("📂 Records Found:", records)

# =========================================================
# LOAD DATA
# =========================================================
beats = []
labels = []

for rec in records:
    print(f"🔄 Processing Record: {rec}")

    record = wfdb.rdrecord(os.path.join(DATA_PATH, rec))
    ann = wfdb.rdann(os.path.join(DATA_PATH, rec), "atr")

    signal = record.p_signal[:, 0]

    for i in range(len(ann.sample)):
        center = ann.sample[i]
        start = center - WINDOW_SIZE
        end = center + WINDOW_SIZE

        if start >= 0 and end < len(signal):
            beat = signal[start:end]

            if len(beat) == 2 * WINDOW_SIZE:
                beats.append(beat)
                labels.append(ann.symbol[i])

# =========================================================
# CONVERT TO ARRAY
# =========================================================
beats = np.array(beats)
labels = np.array(labels)

print("✅ Total Beats:", len(beats))

# =========================================================
# LABEL MAPPING (AAMI)
# =========================================================
def map_label(l):
    mapping = {
        "N":"N","L":"N","R":"N",
        "A":"S","a":"S",
        "V":"V","E":"V",
        "F":"F"
    }
    return mapping.get(l, "N")

labels = np.array([map_label(l) for l in labels])

# =========================================================
# SCALING
# =========================================================
scaler = StandardScaler()
beats_scaled = scaler.fit_transform(beats)

# reshape for deep learning
X = beats_scaled.reshape(len(beats_scaled), beats_scaled.shape[1], 1)

# =========================================================
# ENCODING LABELS
# =========================================================
encoder = LabelEncoder()
y = encoder.fit_transform(labels)
y = to_categorical(y)

# =========================================================
# TRAIN TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("📊 Train Shape:", X_train.shape)

# =========================================================
# ================= CNN MODEL =================
# =========================================================
cnn = Sequential([
    Conv1D(32, 3, activation='relu', input_shape=(X.shape[1],1)),
    BatchNormalization(),
    MaxPooling1D(2),

    Conv1D(64, 3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(2),

    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(y.shape[1], activation='softmax')
])

cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# =========================================================
# ================= LSTM MODEL =================
# =========================================================
lstm = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X.shape[1],1)),
    Dropout(0.3),
    LSTM(32),

    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(y.shape[1], activation='softmax')
])

lstm.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# =========================================================
# ================= HYBRID MODEL =================
# =========================================================
input_layer = Input(shape=(X.shape[1],1))

# CNN branch
cnn_branch = Conv1D(32,3,activation='relu')(input_layer)
cnn_branch = MaxPooling1D(2)(cnn_branch)
cnn_branch = Flatten()(cnn_branch)

# LSTM branch
lstm_branch = LSTM(32)(input_layer)

# Merge
merged = Concatenate()([cnn_branch, lstm_branch])

dense = Dense(64, activation='relu')(merged)
drop = Dropout(0.5)(dense)
output = Dense(y.shape[1], activation='softmax')(drop)

hybrid = Model(inputs=input_layer, outputs=output)

hybrid.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# =========================================================
# TRAIN MODELS
# =========================================================
early_stop = EarlyStopping(patience=3, restore_best_weights=True)

print("🚀 Training CNN...")
cnn.fit(X_train, y_train, epochs=10, validation_data=(X_test,y_test), callbacks=[early_stop])

print("🚀 Training LSTM...")
lstm.fit(X_train, y_train, epochs=10, validation_data=(X_test,y_test), callbacks=[early_stop])

print("🚀 Training HYBRID...")
hybrid.fit(X_train, y_train, epochs=10, validation_data=(X_test,y_test), callbacks=[early_stop])

# =========================================================
# SAVE MODELS
# =========================================================
os.makedirs("models", exist_ok=True)

cnn.save("models/cnn.h5")
lstm.save("models/lstm.h5")
hybrid.save("models/hybrid.h5")

joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoder, "models/encoder.pkl")

# save metrics
with open("models/metrics.json", "w") as f:
    json.dump({"window_size": WINDOW_SIZE}, f)

print("✅ Training Completed & Models Saved!")