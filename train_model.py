import wfdb
import numpy as np
import joblib
from utils.features import extract_features

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout,
    Input, BatchNormalization, Concatenate, Flatten
)
from tensorflow.keras.callbacks import EarlyStopping

# ===============================
# LOAD DATA
# ===============================
records = ["100","101","102","103","104","105","106","107","108"]

beats, labels = [], []
window_size = 90

for rec in records:
    print(f"Loading {rec}")
    record = wfdb.rdrecord(f"data/{rec}")
    ann = wfdb.rdann(f"data/{rec}", 'atr')
    signal = record.p_signal[:,0]

    for i in range(len(ann.sample)):
        c = ann.sample[i]
        s = c - window_size
        e = c + window_size

        if s >= 0 and e < len(signal):
            beats.append(signal[s:e])
            labels.append(ann.symbol[i])

# 🔥 FIX dtype
beats = np.array(beats, dtype=np.float32)
labels = np.array(labels)

print("Total beats:", len(beats))

# ===============================
# LABEL MAPPING
# ===============================
label_map = {
    'N':'N','L':'N','R':'N','e':'N','j':'N',
    'A':'S','a':'S','J':'S','S':'S',
    'V':'V','E':'V','F':'F'
}

mapped = np.array([label_map[l] if l in label_map else 'Q' for l in labels])

encoder = LabelEncoder()
encoded = encoder.fit_transform(mapped).astype(np.int32)

y = to_categorical(encoded).astype(np.float32)

features = np.array([extract_features(b) for b in beats], dtype=np.float32)
# ===============================
# NORMALIZATION
# ===============================
scaler = StandardScaler()
X = scaler.fit_transform(beats).astype(np.float32)
X = X.reshape(X.shape[0], X.shape[1], 1)

feature_scaler = StandardScaler()
features = feature_scaler.fit_transform(features).astype(np.float32)

# 🔥 FINAL dtype check
X = X.astype(np.float32)
features = features.astype(np.float32)
y = y.astype(np.float32)

print("X dtype:", X.dtype)
print("Features dtype:", features.dtype)
print("y dtype:", y.dtype)

# ===============================
# SPLIT
# ===============================
X_train, X_test, Xf_train, Xf_test, y_train, y_test = train_test_split(
    X, features, y, test_size=0.2, random_state=42
)

early = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# ===============================
# CNN MODEL
# ===============================
print("\nTraining CNN...")

cnn = Sequential([
    Conv1D(32,3,activation='relu',input_shape=(180,1)),
    MaxPooling1D(2),
    Conv1D(64,3,activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(64,activation='relu'),
    Dropout(0.5),
    Dense(y.shape[1],activation='softmax')
])

cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
cnn.fit(X_train, y_train, epochs=15, validation_split=0.2, callbacks=[early])

# ===============================
# LSTM MODEL
# ===============================
print("\nTraining LSTM...")

lstm = Sequential([
    LSTM(64, input_shape=(180,1)),
    Dense(64,activation='relu'),
    Dropout(0.5),
    Dense(y.shape[1],activation='softmax')
])

lstm.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
lstm.fit(X_train, y_train, epochs=15, validation_split=0.2, callbacks=[early])

# ===============================
# HYBRID MODEL
# ===============================
print("\nTraining Hybrid...")

sig_in = Input(shape=(180,1))
feat_in = Input(shape=(15,))   # 🔥 updated

x = Conv1D(32,3,activation='relu')(sig_in)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)

x = Conv1D(64,3,activation='relu')(x)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)

x = LSTM(32)(x)

x = Concatenate()([x, feat_in])

x = Dense(64,activation='relu')(x)
x = Dropout(0.5)(x)

out = Dense(y.shape[1],activation='softmax')(x)

hybrid = Model([sig_in, feat_in], out)

hybrid.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
hybrid.fit([X_train, Xf_train], y_train,
           epochs=20, validation_split=0.2, callbacks=[early])

# ===============================
# RESULTS
# ===============================
print("\n==============================")
print(" FINAL MODEL ACCURACIES ")
print("==============================")

cnn_acc = cnn.evaluate(X_test, y_test, verbose=0)[1]
lstm_acc = lstm.evaluate(X_test, y_test, verbose=0)[1]
hybrid_acc = hybrid.evaluate([X_test, Xf_test], y_test, verbose=0)[1]

print(f"CNN Accuracy   : {cnn_acc:.6f}")
print(f"LSTM Accuracy  : {lstm_acc:.6f}")
print(f"Hybrid Accuracy: {hybrid_acc:.6f}")

# ===============================
# SAVE FILES
# ===============================
cnn.save("cnn.h5")
lstm.save("lstm.h5")
hybrid.save("hybrid.h5")

joblib.dump(scaler, "scaler.pkl")
joblib.dump(feature_scaler, "feature_scaler.pkl")
joblib.dump(encoder, "encoder.pkl")

print("\nAll models saved successfully!")