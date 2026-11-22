import os
import numpy as np
import wfdb
from scipy.signal import find_peaks, butter, filtfilt


def normalize_signal(signal):
    signal = np.asarray(signal, dtype=np.float32)
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)


def load_mitbih_with_labels(record_name):
    path = os.path.join("data", "mitbih", record_name)
    record = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    signal = record.p_signal[:, 0].astype(np.float32)
    return signal, ann


def get_records():
    folder = os.path.join("data", "mitbih")
    if not os.path.exists(folder):
        return []

    records = []
    for file in os.listdir(folder):
        if file.endswith(".dat"):
            records.append(file.replace(".dat", ""))

    return sorted(list(set(records)))


def load_uploaded_signal(file):
    name = file.name.lower()

    if name.endswith(".csv"):
        data = np.loadtxt(file, delimiter=",")
    elif name.endswith(".txt"):
        data = np.loadtxt(file)
    else:
        raise ValueError("Only .csv and .txt files are supported.")

    if data.ndim > 1:
        data = data[:, 0]

    return np.asarray(data, dtype=np.float32)


def add_noise(signal, noise_std=0.05):
    noise = np.random.normal(0, noise_std, len(signal))
    return signal + noise


def denoise_signal(signal, cutoff=0.1, order=3):
    b, a = butter(order, cutoff)
    return filtfilt(b, a, signal).astype(np.float32)


def detect_r_peaks(signal, distance=150):
    signal = np.asarray(signal, dtype=np.float32)
    height = np.mean(signal) + 0.5 * np.std(signal)
    peaks, _ = find_peaks(signal, distance=distance, height=height)
    return peaks


def extract_beats(signal, window=90):
    peaks = detect_r_peaks(signal)
    beats = []
    positions = []

    for p in peaks:
        start = p - window
        end = p + window

        if start >= 0 and end < len(signal):
            beat = signal[start:end]
            if len(beat) == 2 * window:
                beats.append(beat)
                positions.append(p)

    return np.array(beats, dtype=np.float32), positions


def extract_beats_with_labels(signal, ann, window=90):
    beats = []
    labels = []
    positions = []

    for i, peak in enumerate(ann.sample):
        start = peak - window
        end = peak + window

        if start >= 0 and end < len(signal):
            beat = signal[start:end]
            if len(beat) == 2 * window:
                beats.append(beat)
                labels.append(ann.symbol[i])
                positions.append(peak)

    return np.array(beats, dtype=np.float32), labels, positions


def map_labels(labels):
    aami_map = {
        "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
        "A": "S", "a": "S", "J": "S", "S": "S",
        "V": "V", "E": "V",
        "F": "F",
        "/": "Q", "f": "Q", "Q": "Q"
    }
    return [aami_map.get(label, "N") for label in labels]


def is_abnormal(label):
    return label != "N"