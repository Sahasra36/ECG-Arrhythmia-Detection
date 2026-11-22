import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import load_model

from utils.loader import (
    add_noise,
    denoise_signal,
    extract_beats,
    extract_beats_with_labels,
    get_records,
    is_abnormal,
    load_mitbih_with_labels,
    load_uploaded_signal,
    map_labels,
    normalize_signal,
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="ECG AI Clinical Dashboard",
    page_icon="💓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PREMIUM CSS
# =========================================================
st.markdown("""
<style>

/* APP BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #eaf2ff 0%, #f7fbff 45%, #eef2f3 100%);
}

/* GLOBAL TEXT */
html, body, [class*="css"] {
    color: #111111 !important;
}

/* HEADINGS */
h1, h2, h3, h4, h5, h6 {
    color: #103a7a !important;
    font-weight: 700 !important;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.92) !important;
    border-right: 1px solid rgba(16,58,122,0.08);
}

section[data-testid="stSidebar"] * {
    color: #111111 !important;
}

/* GLASS CARD */
.glass-card {
    background: rgba(255,255,255,0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 22px;
    padding: 18px 20px;
    box-shadow: 0 10px 30px rgba(16,58,122,0.10);
    border: 1px solid rgba(255,255,255,0.55);
    margin-bottom: 18px;
}

/* METRIC CARD */
.metric-card {
    background: rgba(255,255,255,0.88);
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.08);
    text-align: center;
    border: 1px solid rgba(16,58,122,0.06);
}

/* TITLE */
.hero-title {
    text-align: center;
    font-size: 2.6rem;
    font-weight: 800;
    color: #103a7a;
    margin-bottom: 0.2rem;
}

.hero-subtitle {
    text-align: center;
    color: #43546c !important;
    font-size: 1rem;
    margin-bottom: 1rem;
}

/* AUTH CARD */
.auth-card {
    background: rgba(255,255,255,0.88);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 24px;
    padding: 36px 40px;
    box-shadow: 0 12px 40px rgba(16,58,122,0.13);
    border: 1px solid rgba(255,255,255,0.60);
    max-width: 420px;
    margin: 0 auto;
}

.auth-title {
    text-align: center;
    font-size: 1.7rem;
    font-weight: 800;
    color: #103a7a;
    margin-bottom: 0.3rem;
}

.auth-subtitle {
    text-align: center;
    color: #43546c;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

/* BUTTON */
.stButton button {
    background: linear-gradient(135deg, #1f3c88, #3b6cb7) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    height: 44px !important;
    font-weight: 600 !important;
}

/* SELECTBOX / MULTISELECT */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #111111 !important;
    border-radius: 12px !important;
    border: 1px solid rgba(16,58,122,0.10) !important;
}

/* DROPDOWN LIST */
ul[role="listbox"] {
    background: #ffffff !important;
    color: #111111 !important;
}

/* INPUT */
.stTextInput input, .stTextArea textarea {
    background: #ffffff !important;
    color: #111111 !important;
    border-radius: 12px !important;
}

/* RADIO */
div[data-testid="stRadio"] label {
    color: #111111 !important;
    font-weight: 600 !important;
}

/* SLIDER LABELS */
.stSlider * {
    color: #111111 !important;
}

/* DATAFRAME */
.dataframe td, .dataframe th {
    color: #111111 !important;
}

/* TABS */
button[data-baseweb="tab"] {
    color: #103a7a !important;
    font-weight: 600 !important;
}

/* METRIC VALUE */
[data-testid="stMetricValue"] {
    color: #111111 !important;
}

.small-note {
    color: #55657a !important;
    font-size: 0.92rem;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# AUTH HELPERS
# =========================================================
USERS_FILE = "users.json"

def load_users():
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_users(users: dict):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=4)

def authenticate(username: str, password: str) -> dict | None:
    users = load_users()
    user = users.get(username)
    if user and user["password"] == password:
        return user
    return None

def register_user(username: str, password: str, role: str = "user") -> bool:
    users = load_users()
    if username in users:
        return False
    users[username] = {"password": password, "role": role}
    save_users(users)
    return True

# =========================================================
# SESSION STATE INIT
# =========================================================
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.username = ""
    st.session_state.role = ""
if "auth_page" not in st.session_state:
    st.session_state.auth_page = "login"  # "login" | "signup"

# =========================================================
# AUTH GATE — show login/signup if not authenticated
# =========================================================
if not st.session_state.authenticated:

    # Centred layout
    _, col, _ = st.columns([1, 1.6, 1])

    with col:
        st.markdown('<div class="hero-title">💓 ECG AI Dashboard</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-subtitle">Arrhythmia detection powered by deep learning</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # Toggle between Login / Sign Up
        tab_login, tab_signup = st.tabs(["🔑  Log In", "📝  Sign Up"])

        # --------------------------------------------------
        # LOGIN TAB
        # --------------------------------------------------
        with tab_login:
            st.markdown("<br>", unsafe_allow_html=True)
            username_in = st.text_input("Username", key="login_user", placeholder="Enter username")
            password_in = st.text_input("Password", type="password", key="login_pass", placeholder="Enter password")
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("Log In", use_container_width=True, key="btn_login"):
                if not username_in or not password_in:
                    st.warning("Please fill in both fields.")
                else:
                    user_data = authenticate(username_in.strip(), password_in)
                    if user_data:
                        st.session_state.authenticated = True
                        st.session_state.username = username_in.strip()
                        st.session_state.role = user_data["role"]
                        st.success(f"Welcome back, **{username_in}**!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        # --------------------------------------------------
        # SIGN UP TAB
        # --------------------------------------------------
        with tab_signup:
            st.markdown("<br>", unsafe_allow_html=True)
            new_user = st.text_input("Choose a Username", key="signup_user", placeholder="New username")
            new_pass = st.text_input("Choose a Password", type="password", key="signup_pass", placeholder="New password")
            new_pass2 = st.text_input("Confirm Password", type="password", key="signup_pass2", placeholder="Repeat password")
            new_role = st.selectbox("Role", ["user", "doctor"], key="signup_role")
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("Create Account", use_container_width=True, key="btn_signup"):
                if not new_user or not new_pass or not new_pass2:
                    st.warning("Please fill in all fields.")
                elif new_pass != new_pass2:
                    st.error("Passwords do not match.")
                elif len(new_pass) < 4:
                    st.error("Password must be at least 4 characters.")
                else:
                    ok = register_user(new_user.strip(), new_pass, new_role)
                    if ok:
                        st.success("Account created! You can now log in.")
                    else:
                        st.error("Username already exists. Please choose another.")

    st.stop()   # ← nothing below runs until authenticated

# =========================================================
# LOGGED-IN HEADER  (sidebar logout button)
# =========================================================
with st.sidebar:
    st.markdown(f"👤 **{st.session_state.username}** `({st.session_state.role})`")
    if st.button("Log Out"):
        st.session_state.authenticated = False
        st.session_state.username = ""
        st.session_state.role = ""
        st.rerun()
    st.markdown("---")

# =========================================================
# HEADER
# =========================================================
st.markdown('<div class="hero-title">💓 ECG AI Clinical Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Intelligent beat-wise arrhythmia detection using CNN, LSTM, and Hybrid deep learning models</div>',
    unsafe_allow_html=True
)

# =========================================================
# LOAD MODELS
# =========================================================
@st.cache_resource
def load_models():
    cnn_model = load_model("models/cnn.h5")
    lstm_model = load_model("models/lstm.h5")
    hybrid_model = load_model("models/hybrid.h5")

    scaler = joblib.load("models/scaler.pkl")
    encoder = joblib.load("models/encoder.pkl")

    with open("models/metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    window = int(metrics["window_size"])
    return cnn_model, lstm_model, hybrid_model, scaler, encoder, window

cnn_model, lstm_model, hybrid_model, scaler, encoder, WINDOW = load_models()

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown("## Controls")
st.sidebar.markdown("Use MIT-BIH records or upload your own ECG file.")
mode = st.sidebar.radio("Input Type", ["MIT-BIH", "Upload"])
noise_level = st.sidebar.slider("Noise Level", 0.01, 0.20, 0.05, 0.01)
viz_option = st.sidebar.selectbox(
    "Visualization",
    [
        "Confusion Matrix",
        "ROC Curve",
        "PCA",
        "Confidence Distribution",
        "Class Distribution"
    ]
)

true_labels = None
record_name = None

# =========================================================
# LOAD DATA
# =========================================================
if mode == "MIT-BIH":
    records = get_records()
    if not records:
        st.error("No MIT-BIH records found in data/mitbih.")
        st.stop()

    record_name = st.sidebar.selectbox("Select Record", records)
    raw_signal, ann = load_mitbih_with_labels(record_name)
    beats, true_labels_raw, positions = extract_beats_with_labels(raw_signal, ann, WINDOW)
    true_labels = map_labels(true_labels_raw)
else:
    uploaded_file = st.sidebar.file_uploader("Upload ECG File", type=["csv", "txt"])
    if uploaded_file is None:
        st.info("Please upload a CSV or TXT ECG file.")
        st.stop()

    record_name = uploaded_file.name
    raw_signal = load_uploaded_signal(uploaded_file)
    beats, positions = extract_beats(raw_signal, WINDOW)

if beats is None or len(beats) == 0:
    st.error("No beats detected in this signal.")
    st.stop()

# =========================================================
# SIGNAL PROCESSING
# =========================================================
signal = normalize_signal(raw_signal)
noisy_signal = add_noise(signal, noise_level)
clean_signal = denoise_signal(noisy_signal)

# =========================================================
# MODEL PREDICTIONS
# =========================================================
beats_scaled = scaler.transform(beats)
beats_scaled_3d = beats_scaled.reshape(len(beats_scaled), beats_scaled.shape[1], 1)

start = time.time()
cnn_probs = cnn_model.predict(beats_scaled_3d, verbose=0)
lstm_probs = lstm_model.predict(beats_scaled_3d, verbose=0)
hyb_probs = hybrid_model.predict(beats_scaled_3d, verbose=0)
elapsed = time.time() - start

cnn_labels = encoder.inverse_transform(np.argmax(cnn_probs, axis=1))
lstm_labels = encoder.inverse_transform(np.argmax(lstm_probs, axis=1))
hyb_labels = encoder.inverse_transform(np.argmax(hyb_probs, axis=1))

# =========================================================
# SUMMARY
# =========================================================
total_beats = len(hyb_labels)
abnormal_beats = int(np.sum(hyb_labels != "N"))
abnormal_percent = (abnormal_beats / total_beats) * 100

if abnormal_percent < 10:
    severity = "Low"
elif abnormal_percent < 30:
    severity = "Moderate"
else:
    severity = "High"

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Total Beats</h4>
        <h2>{total_beats}</h2>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Abnormal Beats</h4>
        <h2>{abnormal_beats}</h2>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Abnormal %</h4>
        <h2>{abnormal_percent:.2f}%</h2>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Severity</h4>
        <h2>{severity}</h2>
    </div>
    """, unsafe_allow_html=True)

st.caption(f"Processing time: {elapsed:.3f} sec")

# =========================================================
# ACCURACY
# =========================================================
cnn_acc = lstm_acc = hyb_acc = None
if true_labels is not None and len(true_labels) > 0:
    min_len = min(len(true_labels), len(cnn_labels), len(lstm_labels), len(hyb_labels))
    cnn_acc = accuracy_score(true_labels[:min_len], cnn_labels[:min_len])
    lstm_acc = accuracy_score(true_labels[:min_len], lstm_labels[:min_len])
    hyb_acc = accuracy_score(true_labels[:min_len], hyb_labels[:min_len])

    a1, a2, a3 = st.columns(3)
    a1.metric("CNN Accuracy", f"{cnn_acc * 100:.2f}%")
    a2.metric("LSTM Accuracy", f"{lstm_acc * 100:.2f}%")
    a3.metric("Hybrid Accuracy", f"{hyb_acc * 100:.2f}%")

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Signal Analysis",
    "Per-Beat Evaluation",
    "Analytics",
    "Doctor Notes"
])

# =========================================================
# TAB 1: SIGNAL ANALYSIS
# =========================================================
with tab1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Signal Analysis")
    st.write(f"**Input:** {record_name}")

    c1, c2 = st.columns(2)

    with c1:
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(signal[:1000], color="#1f3c88")
        ax1.set_title("Normalized ECG Signal")
        ax1.set_xlabel("Sample")
        ax1.set_ylabel("Amplitude")
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(signal[:500], label="Original")
        ax2.plot(noisy_signal[:500], label="Noisy")
        ax2.plot(clean_signal[:500], label="Denoised")
        ax2.set_title("Original vs Noisy vs Denoised")
        ax2.legend()
        st.pyplot(fig2)

    st.markdown("### Final Diagnosis")
    if abnormal_percent > 20:
        st.error(f"⚠️ Arrhythmia Detected ({abnormal_percent:.2f}% abnormal beats)")
    else:
        st.success(f"✅ Normal ECG ({abnormal_percent:.2f}% abnormal beats)")
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# TAB 2: PER-BEAT EVALUATION
# =========================================================
with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Per-Beat Evaluation")

    idx = st.selectbox("Select Beat", list(range(total_beats)))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("CNN Prediction", cnn_labels[idx])
        st.info(f"Confidence: {np.max(cnn_probs[idx]) * 100:.2f}%")
    with c2:
        st.metric("LSTM Prediction", lstm_labels[idx])
        st.info(f"Confidence: {np.max(lstm_probs[idx]) * 100:.2f}%")
    with c3:
        st.metric("Hybrid Prediction", hyb_labels[idx])
        st.info(f"Confidence: {np.max(hyb_probs[idx]) * 100:.2f}%")

    beat_status = "Abnormal" if is_abnormal(hyb_labels[idx]) else "Normal"
    st.write(f"**Selected Beat Status:** {beat_status}")

    beat_color = "crimson" if beat_status == "Abnormal" else "seagreen"
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.plot(beats[idx], color=beat_color)
    ax3.set_title(f"Beat {idx} - {hyb_labels[idx]}")
    ax3.set_xlabel("Samples in Beat Window")
    ax3.set_ylabel("Amplitude")
    st.pyplot(fig3)

    per_beat_df = pd.DataFrame({
        "Beat": np.arange(total_beats),
        "CNN": cnn_labels,
        "LSTM": lstm_labels,
        "Hybrid": hyb_labels,
        "Hybrid Confidence (%)": np.round(np.max(hyb_probs, axis=1) * 100, 2),
        "Status": ["Abnormal" if is_abnormal(x) else "Normal" for x in hyb_labels]
    })
    st.dataframe(per_beat_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# TAB 3: ANALYTICS
# =========================================================
with tab3:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Analytics")

    if viz_option == "Confusion Matrix":
        if true_labels is None or len(true_labels) == 0:
            st.warning("Labels not available for this dataset.")
        else:
            y_true = true_labels[:len(hyb_labels)]
            cm = confusion_matrix(y_true, hyb_labels)

            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", ax=ax)
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)

    elif viz_option == "ROC Curve":
        if true_labels is None or len(true_labels) == 0:
            st.warning("Labels not available for this dataset.")
        else:
            y_true = true_labels[:len(hyb_labels)]
            y_true_bin = [0 if l == "N" else 1 for l in y_true]
            y_score = np.max(hyb_probs, axis=1)

            if len(np.unique(y_true_bin)) < 2:
                st.info("ROC curve is not available because only one class is present.")
            else:
                fpr, tpr, _ = roc_curve(y_true_bin, y_score)
                roc_auc = auc(fpr, tpr)

                fig, ax = plt.subplots(figsize=(7, 5))
                ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
                ax.plot([0, 1], [0, 1], '--')
                ax.legend()
                ax.set_title("ROC Curve")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                st.pyplot(fig)

    elif viz_option == "PCA":
        data = beats_scaled.reshape(len(beats_scaled), -1)[:200]
        pca = PCA(n_components=2)
        res = pca.fit_transform(data)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(res[:, 0], res[:, 1], alpha=0.7)
        ax.set_title("PCA Analysis")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        st.pyplot(fig)

    elif viz_option == "Confidence Distribution":
        conf = np.max(hyb_probs, axis=1)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(conf, bins=20)
        ax.set_title("Confidence Distribution")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    elif viz_option == "Class Distribution":
        n = int(np.sum(hyb_labels == "N"))
        a = int(np.sum(hyb_labels != "N"))

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(["Normal", "Abnormal"], [n, a])
        ax.set_title("Class Distribution")
        st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# TAB 4: DOCTOR NOTES
# =========================================================
with tab4:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Doctor Notes")

    note = st.text_area("Enter clinical observations here...", height=180)

    if st.button("Save Notes"):
        with open("doctor_notes.txt", "a", encoding="utf-8") as f:
            f.write(f"Input: {record_name}\n")
            f.write(f"User: {st.session_state.username} ({st.session_state.role})\n")
            f.write(f"Final Diagnosis: {'Arrhythmia Detected' if abnormal_percent > 20 else 'Normal ECG'}\n")
            f.write(f"Notes: {note}\n")
            f.write("-" * 60 + "\n")
        st.success("Notes saved successfully.")

    summary_df = pd.DataFrame({
        "Metric": ["Total Beats", "Abnormal Beats", "Abnormal %", "Severity"],
        "Value": [total_beats, abnormal_beats, f"{abnormal_percent:.2f}%", severity]
    })
    st.table(summary_df)
    st.markdown('</div>', unsafe_allow_html=True)