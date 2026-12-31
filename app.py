from __future__ import annotations

from pathlib import Path
import json
import sys
from typing import Any

import numpy as np
import streamlit as st

try:
    import tensorflow as tf

    TF_IMPORT_ERROR: str | None = None
except Exception as exc:
    tf = None  # type: ignore[assignment]
    TF_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    import keras

    KERAS_IMPORT_ERROR: str | None = None
except Exception as exc:
    keras = None  # type: ignore[assignment]
    KERAS_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    import tensorflow_hub as hub

    HAS_TF_HUB = True
    TF_HUB_ERROR: str | None = None
except Exception as exc:
    hub = None  # type: ignore[assignment]
    HAS_TF_HUB = False
    TF_HUB_ERROR = f"{type(exc).__name__}: {exc}"

TF_AVAILABLE = tf is not None and keras is not None

st.set_page_config(
    page_title="Spam Detection (NLP & Deep Learning)",
    page_icon="📩",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ENRON_DIR = MODELS_DIR / "enron"

DEFAULT_USE_HANDLE = "https://tfhub.dev/google/universal-sentence-encoder/4"


def _extract_use_handle(config_path: Path) -> str:
    if not config_path.exists():
        return DEFAULT_USE_HANDLE
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for layer in cfg.get("layers", []):
            layer_cfg = layer.get("config", {})
            if isinstance(layer_cfg, dict):
                if "handle" in layer_cfg and isinstance(layer_cfg["handle"], str):
                    return layer_cfg["handle"]
                inner_fn = layer_cfg.get("function")
                if isinstance(inner_fn, dict) and "handle" in inner_fn:
                    return inner_fn["handle"]
    except Exception:
        pass
    return DEFAULT_USE_HANDLE


def _build_use_keras_model(use_handle: str) -> Any:
    if not TF_AVAILABLE:
        raise RuntimeError(f"TensorFlow/Keras tidak tersedia: {TF_IMPORT_ERROR or KERAS_IMPORT_ERROR}")
    if not HAS_TF_HUB or hub is None:
        raise RuntimeError("TensorFlow Hub tidak tersedia di environment ini.")

    use_layer = hub.KerasLayer(
        use_handle,
        trainable=False,
        name="universal_sentence_encoder",
    )

    text_input = keras.Input(shape=(), dtype=tf.string, name="text_input")

    def _encode(inputs: Any) -> Any:
        strings = tf.cast(tf.reshape(inputs, [-1]), tf.string)
        return use_layer(strings)

    embeddings = keras.layers.Lambda(
        _encode,
        output_shape=(512,),
        name="use_embedding",
    )(text_input)

    x = keras.layers.Dense(64, activation="relu", name="dense_64")(embeddings)
    x = keras.layers.Dropout(0.3, name="dropout_03")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="spam_prob")(x)

    return keras.Model(inputs=text_input, outputs=outputs, name="use_spam_detector")


@st.cache_resource(show_spinner=False)
def load_sms_use_model() -> tuple[Any, str]:
    if not TF_AVAILABLE:
        raise RuntimeError(
            "TensorFlow/Keras tidak dapat dimuat di runtime ini "
            f"(Python {sys.version.split()[0]}). Detail: {TF_IMPORT_ERROR or KERAS_IMPORT_ERROR}"
        )

    keras_full = MODELS_DIR / "use_transfer_learning_model.keras"
    use_weights = MODELS_DIR / "use_transfer_learning.weights.h5"
    use_config = MODELS_DIR / "model_3_config.json"

    errors: list[str] = []

    if keras_full.exists():
        custom_objs = {"KerasLayer": hub.KerasLayer} if (HAS_TF_HUB and hub is not None) else {}
        try:
            model = keras.models.load_model(keras_full, custom_objects=custom_objs)
            return model, f"SMS USE Transfer Learning ({keras_full.name})"
        except Exception as exc:
            errors.append(f"Gagal load {keras_full.name}: {exc}")

    if use_weights.exists():
        if not HAS_TF_HUB or hub is None:
            errors.append(
                "File bobot USE ditemukan, tetapi `tensorflow_hub` tidak tersedia."
            )
        else:
            try:
                handle = _extract_use_handle(use_config)
                model = _build_use_keras_model(handle)
                _ = model(tf.constant(["warmup sample text"], dtype=tf.string))
                model.load_weights(use_weights)
                return model, "SMS USE Transfer Learning (rebuilt + weights.h5)"
            except Exception as exc:
                errors.append(f"Gagal rebuild/load weights USE: {exc}")

    detail = "\n- ".join(errors) if errors else "Tidak ada file model/bobot SMS USE yang cocok."
    raise RuntimeError(f"Model SMS USE tidak dapat dimuat dari `{MODELS_DIR}`.\n- {detail}")


@st.cache_resource(show_spinner=False)
def load_enron_bilstm_model() -> tuple[Any, str]:
    if not TF_AVAILABLE:
        raise RuntimeError(
            "TensorFlow/Keras tidak dapat dimuat di runtime ini "
            f"(Python {sys.version.split()[0]}). Detail: {TF_IMPORT_ERROR or KERAS_IMPORT_ERROR}"
        )

    enron_keras = ENRON_DIR / "enron_model_2_bilstm.keras"
    if not enron_keras.exists():
        raise FileNotFoundError(
            f"File model Enron tidak ditemukan di `{enron_keras}`. "
            "Jika di-deploy ke cloud, pastikan file `.keras` tersedia atau gunakan model SMS USE."
        )
    model = keras.models.load_model(enron_keras)
    return model, f"Email Enron Bi-LSTM ({enron_keras.name})"


def predict_spam_probability(
    model: Any,
    text: str,
    invert_prob: bool = False,
) -> float:
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow/Keras tidak tersedia untuk melakukan prediksi.")

    cleaned = text.strip()
    input_tensor = tf.constant([cleaned], dtype=tf.string)
    preds = model(input_tensor, training=False)
    raw_prob = float(tf.reshape(preds, [-1])[0].numpy())
    if not np.isfinite(raw_prob):
        raw_prob = 0.0
    raw_prob = float(np.clip(raw_prob, 0.0, 1.0))
    prob = (1.0 - raw_prob) if invert_prob else raw_prob
    return float(np.clip(prob, 0.0, 1.0))


st.title("📩 Deteksi Spam (NLP & Deep Learning)")
st.caption(
    "Klasifikasi pesan **SPAM** vs **HAM** dengan pilihan model **SMS (USE Transfer Learning)** "
    "atau **Email Enron (Bi-LSTM)**."
)

if not TF_AVAILABLE:
    py_ver = sys.version.split()[0]
    st.warning(
        f"Runtime aktif menggunakan **Python {py_ver}**, sehingga **TensorFlow/Keras** gagal di-import di lingkungan ini. "
        "Untuk inferensi penuh kedua model, jalankan aplikasi secara lokal menggunakan `.venv` (`streamlit run app.py`)."
    )
    with st.expander("Detail teknis import"):
        st.code(TF_IMPORT_ERROR or KERAS_IMPORT_ERROR or "Unknown error", language="text")

with st.sidebar:
    st.header("Pengaturan Model & Prediksi")
    selected_model_mode = st.radio(
        "Pilih model:",
        options=[
            "SMS Spam (USE Transfer Learning)",
            "Email Enron (Bi-LSTM)",
        ],
    )
    threshold = st.slider(
        "Ambang batas SPAM (threshold)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Probabilitas SPAM >= threshold akan diklasifikasikan sebagai SPAM.",
    )
    invert_enron = False
    if selected_model_mode == "Email Enron (Bi-LSTM)":
        invert_enron = st.checkbox(
            "Balikkan skor probabilitas (1 - skor mentah)",
            value=False,
            help="Aktifkan jika output mentah model Enron bernilai kecil untuk spam dan besar untuk ham.",
        )

    st.divider()
    st.markdown("**Status Environment**")
    st.write(f"Python: `{sys.version.split()[0]}`")
    st.write(f"TensorFlow: `{tf.__version__ if tf is not None else 'Tidak tersedia'}`")
    st.write(f"Keras: `{keras.__version__ if keras is not None else 'Tidak tersedia'}`")
    st.write(f"TF-Hub tersedia: `{'Ya' if HAS_TF_HUB else 'Tidak'}`")

if selected_model_mode == "SMS Spam (USE Transfer Learning)":
    contoh_pilihan = {
        "-- Pilih contoh cepat --": "",
        "Spam (EN - Hadiah & Link)": "CONGRATULATIONS! You won a free gift card. Claim now at bit.ly/win1000",
        "Ham (ID - Keperluan Kampus)": "Halo pak, besok bimbingan tugas akhir jam berapa ya di kampus?",
        "Spam-like (ID - Hadiah Pulsa)": "SELAMAT! Nomor anda terpilih mendapatkan hadiah pulsa 100rb, balas MAU sekarang.",
        "Ham (EN - Jadwal Harian)": "Hey, are we still meeting at the library around 2 PM today?",
    }
    input_label = "Masukkan teks SMS / pesan:"
    placeholder_text = "Ketik atau tempel isi pesan SMS di sini..."
else:
    contoh_pilihan = {
        "-- Pilih contoh cepat --": "",
        "Ham (EN - Jadwal Rapat Tim)": "Hi team, please review the attached meeting schedule for tomorrow morning.",
        "Spam (EN - Hadiah & Klaim)": "CONGRATULATIONS! You won a free cash prize, click here now to claim!",
        "Ham (EN - Koordinasi Proyek)": "Hi John, can you share the updated budget spreadsheet before 4 PM?",
        "Spam (EN - Promo / Penawaran)": "Limited offer! Get cheap pills and instant loans with zero credit check.",
    }
    input_label = "Masukkan teks email / pesan:"
    placeholder_text = "Ketik atau tempel isi email di sini..."

selected_example = st.selectbox("Contoh pesan uji coba:", list(contoh_pilihan.keys()))
default_text = (
    contoh_pilihan[selected_example]
    if selected_example != "-- Pilih contoh cepat --"
    else ""
)

pesan_text = st.text_area(
    input_label,
    value=default_text,
    height=130,
    placeholder=placeholder_text,
)

if st.button("Analisis Pesan", type="primary", use_container_width=True):
    if not pesan_text.strip():
        st.warning("Silakan masukkan isi pesan terlebih dahulu.")
    elif not TF_AVAILABLE:
        st.error(
            "Inferensi model tidak dapat dijalankan karena TensorFlow/Keras tidak tersedia di runtime ini."
        )
    else:
        try:
            with st.spinner("Memuat model dan menganalisis pesan..."):
                if selected_model_mode == "SMS Spam (USE Transfer Learning)":
                    model, model_label = load_sms_use_model()
                    prob = predict_spam_probability(model, pesan_text, invert_prob=False)
                else:
                    model, model_label = load_enron_bilstm_model()
                    prob = predict_spam_probability(model, pesan_text, invert_prob=invert_enron)

            is_spam = prob >= threshold
            label = "SPAM" if is_spam else "HAM (Normal)"

            st.divider()
            col1, col2 = st.columns(2)
            col1.metric("Hasil Klasifikasi", label)
            col2.metric("Probabilitas SPAM", f"{prob:.4f}")
            st.progress(float(np.clip(prob, 0.0, 1.0)))

            if is_spam:
                st.error(
                    f"Pesan terdeteksi sebagai **SPAM** "
                    f"(probabilitas **{prob:.2%}** ≥ ambang **{threshold:.0%}**)."
                )
            else:
                st.success(
                    f"Pesan terdeteksi sebagai **HAM / Normal** "
                    f"(probabilitas **{prob:.2%}** < ambang **{threshold:.0%}**)."
                )

            st.caption(f"Model aktif: {model_label}")
        except Exception as exc:
            st.error("Terjadi kendala saat memuat model atau melakukan prediksi.")
            st.code(str(exc), language="text")