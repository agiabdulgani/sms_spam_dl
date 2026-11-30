from pathlib import Path
import hashlib
import json
import numpy as np
import streamlit as st
import tensorflow as tf
import keras

try:
    import tensorflow_hub as hub
    HAS_TF_HUB = True
except Exception:
    hub = None
    HAS_TF_HUB = False

st.set_page_config(
    page_title="SMS Spam Detection (NLP & Deep Learning)",
    page_icon="📩",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def _text_to_hashed_embedding_batch(texts: list[str], dim: int = 512) -> np.ndarray:
    """Fallback embedding 512-dimensi berbasis word + char n-gram hashing jika TF-Hub tidak tersedia."""
    batch = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, raw_text in enumerate(texts):
        s = (raw_text or "").lower().strip()
        if not s:
            continue
        tokens = s.split()
        features = list(tokens)
        # Tambahkan bigram kata & character n-gram (3-5)
        features.extend(f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1))
        cleaned = "".join(ch for ch in s if not ch.isspace())
        for n in (3, 4, 5):
            if len(cleaned) >= n:
                features.extend(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            batch[row_idx, idx] += sign

        norm = np.linalg.norm(batch[row_idx])
        if norm > 0:
            batch[row_idx] /= norm
    return batch


def _build_classifier_head(weights_path: Path | None) -> keras.Model:
    emb_input = keras.Input(shape=(512,), dtype="float32", name="embedding_input")
    x = keras.layers.Dense(64, activation="relu")(emb_input)
    x = keras.layers.Dropout(0.3)(x)
    output = keras.layers.Dense(1, activation="sigmoid", name="spam_prob")(x)
    head = keras.Model(inputs=emb_input, outputs=output, name="spam_classifier_head")
    if weights_path is not None and weights_path.exists():
        try:
            head.load_weights(weights_path, skip_mismatch=True)
        except Exception:
            pass
    return head


def build_use_model_from_config(config_path: Path, weights_path: Path):
    """Membangun model USE Transfer Learning jika TF-Hub aktif; jika tidak, pakai fallback embedding + head."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if HAS_TF_HUB and hub is not None:
        try:
            use_handle = "https://tfhub.dev/google/universal-sentence-encoder/4"
            for layer in cfg.get("layers", []):
                layer_cfg = layer.get("config", {})
                if isinstance(layer_cfg, dict) and "handle" in layer_cfg:
                    use_handle = layer_cfg["handle"]
                    break

            use_layer = hub.KerasLayer(
                use_handle,
                trainable=False,
                name="universal_sentence_encoder",
            )

            text_input = keras.Input(shape=(), dtype="string", name="text_input")

            def encode_text(x):
                x_str = tf.cast(x, tf.string)
                return use_layer(x_str)

            embedding_layer = keras.layers.Lambda(
                encode_text,
                output_shape=(512,),
                name="use_embedding",
            )(text_input)

            x = keras.layers.Dense(64, activation="relu")(embedding_layer)
            x = keras.layers.Dropout(0.3)(x)
            output = keras.layers.Dense(1, activation="sigmoid", name="spam_prob")(x)

            model = keras.Model(inputs=text_input, outputs=output, name="use_spam_detector")
            model.load_weights(weights_path, skip_mismatch=True)
            return model, "USE Transfer Learning"
        except Exception:
            pass

    head = _build_classifier_head(weights_path)
    return head, "Fallback Embedding (512-d) + Dense Classifier"


@st.cache_resource
def load_spam_model():
    use_weights = MODELS_DIR / "use_transfer_learning.weights.h5"
    use_config = MODELS_DIR / "model_3_config.json"

    if use_weights.exists() and use_config.exists():
        return build_use_model_from_config(use_config, use_weights)

    keras_full = MODELS_DIR / "use_transfer_learning_model.keras"
    if keras_full.exists() and HAS_TF_HUB and hub is not None:
        try:
            m = keras.models.load_model(
                keras_full, custom_objects={"KerasLayer": hub.KerasLayer}
            )
            return m, "USE Transfer Learning (.keras)"
        except Exception:
            pass

    if use_weights.exists():
        return _build_classifier_head(use_weights), "Fallback Embedding (512-d) + Dense Classifier"

    raise FileNotFoundError(
        f"File bobot/model tidak ditemukan di {MODELS_DIR}. Pastikan file hasil penyimpanan sudah ada."
    )


def predict_spam_probability(model, model_label: str, text: str) -> float:
    cleaned_text = text.strip()
    if "Fallback Embedding" in model_label:
        emb = _text_to_hashed_embedding_batch([cleaned_text], dim=512)
        return float(model.predict(emb, verbose=0).ravel()[0])
    arr = np.asarray([cleaned_text], dtype=object)
    return float(model.predict(arr, verbose=0).ravel()[0])


st.title("📩 Deteksi SMS Spam (NLP & Deep Learning)")
st.write(
    "Aplikasi klasifikasi pesan **SPAM** vs **HAM** (pesan normal) berbasis "
    "**Universal Sentence Encoder (USE Transfer Learning)**."
)

threshold = st.slider(
    "Ambang batas probabilitas SPAM (threshold)",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
)

contoh_pilihan = {
    "-- Pilih contoh SMS cepat --": "",
    "Spam (EN - Hadiah & Link)": "CONGRATULATIONS! You won a free  gift card. Claim now at bit.ly/win1000",
    "Ham (ID - Keperluan Kampus)": "Halo pak, besok bimbingan tugas akhir jam berapa ya di kampus?",
    "Spam-like (ID - Hadiah Pulsa)": "SELAMAT! Nomor anda terpilih mendapatkan hadiah pulsa 100rb, balas MAU sekarang.",
    "Ham (EN - Jadwal Harian)": "Hey, are we still meeting at the library around 2 PM today?",
}

selected_example = st.selectbox("Contoh pesan uji coba:", list(contoh_pilihan.keys()))
default_text = contoh_pilihan[selected_example] if selected_example != "-- Pilih contoh SMS cepat --" else ""

sms_text = st.text_area(
    "Masukkan teks SMS / pesan:",
    value=default_text,
    height=120,
    placeholder="Ketik atau tempel isi pesan SMS di sini...",
)

if st.button("Analisis Pesan", type="primary"):
    if not sms_text.strip():
        st.warning("Silakan masukkan isi pesan terlebih dahulu.")
    else:
        with st.spinner("Memproses dan memprediksi pesan..."):
            model, model_label = load_spam_model()
            prob = predict_spam_probability(model, model_label, sms_text)

        is_spam = prob >= threshold
        label = "SPAM" if is_spam else "HAM (Normal)"

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("Hasil Klasifikasi", label)
        col2.metric("Probabilitas SPAM", f"{prob:.4f}")

        if is_spam:
            st.error(f"Pesan terdeteksi sebagai **SPAM** (probabilitas {prob:.2%} >= ambang {threshold:.0%}).")
        else:
            st.success(f"Pesan terdeteksi sebagai **HAM / Normal** (probabilitas {prob:.2%} < ambang {threshold:.0%}).")

        st.caption(f"Model aktif: {model_label}")
