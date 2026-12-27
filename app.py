import json
import os
from pathlib import Path

import keras
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ==============================================================================
# Konfigurasi Halaman
# ==============================================================================
st.set_page_config(
    page_title="Dog Breed Classifier (MobileNetV2 + LoRA)",
    page_icon="🐶",
    layout="wide",
)

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / "models"
BASE_MODEL_PATH = MODELS_DIR / "base-mobilenetv2.keras"
ADAPTER_PATH = MODELS_DIR / "lora-head-adapter.npz"
BREEDS_PATH = APP_DIR / "unique_breeds.json"
IMG_SIZE = 224


# ==============================================================================
# Custom Layer LoRA (Low-Rank Adaptation)
# ==============================================================================
@keras.saving.register_keras_serializable(package="LoRA")
class LoRAAdapter(tf.keras.layers.Layer):
    """Low-Rank Adaptation (LoRA) residual adapter."""

    def __init__(self, rank=16, alpha=32.0, dropout_rate=0.15, **kwargs):
        super().__init__(**kwargs)
        self.rank = rank
        self.alpha = alpha
        self.dropout_rate = dropout_rate
        self.scaling = alpha / float(rank)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

    def build(self, input_shape):
        dim = int(input_shape[-1])
        self.lora_A = self.add_weight(
            name="lora_A",
            shape=(dim, self.rank),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        self.lora_B = self.add_weight(
            name="lora_B",
            shape=(self.rank, dim),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        x = self.dropout(inputs, training=training)
        delta = keras.ops.matmul(keras.ops.matmul(x, self.lora_A), self.lora_B)
        return inputs + delta * self.scaling

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "rank": self.rank,
                "alpha": self.alpha,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config


# ==============================================================================
# Load 2 File Model (Base .keras + LoRA & Head .npz) + Daftar 120 Ras
# ==============================================================================
@st.cache_resource(show_spinner="Memuat Base Model & LoRA Adapter...")
def load_modular_model():
    if not BASE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Base model tidak ditemukan: {BASE_MODEL_PATH}")
    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(f"LoRA adapter tidak ditemukan: {ADAPTER_PATH}")
    if not BREEDS_PATH.exists():
        raise FileNotFoundError(f"Daftar ras tidak ditemukan: {BREEDS_PATH}")

    # 1. Load File 1: Base Model (MobileNetV2 frozen)
    loaded_base = tf.keras.models.load_model(str(BASE_MODEL_PATH), compile=False)
    loaded_base.trainable = False

    # 2. Load File 2: Bobot & metadata LoRA + Output Head
    adapter_data = np.load(str(ADAPTER_PATH))
    lora_rank = int(adapter_data["lora_rank"])
    lora_alpha = float(adapter_data["lora_alpha"])
    num_classes = int(adapter_data["num_classes"])

    # 3. Rakit ulang model modular
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="rescale_to_mobilenet")(inputs)
    x = loaded_base(x, training=False)
    x = tf.keras.layers.SpatialDropout2D(0.2, name="spatial_dropout")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = LoRAAdapter(rank=lora_rank, alpha=lora_alpha, dropout_rate=0.15, name="lora_adapter")(x)
    x = tf.keras.layers.Dropout(0.4, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="output_layer")(x)

    model = tf.keras.Model(inputs, outputs, name="MobileNetV2_LoRA_v4")

    # 4. Pasang bobot dari File 2
    model.get_layer("lora_adapter").set_weights(
        [adapter_data["lora_A"], adapter_data["lora_B"]]
    )
    model.get_layer("output_layer").set_weights(
        [adapter_data["head_kernel"], adapter_data["head_bias"]]
    )

    with open(BREEDS_PATH, "r", encoding="utf-8") as f:
        breeds = json.load(f)

    meta = {
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "num_classes": num_classes,
        "base_size_mb": os.path.getsize(BASE_MODEL_PATH) / (1024 * 1024),
        "adapter_size_kb": os.path.getsize(ADAPTER_PATH) / 1024,
        "lora_only_kb": (
            adapter_data["lora_A"].nbytes + adapter_data["lora_B"].nbytes
        ) / 1024,
    }
    return model, breeds, meta


def format_breed_name(raw_name: str) -> str:
    return raw_name.replace("_", " ").replace("-", " ").title()


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ==============================================================================
# Antarmuka Utama Streamlit
# ==============================================================================
st.title("🐶 Dog Breed Classifier")
st.caption(
    "Klasifikasi 120 Ras Anjing menggunakan **MobileNetV2 + LoRA (Low-Rank Adaptation)** "
    "dengan arsitektur modular **2 file terpisah** (Base Model `.keras` + LoRA Adapter `.npz`)."
)

try:
    model, unique_breeds, meta = load_modular_model()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

# Sidebar: Informasi Model & Pengaturan
with st.sidebar:
    st.header("⚙️ Pengaturan & Info Model")
    confidence_threshold = st.slider(
        "Confidence Threshold (%)",
        min_value=10,
        max_value=95,
        value=50,
        step=5,
        help="Jika keyakinan prediksi di bawah nilai ini, aplikasi akan menampilkan peringatan.",
    )

    st.divider()
    st.subheader("📦 Arsitektur 2 File Terpisah")
    st.markdown(
        f"""
        - **File 1 (Base `.keras`):** `{meta['base_size_mb']:.2f} MB` *(MobileNetV2 frozen)*
        - **File 2 (LoRA + Head `.npz`):** `{meta['adapter_size_kb']:.1f} KB` *(LoRA murni: `{meta['lora_only_kb']:.1f} KB`)*
        - **LoRA Config:** `rank = {meta['lora_rank']}`, `alpha = {meta['lora_alpha']:.0f}`
        - **Jumlah Kelas:** `{meta['num_classes']} ras anjing`
        """
    )

    st.divider()
    st.subheader("📊 Performa Model 4 (Validation)")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Val Accuracy", "81.96%")
    col_m2.metric("Val Loss", "0.5769")
    st.metric("ROC-AUC (Micro OvR)", "0.9982")

# Input Gambar (Upload / Kamera)
tab_upload, tab_camera = st.tabs(["📁 Upload Foto", "📷 Ambil dari Kamera"])

image_file = None
with tab_upload:
    uploaded = st.file_uploader(
        "Pilih foto anjing (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if uploaded is not None:
        image_file = uploaded

with tab_camera:
    captured = st.camera_input("Ambil foto anjing dengan kamera")
    if captured is not None:
        image_file = captured

if image_file is None:
    st.info("Unggah foto anjing atau ambil gambar dari kamera untuk memulai prediksi.")
else:
    pil_img = Image.open(image_file)
    col_img, col_res = st.columns([1, 1.2], gap="large")

    with col_img:
        st.image(pil_img, caption="Foto Input", use_container_width=True)

    with col_res:
        with st.spinner("Menganalisis ras anjing..."):
            input_tensor = preprocess_image(pil_img)
            probs = model.predict(input_tensor, verbose=0)[0]

        top5_idx = np.argsort(probs)[::-1][:5]
        best_idx = int(top5_idx[0])
        best_breed = format_breed_name(unique_breeds[best_idx])
        best_conf = float(probs[best_idx]) * 100.0

        st.subheader("🎯 Hasil Prediksi")
        if best_conf >= confidence_threshold:
            st.success(f"**{best_breed}** — Keyakinan **{best_conf:.2f}%**")
        else:
            st.warning(
                f"Prediksi teratas: **{best_breed}** (**{best_conf:.2f}%**). "
                f"Keyakinan di bawah threshold ({confidence_threshold}%): "
                "foto mungkin buram, bukan anjing, atau di luar 120 ras terdaftar."
            )

        st.markdown("#### Top-5 Probabilitas Ras")
        for rank_num, idx in enumerate(top5_idx, start=1):
            breed_label = format_breed_name(unique_breeds[int(idx)])
            prob_val = float(probs[int(idx)])
            st.write(f"**{rank_num}. {breed_label}** — `{prob_val * 100:.2f}%`")
            st.progress(min(max(prob_val, 0.0), 1.0))
