# 📩 Deteksi SMS Spam (NLP & Deep Learning)

Aplikasi web interaktif berbasis **Streamlit**, **TensorFlow**, dan **Keras** untuk mengklasifikasikan pesan singkat/SMS ke dalam kategori **SPAM** atau **HAM (Normal)** lengkap dengan pengaturan *threshold* probabilitas dan contoh pesan uji coba.

---

## 🌐 Tautan Demo & Repositori
- **Aplikasi Live (Streamlit Community Cloud):** https://agi-abdul-gani-qckajnv67mljureksw9les.streamlit.app
- **Repositori GitHub:** https://github.com/agiabdulgani/sms_spam_dl

---

## 👥 Kontribusi Tim
| No | Nama Lengkap | NIM | Kontribusi (%) |
| :-: | :--- | :---: | :---: |
| 1 | Agi Abdul Gani | 10223110 | 70% |
| 2 | Zenal Arifin | 10223059 | 10% |
| 3 | Eka Maulida | 10223053 | 10% |
| 4 | Eky Setiawan | 10223089 | 10% |
| **Total** | | | **100%** |

---

## 📌 Ringkasan Proyek
Proyek ini membangun alur klasifikasi teks berbasis **Natural Language Processing (NLP)** dan **Deep Learning** menggunakan arsitektur **Universal Sentence Encoder (USE Transfer Learning)** yang dipadukan dengan lapisan klasifikasi *dense*, lalu disajikan melalui antarmuka web Streamlit agar mudah diuji secara langsung.

**Fitur utama pada aplikasi (`app.py`):**
- **Pengaturan Ambang Batas (*Threshold*):** *Slider* probabilitas SPAM (`0.10 – 0.90`, *default* `0.50`) untuk menyesuaikan sensitivitas klasifikasi.
- **Contoh Pesan Cepat:** Pilihan pesan uji coba (bahasa Inggris maupun Indonesia untuk skenario SPAM dan HAM) serta input teks bebas.
- **Hasil Probabilitas & Status:** Menampilkan label **SPAM** atau **HAM (Normal)** beserta nilai probabilitas SPAM.

---

## 🧠 Arsitektur Model & Struktur Proyek
Pendekatan utama pada proyek ini memanfaatkan *transfer learning* dari **Universal Sentence Encoder (USE)** untuk mengubah teks menjadi representasi vektor berdimensi 512, dilanjutkan dengan lapisan klasifikasi *fully connected*:
- **Representasi Teks:** Embedding berdimensi 512 (USE Transfer Learning).
- **Lapisan Klasifikasi:** `Dense(64, activation="relu")` → `Dropout(0.3)` → `Dense(1, activation="sigmoid")`.

### Struktur Folder Utama Repositori
```text
sms_spam_dl/
├── app.py                                                  # Aplikasi web Streamlit
├── requirements.txt                                        # Dependensi Python
├── runtime.txt                                             # Konfigurasi versi runtime Python
├── models/
│   ├── model_2_config.json                                 # Konfigurasi model eksperimen
│   ├── model_3_config.json                                 # Konfigurasi model USE Transfer Learning
│   └── use_transfer_learning.weights.h5                    # Bobot model transfer learning
└── notebooks/
    └── SMS_Spam_Detection_using_TensorFlow_in_Python.ipynb # Notebook eksperimen & pelatihan