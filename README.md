# 📩 Deteksi Spam SMS & Email (NLP & Deep Learning)

Aplikasi web interaktif berbasis **Streamlit**, **TensorFlow**, dan **Keras** untuk mengklasifikasikan pesan SMS maupun email ke dalam kategori **SPAM** atau **HAM (Normal)** dengan dukungan pemilihan model (**SMS Spam - USE Transfer Learning** atau **Email Enron - Bi-LSTM**), pengaturan *threshold* probabilitas, serta contoh pesan uji coba.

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
Proyek ini membangun alur klasifikasi teks berbasis **Natural Language Processing (NLP)** dan **Deep Learning** pada dua skenario data:
1. **SMS Spam (USE Transfer Learning):** Memanfaatkan *pretrained embedding* dari **Universal Sentence Encoder (USE)** yang dipadukan dengan lapisan klasifikasi *dense*.
2. **Email Enron (Bi-LSTM):** Dilatih secara mandiri menggunakan dataset email Enron dengan arsitektur **Bidirectional LSTM (Bi-LSTM)** dan lapisan *text vectorization* / *embedding*.

**Fitur utama pada aplikasi (`app.py`):**
- **Pemilihan Model di Sidebar:** Beralih antara model **SMS Spam (USE Transfer Learning)** dan **Email Enron (Bi-LSTM)**.
- **Pengaturan Ambang Batas (*Threshold*):** *Slider* probabilitas SPAM (`0.10 – 0.90`, *default* `0.50`) untuk menyesuaikan sensitivitas klasifikasi.
- **Contoh Pesan Cepat & Input Teks Bebas:** Pilihan pesan uji coba (skenario SPAM dan HAM) serta kolom input teks manual.
- **Hasil Probabilitas & Status:** Menampilkan label **SPAM** atau **HAM (Normal)** beserta nilai probabilitas SPAM.

---

## 🧠 Arsitektur Model & Struktur Proyek
- **Model SMS (USE Transfer Learning):** Representasi vektor berdimensi 512 dari USE dilanjutkan lapisan klasifikasi *dense* (`Dense` + `Dropout` + `Dense(1, activation="sigmoid")`).
- **Model Email Enron (Bi-LSTM):** Pra-pemrosesan teks dan vektorisasi urutan kata diikuti lapisan **Bidirectional LSTM** dan lapisan klasifikasi biner (`sigmoid`).

### Struktur Folder Utama Repositori
```text
sms_spam_dl/
├── app.py                                                  # Aplikasi web Streamlit
├── requirements.txt                                        # Dependensi Python
├── runtime.txt                                             # Konfigurasi versi runtime Python
├── .gitignore                                              # Aturan file yang diabaikan/di-track Git
├── models/
│   ├── model_2_config.json                                 # Konfigurasi model eksperimen
│   ├── model_3_config.json                                 # Konfigurasi model USE Transfer Learning
│   ├── use_transfer_learning.weights.h5                    # Bobot model transfer learning
│   └── enron/
│       └── enron_model_2_bilstm.keras                      # Model Bi-LSTM dataset Enron
└── notebooks/
    ├── SMS_Spam_Detection_using_TensorFlow_in_Python.ipynb # Notebook eksperimen SMS Spam
    └── enron_spam_detection_tensorflow.ipynb               # Notebook eksperimen Email Enron (Bi-LSTM)