# ⚽ BolaPedia RAG

Aplikasi chatbot edukatif berbasis **Retrieval-Augmented Generation (RAG)** yang menampilkan setiap langkah proses RAG secara transparan (Mulai dari *Preprocessing, Chunking, Embedding*, hingga *Generation*).

## 🛠️ Prasyarat
Sebelum menjalankan aplikasi ini, pastikan komputer Anda sudah terinstal **Python 3.8 atau lebih baru**.

## 🚀 Cara Menjalankan Aplikasi di Komputer Baru

Ikuti langkah-langkah di bawah ini secara berurutan di terminal (Command Prompt / PowerShell) Anda:

### 1. Clone Repository
Unduh project ini dari GitHub ke komputer Anda:
```bash
git clone https://github.com/UsernameAnda/rag-bolapedia.git
cd rag-bolapedia
```
*(Catatan: Ganti URL di atas dengan URL GitHub project yang sebenarnya)*

### 2. Buat dan Aktifkan Virtual Environment
Virtual Environment (`venv`) berfungsi agar instalasi *library* tidak mengganggu sistem komputer Anda.
```bash
# Membuat venv
python -m venv venv

# Mengaktifkan venv (Untuk Windows)
.\venv\Scripts\activate

# Mengaktifkan venv (Untuk Mac/Linux)
source venv/bin/activate
```
*(Ciri berhasil: Akan muncul tulisan `(venv)` di awal baris terminal Anda).*

### 3. Install Library yang Dibutuhkan
Unduh semua dependensi dan *library* yang tercatat di `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Siapkan File Rahasia (.env)
Aplikasi ini membutuhkan API Key dari OpenAI / OpenRouter agar bisa berpikir.
1. Copy file `.env.example` dan ubah namanya menjadi `.env`
2. Buka file `.env` tersebut dan masukkan API Key Anda di bagian yang disediakan.

### 5. Jalankan Aplikasi
Jalankan server antarmuka Streamlit dengan perintah berikut:
```bash
streamlit run app.py
```
Aplikasi akan otomatis terbuka di browser Anda. Selamat mencoba! 🎉
