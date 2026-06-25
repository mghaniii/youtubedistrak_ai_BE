from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from fastapi.middleware.cors import CORSMiddleware

# 1. BOOTSTRAPPING SERVER
# (Sama seperti inisialisasi app di Express.js atau Laravel)
app = FastAPI(title="YouTube AI Filter API")

# 2. TAMBALAN CORS (Wajib untuk Ekstensi Chrome!)
# Karena Ekstensi Chrome berjalan di domain khusus (chrome-extension://),
# browser akan memblokir request ke localhost jika CORS tidak diizinkan.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Di tahap produksi, ini harus diperketat
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. LOAD MODEL KE MEMORI GLOBAL (Hanya dieksekusi 1x saat server start)
print("=== SEDANG MEMUAT OTAK AI KE RAM ===")
model = joblib.load('model_youtube1.pkl')
vectorizer = joblib.load('vectorizer_youtube1.pkl')
print("=== OTAK AI SIAP DIGUNAKAN ===")


# 4. REQUEST VALIDATION (Menggunakan Pydantic)
# Seperti membuat DTO (Data Transfer Object) atau Form Request Validation
class VideoInput(BaseModel):
    title: str


# 5. ENDPOINT ROUTING
@app.post("/predict")
def prediksi_video(video: VideoInput):
    # First Principles: Mengubah teks request menjadi matriks, lalu hitung peluang
    teks_mentah = video.title
    
    # 1. Ubah teks baru menjadi koordinat angka (Gunakan vectorizer hasil training)
    teks_vektor = vectorizer.transform([teks_mentah])
    
    # 2. Lakukan prediksi matematika (Menghasilkan angka 0 atau 1)
    hasil_prediksi = model.predict(teks_vektor)[0]
    
    # 3. Hitung seberapa yakin AI dengan tebakannya (Probability Score)
    probabilitas = model.predict_proba(teks_vektor)[0]
    tingkat_keyakinan = float(max(probabilitas))
    
    # 4. Kembalikan respons JSON yang bersih untuk dikonsumsi Frontend JavaScript
    return {
        "status": "success",
        "title": teks_mentah,
        "is_productive": bool(hasil_prediksi == 1),
        "confidence": round(tingkat_keyakinan, 4)
    }