import google.generativeai as genai
import pandas as pd
import time
import os
import json
from dotenv import load_dotenv

# 1. AMBIL KUNCI API
load_dotenv()
kunci_rahasia = os.getenv("GEMINI_API_KEY")
if not kunci_rahasia:
    raise ValueError("API Key tidak ditemukan di file .env!")

genai.configure(api_key=kunci_rahasia)
model = genai.GenerativeModel('gemini-3.5-flash')

# 2. BACA DATA CSV
print("Membaca data riwayat YouTube...")
try:
    df_mentah = pd.read_csv("youtube_history_bersih.csv")
    df_mentah = df_mentah.dropna(subset=['title']).drop_duplicates(subset=['title'])
    
    # Ambil 900 sampel acak (Aman untuk jatah harian)
    df_sampel = df_mentah.sample(n=900, random_state=42)
    daftar_judul = df_sampel['title'].tolist()
    print(f"Total target: {len(daftar_judul)} judul.\n")
except Exception as e:
    print(f"Gagal membaca CSV: {e}")
    exit()

hasil_labeling = []
UKURAN_BATCH = 50  # 50 judul sekaligus
index = 0

print("Memulai pelabelan anti-blokir. Mohon tunggu...")

while index < len(daftar_judul):
    batch_judul = daftar_judul[index : index + UKURAN_BATCH]
    
    teks_judul_massal = ""
    for nomor, jdl in enumerate(batch_judul):
        teks_judul_massal += f"{nomor}. {jdl}\n"
        
    prompt = f"""
    Evaluasi daftar judul video YouTube berikut ini satu per satu secara berurutan.
    Berikan penilaian apakah video tersebut PRODUKTIF (edukasi, programming, tutorial, sains) atau DISTRAKSI (vlog, gosip, komedi, gaming murni).
    
    Daftar Judul:
    {teks_judul_massal}
    
    Wajib kembalikan jawaban HANYA dalam bentuk format JSON Array berisi angka 1 (Produktif) atau 0 (Distraksi) sesuai urutan judul di atas.
    Jangan berikan teks penjelasan apapun di luar format JSON.
    Contoh output yang benar: [1, 0, 1, 1, 0]
    """
    
    perlu_jeda_normal = True # Indikator pengunci rem
    
    try:
        print(f"\n[KIRIM] Memproses baris {index} sampai {index + len(batch_judul)}...")
        response = model.generate_content(prompt)
        respon_teks = response.text.strip()
        
        if respon_teks.startswith("```"):
            respon_teks = respon_teks.replace("```json", "").replace("```", "").strip()
            
        daftar_angka_hasil = json.loads(respon_teks)
        
        if len(daftar_angka_hasil) == len(batch_judul):
            for jdl, lbl in zip(batch_judul, daftar_angka_hasil):
                hasil_labeling.append({"title": jdl, "label": int(lbl)})
            print(f"[SUKSES] Batch baris {index} berhasil diamankan.")
            index += UKURAN_BATCH # Maju ke batch selanjutnya jika sukses
        else:
            print("[GAGAL] Jawaban AI tidak sinkron. Mengulangi batch ini...")
            
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "quota" in error_msg.lower():
            print("\n[🚨 POLISI GOOGLE] Kena blokir kuota (429)!")
            print("Tidur paksa 70 detik untuk memulihkan RPM...")
            time.sleep(70)
            perlu_jeda_normal = False # Skip jeda normal karena sudah tidur lama
            print("Mencoba kembali batch yang gagal tadi...\n")
        else:
            print(f"[ERROR LAIN] {e}. Melewati batch ini untuk keamanan.")
            index += UKURAN_BATCH # Skip batch ini jika errornya permanen (bukan kuota)
            
    # ========================================================
    # PROTEKSI UTAMA: APA PUN YANG TERJADI, WAJIB JEDA 35 DETIK
    # ========================================================
    if perlu_jeda_normal and index < len(daftar_judul):
        print("-> Menjaga RPM agar tetap di bawah limit. Istirahat 35 detik...")
        time.sleep(35)

# 4. SIMPAN DATASET
if hasil_labeling:
    df_bersih = pd.DataFrame(hasil_labeling)
    df_bersih.to_csv("dataset_bersih_gemini.csv", index=False)
    print(f"\n🎉 SELESAI! {len(hasil_labeling)} data sukses disimpan di 'dataset_bersih_gemini.csv'")