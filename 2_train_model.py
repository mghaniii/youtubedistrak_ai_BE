import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

def train_model():
    # 1. LOAD DATA
    print("Membaca dataset...")
    df = pd.read_csv('dataset_bersih_gemini.csv')
    
  
    X = df['title']
    y = df['label']

    # 2. VEKTORISASI (Mengubah teks menjadi angka matematika)
    print("Memproses vektorisasi teks...")
    vectorizer = TfidfVectorizer(stop_words=None, max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    # 3. SPLIT DATA (Untuk menguji akurasi model)
    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

    # 4. TRAINING (Model Logistic Regression)
    print("Melatih model...")
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # 5. CEK AKURASI
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"==========================================")
    print(f"Akurasi Model: {accuracy * 100:.2f}%")
    print(f"==========================================")

    # 6. SIMPAN MODEL (Dua file ini adalah 'otak' AI Anda)
    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print("SUKSES! File 'model.pkl' dan 'vectorizer.pkl' siap digunakan.")

if __name__ == "__main__":
    train_model()