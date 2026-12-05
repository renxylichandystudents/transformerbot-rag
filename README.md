# 🤖 TransformerBot — Chatbot RAG Materi Transformer

Tugas Mata Kuliah **Data Mining** — Dosen: Dr. Ir. Agung Budi Susanto, M.M.  
Disusun oleh **Renxy Lichandy** (NIM 261012000110), Magister Teknik Informatika, Universitas Pamulang.

Chatbot tanya jawab materi *Arsitektur Transformer & Ekosistem AI Modern* berbasis
Retrieval-Augmented Generation:

- **Retriever**: Transformer Encoder `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi)
- **Vector database**: FAISS (cosine similarity)
- **Generator**: Transformer Encoder-Decoder `google/flan-t5-base`
- **Antarmuka**: Streamlit — Chatbot, Tanya Dokumen Sendiri, Materi, Evaluasi, Tentang

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Push repo ini ke GitHub.
2. share.streamlit.io → **Create app** → pilih repo, branch `main`, file `app.py`.
3. **Advanced settings → Python 3.12** → Deploy.
4. (Opsional) Jika aplikasi kehabisan memori, isi **Secrets**:
   ```toml
   LLM_MODEL_ID = "google/flan-t5-small"
   ```

## Struktur
```
app.py              # Antarmuka Streamlit
engine.py           # Chunking, embedding MiniLM, FAISS, intent, fallback, Flan-T5, evaluasi
knowledge_base.py   # 19 dokumen materi, contoh pertanyaan, 48 kalimat uji berlabel
materi/             # PDF materi sumber
TransformerBot_Colab.ipynb  # Notebook Google Colab
```
