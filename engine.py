"""
Mesin TransformerBot: chatbot tanya jawab materi Transformer berbasis RAG.

Alur (sama dengan program tugas "Sistem Tanya Jawab Dokumen Berbasis Transformer"):
  pertanyaan -> deteksi intent -> embedding (Transformer Encoder MiniLM)
  -> pencarian vektor FAISS (cosine) -> ambang relevansi / fallback
  -> generasi jawaban (Transformer Encoder-Decoder Flan-T5) atau mode retrieval.

Tugas Data Mining (Pak Agung) — Renxy Lichandy, NIM 261012000110
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

EMBED_MODEL = os.environ.get("EMBED_MODEL_ID", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
LLM_MODEL = os.environ.get("LLM_MODEL_ID", "google/flan-t5-base")
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100
AMBANG_DEFAULT = float(os.environ.get("AMBANG", "0.35"))

INTENT = [
    (r"^\s*(hai|halo|hello|hi|hey|selamat (pagi|siang|sore|malam)|assalamu)",
     "Halo! 👋 Saya **TransformerBot**, asisten belajar materi *Arsitektur Transformer & RAG*. "
     "Silakan tanya, misalnya: *Apa fungsi Query, Key, dan Value?*"),
    (r"(terima ?kasih|makasih|thanks|thank you|trims)",
     "Sama-sama! Semoga membantu belajar Transformer-nya. Ada pertanyaan lain?"),
    (r"(kamu siapa|siapa kamu|anda siapa|nama kamu|kamu itu apa)",
     "Saya **TransformerBot**, chatbot RAG untuk tugas Data Mining (Pak Agung) yang dibuat oleh "
     "**Renxy Lichandy** (NIM 261012000110). Saya mencari jawaban di materi memakai MiniLM + FAISS, "
     "lalu menyusunnya dengan Flan-T5."),
    (r"^\s*(bantuan|help|tolong bantu|cara pakai|bisa apa)\s*\??\s*$",
     "Saya bisa menjawab pertanyaan seputar: arsitektur Transformer (embedding, attention, encoder-decoder, "
     "varian model, optimasi), RAG (retrieval, reranking, generasi), vector database HNSW, fine-tuning retriever, "
     "dan proses Transformer menyusun jawaban. Ketik pertanyaan Anda atau klik contoh pertanyaan."),
]

PROMPT = (
    "Gunakan potongan konteks berikut untuk menjawab pertanyaan di akhir. "
    "Jika jawaban tidak ada di dalam konteks, katakan bahwa informasi tidak ditemukan di dokumen. "
    "Jangan mengarang jawaban. Jawab dalam Bahasa Indonesia.\n\n"
    "Konteks:\n{context}\n\nPertanyaan: {question}\nJawaban:"
)


@dataclass
class Jawaban:
    teks: str
    mode: str                      # intent | fallback | flan-t5-rag | retrieval
    skor: float = 0.0
    sumber: list = field(default_factory=list)   # [{kode, judul, skor, potongan}]
    waktu: float = 0.0
    prediksi: str = ""             # kode dokumen teratas / intent / fallback


def potong_dokumen(dokumen: list[dict]) -> list[dict]:
    """Chunking 500 karakter, overlap 100 (sama dengan program asli)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n\n", "\n", ".", " ", ""])
    chunks = []
    for d in dokumen:
        teks = f"{d['judul']}. {d['konten']}"
        for i, c in enumerate(splitter.split_text(teks)):
            chunks.append({"kode": d["kode"], "judul": d["judul"], "topik": d.get("topik", ""),
                           "sumber": d.get("sumber", ""), "kata_kunci": d.get("kata_kunci", ""),
                           "potongan": c, "ke": i})
    return chunks


class TransformerBot:
    def __init__(self, dokumen: list[dict], embedder=None, generator=None, ambang: float = AMBANG_DEFAULT):
        """embedder: objek dengan .encode(list[str], normalize_embeddings=True) -> np.ndarray
        generator: callable(prompt:str) -> str, atau None (hanya mode retrieval)."""
        import faiss
        self.dokumen = dokumen
        self.ambang = ambang
        self.embedder = embedder
        self.generator = generator
        self.chunks = potong_dokumen(dokumen)
        # Judul + kata kunci ikut di-embed agar istilah teknis mudah ditemukan
        teks_index = [f"{c['judul']}. {c['kata_kunci']}. {c['potongan']}" for c in self.chunks]
        vek = np.asarray(embedder.encode(teks_index, normalize_embeddings=True), dtype="float32")
        self.dim = vek.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)   # inner product pada vektor ternormalisasi = cosine
        self.index.add(vek)

    # ------------------------------------------------------------------ retrieval
    def cari(self, pertanyaan: str, k: int = 3) -> list[dict]:
        """Top-k DOKUMEN (skor = cosine tertinggi dari chunk-nya) beserta chunk terbaiknya."""
        q = np.asarray(self.embedder.encode([pertanyaan], normalize_embeddings=True), dtype="float32")
        n = min(len(self.chunks), max(10, k * 4))
        skor, idx = self.index.search(q, n)
        per_doc: dict[str, dict] = {}
        for s, i in zip(skor[0], idx[0]):
            c = self.chunks[int(i)]
            if c["kode"] not in per_doc:
                per_doc[c["kode"]] = {**c, "skor": float(s), "potongan_lain": []}
            elif len(per_doc[c["kode"]]["potongan_lain"]) < 1:
                per_doc[c["kode"]]["potongan_lain"].append(c["potongan"])
        hasil = sorted(per_doc.values(), key=lambda x: x["skor"], reverse=True)
        return hasil[:k]

    @staticmethod
    def deteksi_intent(teks: str):
        t = teks.lower().strip()
        for pola, balasan in INTENT:
            if re.search(pola, t):
                return balasan
        return None

    # ------------------------------------------------------------------ generasi
    def _susun_prompt(self, pertanyaan: str, relevan: list[dict], batas_token: int = 480, tokenizer=None) -> str:
        """Isi konteks sampai batas token Flan-T5 (512) agar pertanyaan tidak terpotong."""
        konteks = []
        for d in relevan:
            for bagian in [d["potongan"]] + d.get("potongan_lain", []):
                calon = "\n".join(konteks + [bagian])
                p = PROMPT.format(context=calon, question=pertanyaan)
                if tokenizer is not None and len(tokenizer(p).input_ids) > batas_token:
                    break
                konteks.append(bagian)
        if not konteks:
            konteks = [relevan[0]["potongan"][:900]]
        return PROMPT.format(context="\n".join(konteks), question=pertanyaan)

    def jawab(self, pertanyaan: str, mode: str = "flan-t5-rag", top_k: int = 3) -> Jawaban:
        t0 = time.time()
        intent = self.deteksi_intent(pertanyaan)
        if intent:
            return Jawaban(intent, "intent", 1.0, [], time.time() - t0, "intent")

        hasil = self.cari(pertanyaan, k=max(3, top_k))
        top = hasil[0]
        sumber = [{"kode": h["kode"], "judul": h["judul"], "skor": round(h["skor"], 4),
                   "potongan": h["potongan"], "asal": h["sumber"]} for h in hasil[:top_k]]

        if top["skor"] < self.ambang:
            saran = ", ".join(f"*{h['judul']}*" for h in hasil[:3])
            teks = ("Maaf, pertanyaan tersebut sepertinya **tidak dibahas dalam materi** Transformer yang saya pelajari "
                    f"(skor relevansi tertinggi {top['skor']:.2f} < ambang {self.ambang:.2f}).\n\n"
                    f"Topik terdekat yang bisa ditanyakan: {saran}.")
            return Jawaban(teks, "fallback", top["skor"], sumber, time.time() - t0, "fallback")

        relevan = [h for h in hasil[:top_k] if h["skor"] >= self.ambang]

        if mode == "flan-t5-rag" and self.generator is not None:
            try:
                tok = getattr(self.generator, "tokenizer", None)
                prompt = self._susun_prompt(pertanyaan, relevan, tokenizer=tok)
                keluaran = self.generator(prompt).strip()
                if keluaran:
                    teks = f"{keluaran}\n\n---\n📖 **Dari materi — {top['judul']}:** {top['potongan']}"
                    return Jawaban(teks, "flan-t5-rag", top["skor"], sumber, time.time() - t0, top["kode"])
            except Exception as e:  # gagal -> kembali ke mode retrieval
                self.error_terakhir = str(e)

        doc = next(d for d in self.dokumen if d["kode"] == top["kode"])
        teks = f"**{doc['judul']}**\n\n{doc['konten']}"
        return Jawaban(teks, "retrieval", top["skor"], sumber, time.time() - t0, top["kode"])

    # ------------------------------------------------------------------ evaluasi
    def evaluasi(self, data_uji: list[tuple[str, str]]) -> dict:
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        y_true, y_pred, baris, top1, top3, n_doc = [], [], [], 0, 0, 0
        for kalimat, label in data_uji:
            j = self.jawab(kalimat, mode="retrieval")
            y_true.append(label)
            y_pred.append(j.prediksi)
            baris.append({"kalimat": kalimat, "label": label, "prediksi": j.prediksi,
                          "skor": round(j.skor, 3), "hasil": "Benar" if label == j.prediksi else "Salah"})
            if label not in ("intent", "fallback"):
                n_doc += 1
                kode_top = [h["kode"] for h in self.cari(kalimat, k=3)]
                top1 += kode_top[0] == label
                top3 += label in kode_top
        label_urut = sorted(set(y_true) | set(y_pred))
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "report": classification_report(y_true, y_pred, labels=label_urut, output_dict=True, zero_division=0),
            "labels": label_urut,
            "confusion": confusion_matrix(y_true, y_pred, labels=label_urut).tolist(),
            "rows": baris,
            "top1": top1 / n_doc if n_doc else 0.0,
            "top3": top3 / n_doc if n_doc else 0.0,
            "n": len(data_uji),
            "ambang": self.ambang,
        }


# ---------------------------------------------------------------------- pemuat model
def muat_embedder(nama: str = EMBED_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(nama, device="cpu")


class GeneratorFlanT5:
    """Pembungkus Flan-T5 (Transformer Encoder-Decoder) untuk text2text generation."""

    def __init__(self, model_id: str = LLM_MODEL):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # bfloat16 di CPU menghemat memori (penting untuk Streamlit Community Cloud)
        dtype = torch.float32 if self.device == "cuda" else getattr(torch, os.environ.get("LLM_DTYPE", "bfloat16"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self._torch = torch

    def __call__(self, prompt: str, max_new_tokens: int = 200) -> str:
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with self._torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      num_beams=2, no_repeat_ngram_size=3)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)
