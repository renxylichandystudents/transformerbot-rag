"""
TransformerBot — Chatbot Tanya Jawab Materi Transformer Berbasis RAG
(MiniLM + FAISS + Flan-T5) dengan Streamlit.

Tugas Mata Kuliah Data Mining — Dosen: Dr. Ir. Agung Budi Susanto, M.M.
Disusun oleh: Renxy Lichandy (NIM 261012000110)
Magister Teknik Informatika, Universitas Pamulang

Jalankan lokal:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import io
import os
import tempfile
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from engine import EMBED_MODEL, LLM_MODEL, AMBANG_DEFAULT, GeneratorFlanT5, TransformerBot, muat_embedder
from knowledge_base import CONTOH_PERTANYAAN, DATA_UJI, DOKUMEN

NAMA, NIM = "Renxy Lichandy", "261012000110"
MATKUL, DOSEN = "Data Mining", "Dr. Ir. Agung Budi Susanto, M.M."

# Secrets (Streamlit Cloud) boleh menimpa model, mis. LLM_MODEL_ID = "google/flan-t5-small" bila memori terbatas
try:
    for k in ("LLM_MODEL_ID", "EMBED_MODEL_ID", "LLM_DTYPE"):
        if k in st.secrets:
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

st.set_page_config(page_title="TransformerBot — RAG Materi Transformer", page_icon="🤖", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg,#1c1f33 0%,#2f4a8a 100%); color:#fff; padding:18px 24px;
       border-radius:14px; margin-bottom:14px;}
.hero h1 {color:#fff; font-size:1.75rem; margin:0 0 4px 0;}
.hero p {margin:0; color:#d7def2; font-size:0.95rem;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;
        margin-right:6px;}
.b-rag {background:#e3f1e8; color:#1f6b3f;} .b-ret {background:#e6ecfa; color:#2f4a8a;}
.b-fb {background:#fdecea; color:#a33;} .b-int {background:#f1efe6; color:#6b5d1f;}
</style>""", unsafe_allow_html=True)


# ====================================================================== MODEL (cache)
@st.cache_resource(show_spinner="Memuat Transformer Encoder (MiniLM) untuk embedding...")
def get_embedder():
    return muat_embedder(os.environ.get("EMBED_MODEL_ID", EMBED_MODEL))


@st.cache_resource(show_spinner="Memuat Transformer Encoder-Decoder (Flan-T5) untuk generasi jawaban...")
def get_generator():
    try:
        return GeneratorFlanT5(os.environ.get("LLM_MODEL_ID", LLM_MODEL))
    except Exception as e:  # tetap jalan dalam mode retrieval
        st.session_state["gen_error"] = str(e)
        return None


@st.cache_resource(show_spinner="Membangun indeks FAISS dari basis pengetahuan...")
def get_bot():
    return TransformerBot(DOKUMEN, embedder=get_embedder(), generator=get_generator(), ambang=AMBANG_DEFAULT)


bot = get_bot()

if "sid" not in st.session_state:
    st.session_state.sid = uuid.uuid4().hex[:8]
    st.session_state.chat = []
    st.session_state.log = []

# ====================================================================== SIDEBAR
with st.sidebar:
    st.markdown(f"### 🤖 TransformerBot\n**{NAMA}**  \nNIM {NIM}  \n{MATKUL} — {DOSEN}")
    st.divider()
    halaman = st.radio("Menu", ["💬 Chatbot", "📄 Tanya Dokumen Sendiri", "📚 Materi", "📊 Evaluasi", "ℹ️ Tentang"],
                       label_visibility="collapsed")
    st.divider()
    st.markdown("**Pengaturan jawaban**")
    mode_label = st.radio("Mode", ["Flan-T5 RAG (generatif)", "Retrieval saja"],
                          help="Flan-T5 menyusun jawaban dari konteks. Retrieval menampilkan isi dokumen paling relevan.")
    mode = "flan-t5-rag" if mode_label.startswith("Flan") else "retrieval"
    top_k = st.slider("Top-K konteks", 1, 5, 3, help="Jumlah dokumen paling relevan yang dibaca Flan-T5.")
    bot.ambang = st.slider("Ambang relevansi (cosine)", 0.10, 0.70, float(AMBANG_DEFAULT), 0.01,
                           help="Di bawah ambang, pertanyaan dianggap di luar materi (fallback).")
    st.divider()
    with st.expander("Status sistem", expanded=False):
        gen = bot.generator
        st.write(f"🧠 Embedding: `{EMBED_MODEL.split('/')[-1]}` ({bot.dim} dimensi)")
        st.write(f"✍️ Generator: `{gen.model_id.split('/')[-1]}` di **{gen.device.upper()}**" if gen
                 else "✍️ Generator: tidak aktif → mode retrieval")
        if st.session_state.get("gen_error"):
            st.caption(st.session_state["gen_error"][:300])
        st.write(f"📚 Basis pengetahuan: {len(bot.dokumen)} dokumen → {len(bot.chunks)} chunk FAISS")
        st.write(f"🆔 Sesi: `{st.session_state.sid}`")
    if st.button("🔄 Percakapan baru", width="stretch"):
        st.session_state.chat = []
        st.rerun()

BADGE = {"flan-t5-rag": ("b-rag", "Flan-T5 RAG"), "retrieval": ("b-ret", "Retrieval"),
         "fallback": ("b-fb", "Di luar materi"), "intent": ("b-int", "Percakapan")}


def tampil_jawaban(item, idx):
    kelas, label = BADGE.get(item["mode"], ("b-ret", item["mode"]))
    st.markdown(item["teks"])
    st.markdown(f"<span class='badge {kelas}'>{label}</span>"
                f"<span class='badge b-int'>skor {item['skor']:.2f}</span>"
                f"<span class='badge b-int'>{item['waktu']:.1f} dtk</span>", unsafe_allow_html=True)
    if item["sumber"]:
        with st.expander("Sumber & skor relevansi (konteks Transformer)"):
            for s in item["sumber"]:
                st.markdown(f"**{s['kode']} — {s['judul']}** · cosine `{s['skor']:.3f}`  \n"
                            f"<small>{s['asal']}</small>", unsafe_allow_html=True)
                st.caption(s["potongan"])
    c1, c2, _ = st.columns([1, 1, 10])
    if c1.button("👍", key=f"up{idx}"):
        st.session_state.log[item["log_id"]]["feedback"] = 1
        st.toast("Terima kasih atas penilaiannya!")
    if c2.button("👎", key=f"down{idx}"):
        st.session_state.log[item["log_id"]]["feedback"] = 0
        st.toast("Masukan dicatat.")


def proses(pertanyaan):
    st.session_state.chat.append({"role": "user", "teks": pertanyaan})
    with st.spinner("Mencari konteks relevan & menyusun jawaban..."):
        j = bot.jawab(pertanyaan, mode=mode, top_k=top_k)
    st.session_state.log.append({"waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                 "sesi": st.session_state.sid, "pertanyaan": pertanyaan, "mode": j.mode,
                                 "prediksi": j.prediksi, "skor": round(j.skor, 4), "detik": round(j.waktu, 2),
                                 "jawaban": j.teks, "feedback": None})
    st.session_state.chat.append({"role": "assistant", "teks": j.teks, "mode": j.mode, "skor": j.skor,
                                  "sumber": j.sumber, "waktu": j.waktu, "log_id": len(st.session_state.log) - 1})


# ====================================================================== HALAMAN: CHATBOT
if halaman == "💬 Chatbot":
    st.markdown(f"""<div class="hero"><h1>🤖 TransformerBot — Tanya Jawab Materi Transformer (RAG)</h1>
<p>Materi: <b>Arsitektur Transformer & Ekosistem AI Modern</b> · Transformer Encoder <i>MiniLM</i> + FAISS untuk
pencarian semantik, Transformer Encoder-Decoder <i>Flan-T5</i> untuk generasi jawaban.<br>
{NAMA} · NIM {NIM} · {MATKUL} — {DOSEN}</p></div>""", unsafe_allow_html=True)

    if not st.session_state.chat:
        st.markdown("**Coba contoh pertanyaan:**")
        cols = st.columns(3)
        for i, q in enumerate(CONTOH_PERTANYAAN):
            if cols[i % 3].button(q, key=f"ex{i}", width="stretch"):
                proses(q)
                st.rerun()

    for i, item in enumerate(st.session_state.chat):
        with st.chat_message(item["role"], avatar="🧑‍🎓" if item["role"] == "user" else "🤖"):
            if item["role"] == "user":
                st.markdown(item["teks"])
            else:
                tampil_jawaban(item, i)

    q = st.chat_input("Tanyakan sesuatu tentang Transformer, attention, RAG, HNSW...")
    if q:
        proses(q)
        st.rerun()

    if st.session_state.log:
        df = pd.DataFrame(st.session_state.log)
        st.download_button("⬇️ Unduh log percakapan (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"log_transformerbot_{st.session_state.sid}.csv", mime="text/csv")

# ====================================================================== HALAMAN: DOKUMEN SENDIRI
elif halaman == "📄 Tanya Dokumen Sendiri":
    st.header("📄 Tanya Jawab Dokumen Sendiri (program asli)")
    st.caption("Fitur dari program tugas: unggah PDF/DOCX/TXT → chunking 500/100 → embedding MiniLM → FAISS → Flan-T5.")
    files = st.file_uploader("Pilih file referensi (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True)
    if st.button("Proses & Latih Pengetahuan AI", type="primary"):
        if not files:
            st.error("Silakan unggah minimal satu dokumen terlebih dahulu.")
        else:
            from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
            docs = []
            with st.spinner("Membaca dokumen, membuat chunks, dan menghitung vektor embedding..."):
                for f in files:
                    ext = os.path.splitext(f.name)[1].lower()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                        tmp.write(f.getvalue())
                        path = tmp.name
                    try:
                        loader = {".pdf": PyPDFLoader, ".docx": Docx2txtLoader}.get(ext)
                        loader = loader(path) if loader else TextLoader(path, encoding="utf-8")
                        for i, d in enumerate(loader.load()):
                            if d.page_content.strip():
                                hal = d.metadata.get("page", i)
                                docs.append({"kode": f"{f.name} hal.{hal + 1}", "judul": f"{f.name} (hal. {hal + 1})",
                                             "konten": d.page_content, "sumber": f.name, "kata_kunci": ""})
                    finally:
                        os.remove(path)
                if docs:
                    st.session_state.user_bot = TransformerBot(docs, embedder=bot.embedder, generator=bot.generator,
                                                               ambang=0.0)
                    st.session_state.user_chat = []
            if docs:
                st.success(f"Berhasil memproses {len(st.session_state.user_bot.chunks)} potongan teks dari "
                           f"{len(files)} dokumen!")
            else:
                st.error("Tidak ada teks yang bisa diekstrak.")

    ub = st.session_state.get("user_bot")
    if ub:
        for item in st.session_state.user_chat:
            with st.chat_message(item["role"]):
                st.markdown(item["teks"])
                if item.get("sumber"):
                    with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                        for k, s in enumerate(item["sumber"], 1):
                            st.markdown(f"**Kutipan {k}** (Sumber: `{s['judul']}`, cosine {s['skor']:.3f}):")
                            st.caption(s["potongan"])
        uq = st.chat_input("Tanyakan sesuatu berdasarkan isi dokumen Anda...")
        if uq:
            with st.spinner("Mencari konteks relevan & menyusun jawaban..."):
                j = ub.jawab(uq, mode=mode, top_k=top_k)
            st.session_state.user_chat += [{"role": "user", "teks": uq},
                                           {"role": "assistant", "teks": j.teks, "sumber": j.sumber}]
            st.rerun()
    else:
        st.info("Unggah dokumen lalu klik **Proses & Latih Pengetahuan AI** untuk memulai.")

# ====================================================================== HALAMAN: MATERI
elif halaman == "📚 Materi":
    st.header("📚 Materi Basis Pengetahuan")
    st.caption(f"{len(DOKUMEN)} dokumen disusun dari materi kuliah: laporan *Arsitektur Algoritma Transformer*, "
               "*Penjelasan Proses Transformer Menjadi Jawaban AI*, dan slide *Transformer Architecture and Modern AI Systems*.")
    for nama_file, label in [("materi/Arsitektur_Algoritma_Transformer.pdf", "Arsitektur Algoritma Transformer (PDF)"),
                             ("materi/Penjelasan_Proses_Transformer_Menjadi_Jawaban_AI.pdf",
                              "Penjelasan Proses Transformer Menjadi Jawaban AI (PDF)")]:
        if os.path.exists(nama_file):
            with open(nama_file, "rb") as fh:
                st.download_button(f"⬇️ {label}", fh.read(), file_name=os.path.basename(nama_file))
    topik = list(dict.fromkeys(d["topik"] for d in DOKUMEN))
    for t in topik:
        st.subheader(t)
        for d in [x for x in DOKUMEN if x["topik"] == t]:
            with st.expander(f"{d['kode']} — {d['judul']}"):
                st.write(d["konten"])
                st.caption(f"Sumber: {d['sumber']}")

# ====================================================================== HALAMAN: EVALUASI
elif halaman == "📊 Evaluasi":
    st.header("📊 Evaluasi Akurasi Retrieval")
    st.caption(f"{len(DATA_UJI)} kalimat uji berlabel (2 per dokumen, 4 intent, 6 di luar materi) diproses dengan "
               f"fungsi jawab() yang sama (mode retrieval), lalu dibandingkan dengan label memakai sklearn.metrics. "
               f"Ambang saat ini: {bot.ambang:.2f}.")
    if st.button("▶️ Jalankan evaluasi", type="primary"):
        with st.spinner("Mengevaluasi..."):
            st.session_state.eval = bot.evaluasi(DATA_UJI)
    ev = st.session_state.get("eval")
    if ev:
        rep = ev["report"]
        c = st.columns(5)
        c[0].metric("Accuracy", f"{ev['accuracy'] * 100:.1f}%")
        c[1].metric("Macro F1", f"{rep['macro avg']['f1-score']:.2f}")
        c[2].metric("Weighted F1", f"{rep['weighted avg']['f1-score']:.2f}")
        c[3].metric("Top-1 dokumen", f"{ev['top1'] * 100:.0f}%")
        c[4].metric("Top-3 dokumen", f"{ev['top3'] * 100:.0f}%")
        st.caption(f"Ambang yang dipakai: {ev['ambang']:.2f}")

        st.subheader("Precision, recall, F1 per kelas")
        judul = {d["kode"]: d["judul"] for d in DOKUMEN} | {"intent": "Sapaan / percakapan ringan",
                                                             "fallback": "Di luar materi"}
        tabel = pd.DataFrame([{"Kelas": k, "Keterangan": judul.get(k, k), "Precision": v["precision"],
                               "Recall": v["recall"], "F1-score": v["f1-score"], "Jumlah uji": int(v["support"])}
                              for k, v in rep.items() if k in ev["labels"]])
        st.dataframe(tabel.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-score": "{:.2f}"}),
                     width="stretch", hide_index=True)

        st.subheader("Confusion matrix")
        import altair as alt
        cm = pd.DataFrame(ev["confusion"], index=ev["labels"], columns=ev["labels"])
        long = cm.reset_index().melt(id_vars="index", var_name="Prediksi", value_name="Jumlah").rename(
            columns={"index": "Label"})
        dasar = alt.Chart(long).encode(x=alt.X("Prediksi:N", sort=ev["labels"]),
                                       y=alt.Y("Label:N", sort=ev["labels"]))
        peta = dasar.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues")))
        angka = dasar.mark_text(fontSize=11).encode(text=alt.condition("datum.Jumlah > 0", "Jumlah:Q", alt.value("")),
                                                    color=alt.condition("datum.Jumlah > 1", alt.value("white"),
                                                                        alt.value("black")))
        st.altair_chart((peta + angka).properties(height=560), width="stretch")

        st.subheader("Hasil per kalimat uji")
        df = pd.DataFrame(ev["rows"])
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("⬇️ Unduh hasil evaluasi (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_evaluasi_transformerbot.csv", mime="text/csv")

# ====================================================================== HALAMAN: TENTANG
else:
    st.header("ℹ️ Tentang TransformerBot")
    st.markdown(f"""
**TransformerBot** adalah chatbot tanya jawab materi *Arsitektur Transformer & Ekosistem AI Modern* yang
mengembangkan program tugas **Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)**.

| Komponen | Implementasi |
|---|---|
| Basis pengetahuan | {len(DOKUMEN)} dokumen materi → chunk 500 karakter, overlap 100 ({len(bot.chunks)} chunk) |
| Retriever (Transformer Encoder) | `{EMBED_MODEL}` — vektor {bot.dim} dimensi |
| Vector database | FAISS `IndexFlatIP` pada vektor ternormalisasi (= cosine similarity) |
| Generator (Encoder-Decoder) | `{bot.generator.model_id if bot.generator else LLM_MODEL}` |
| Fallback | skor cosine tertinggi < ambang → tolak sopan + 3 saran topik |
| Antarmuka | Streamlit (Chatbot, Dokumen Sendiri, Materi, Evaluasi, Tentang) |

Disusun oleh **{NAMA}** (NIM {NIM}) — Magister Teknik Informatika, Universitas Pamulang.
Mata kuliah {MATKUL}, dosen pengampu {DOSEN}
""")
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef1f7", color="#2f4a8a",
 fontname="Helvetica"]; edge [color="#1c1f33"];
 Q [label="Pertanyaan\\npengguna", fillcolor="#ffffff"];
 I [label="Deteksi intent\\n(regex)"];
 E [label="Embedding\\nMiniLM-L12\\n(384 dim)", fillcolor="#e3f1e8"];
 F [label="FAISS\\ncosine Top-K"];
 T [label="Skor ≥ ambang?", shape=diamond, fillcolor="#fff6e0"];
 G [label="Flan-T5\\n(Encoder-Decoder)", fillcolor="#e3f1e8"];
 R [label="Mode retrieval\\n(isi dokumen)"];
 B [label="Fallback +\\n3 saran topik", fillcolor="#fdecea"];
 A [label="Jawaban +\\nsumber & skor", fillcolor="#ffffff"];
 KB [label="Basis pengetahuan\\n19 dokumen → chunk", shape=cylinder, fillcolor="#e6ecfa"];
 Q->I; I->A [label="sapaan"]; I->E; KB->F [style=dashed]; E->F; F->T; T->G [label="ya"]; T->B [label="tidak"];
 G->A; G->R [label="gagal", style=dashed]; R->A; B->A;
}""")
