"""
Basis pengetahuan TransformerBot.
Disusun dari materi kuliah Data Mining (Pak Agung):
  1) "Arsitektur Algoritma Transformer" (laporan teknis + kompendium RAG/HNSW)
  2) "Penjelasan Proses Transformer Menjadi Jawaban AI"
  3) Slide "Transformer Architecture and Modern AI Systems"
Setiap dokumen diberi kode unik (TR-xx) yang juga dipakai sebagai label evaluasi.
"""

DOKUMEN = [
    {
        "kode": "TR-00", "topik": "Gambaran Umum",
        "judul": "Apa itu Transformer",
        "kata_kunci": "pengertian definisi transformer attention is all you need vaswani 2017 arsitektur jaringan saraf fondasi llm gpt gemini claude",
        "konten": (
            "Transformer adalah arsitektur jaringan saraf tiruan yang diperkenalkan oleh Vaswani dan rekan pada tahun 2017 "
            "melalui makalah 'Attention Is All You Need'. Transformer menggantikan pemrosesan berurutan pada RNN/LSTM dengan "
            "mekanisme Self-Attention yang berjalan paralel sepenuhnya. Arsitektur ini menjadi fondasi hampir seluruh sistem AI "
            "modern, termasuk Large Language Models (GPT, Gemini, Claude), Vision Transformer (ViT), dan model multimodal "
            "yang memproses teks, gambar, audio, dan video."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Ringkasan Eksekutif",
    },
    {
        "kode": "TR-01", "topik": "Latar Belakang",
        "judul": "Keterbatasan RNN dan LSTM",
        "kata_kunci": "rnn lstm gru masalah kelemahan sequential bottleneck berurutan vanishing gradient ketergantungan jarak jauh long range dependency sebelum transformer",
        "konten": (
            "Sebelum 2017, data sekuensial diproses dengan RNN, LSTM, dan GRU. Arsitektur ini punya dua keterbatasan. "
            "Pertama, hambatan pemrosesan berurutan (sequential bottleneck): token diproses satu per satu dari kiri ke kanan "
            "dan hidden state langkah ke-t bergantung pada langkah ke-(t-1), sehingga komputasi sulit diparalelkan di GPU/TPU "
            "dan pelatihan menjadi lambat. Kedua, degradasi ketergantungan jarak jauh (long-range dependency): informasi dari "
            "kata awal melemah atau hilang (vanishing gradient) sehingga model sulit menghubungkan subjek di awal paragraf "
            "dengan kata ganti di akhir paragraf. Transformer mengatasinya dengan menghapus rekurensi dan konvolusi, lalu "
            "memakai attention sehingga setiap token dapat berinteraksi langsung dengan semua token lain secara paralel."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 1",
    },
    {
        "kode": "TR-02", "topik": "Komponen Inti",
        "judul": "Input Embedding dan Positional Encoding",
        "kata_kunci": "embedding vektor token d_model positional encoding posisi urutan sinus kosinus rope rotary position embedding tokenisasi",
        "konten": (
            "Input Embedding memetakan setiap token (kata atau sub-kata hasil tokenisasi) menjadi vektor numerik berdimensi "
            "tinggi (d_model, umumnya 512 hingga 4096) yang merepresentasikan makna semantik. Karena Transformer memproses "
            "semua token sekaligus, model secara alami tidak membedakan urutan kata ('Kucing mengejar tikus' sama dengan "
            "'Tikus mengejar kucing'). Karena itu informasi posisi disuntikkan melalui Positional Encoding: fungsi gelombang "
            "sinus dan kosinus pada Transformer klasik, atau Rotary Position Embedding (RoPE) pada model modern."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 2.1",
    },
    {
        "kode": "TR-03", "topik": "Komponen Inti",
        "judul": "Scaled Dot-Product Attention (Query, Key, Value)",
        "kata_kunci": "self attention query key value q k v rumus softmax akar d_k scaling dot product bobot perhatian mesin inti",
        "konten": (
            "Scaled Dot-Product Attention menghitung seberapa besar perhatian sebuah token terhadap token lain. Setiap vektor "
            "input diproyeksikan menjadi Query (Q, informasi yang sedang dicari), Key (K, identitas informasi yang ditawarkan "
            "untuk dicocokkan), dan Value (V, isi informasi yang diambil bila Query dan Key cocok). Rumusnya: "
            "Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V. Dot product Q·K^T mengukur kemiripan, pembagian √d_k menjaga "
            "varians tetap stabil agar softmax tidak masuk area gradien kecil, softmax mengubah skor menjadi probabilitas "
            "0–1 dengan total 1, dan perkalian dengan V menghasilkan representasi kontekstual baru."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 2.2",
    },
    {
        "kode": "TR-04", "topik": "Komponen Inti",
        "judul": "Multi-Head Attention",
        "kata_kunci": "multi head attention heads kepala paralel sub ruang spesialisasi coreference subjek predikat concatenate",
        "konten": (
            "Multi-Head Attention menjalankan attention beberapa kali secara paralel pada sub-ruang representasi berbeda yang "
            "disebut heads (umumnya 8 hingga 128). Setiap head dapat berspesialisasi: satu head mempelajari hubungan "
            "subjek-predikat, head lain melacak rujukan kata ganti (coreference), dan head lainnya menangkap struktur tanda "
            "baca atau nuansa semantik khusus. Output semua head digabungkan (concatenated) lalu diproyeksikan melalui "
            "matriks linear akhir."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 2.3",
    },
    {
        "kode": "TR-05", "topik": "Komponen Inti",
        "judul": "Add & Norm dan Feed-Forward Network",
        "kata_kunci": "residual connection add norm layer normalization feed forward network ffn relu gelu swiglu stabil gradien",
        "konten": (
            "Setiap sub-lapisan Transformer dibungkus Residual Connection (x + Sublayer(x)) yang memberi jalur gradien langsung "
            "saat backpropagation sehingga jaringan berlapis dalam tetap stabil. Layer Normalization menstabilkan distribusi "
            "aktivasi pada setiap token, mempercepat konvergensi, dan mengurangi sensitivitas terhadap inisialisasi bobot. "
            "Position-wise Feed-Forward Network (FFN) adalah jaringan fully-connected dua lapis dengan aktivasi non-linear "
            "(ReLU, GELU, atau SwiGLU) yang diterapkan terpisah pada setiap posisi token untuk memperkaya representasi."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 2.4",
    },
    {
        "kode": "TR-06", "topik": "Arsitektur",
        "judul": "Struktur Encoder dan Decoder",
        "kata_kunci": "encoder decoder tumpukan stack bidirectional masked self attention cross attention autoregressive terjemahan mesin n 6 lapisan",
        "konten": (
            "Transformer asli terdiri dari dua tumpukan. Encoder (sisi pemahaman) berisi N lapisan identik (misalnya N = 6) "
            "yang membaca seluruh input dengan Bidirectional Self-Attention, sehingga setiap token melihat token di kiri dan "
            "kanannya. Decoder (sisi generasi) menghasilkan output secara autoregressive, satu token demi satu token. Setiap "
            "blok Decoder memiliki Masked Self-Attention (menyembunyikan token masa depan agar model tidak menyontek), "
            "Cross-Attention (Query dari Decoder, Key dan Value dari output Encoder), dan Feed-Forward Network."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 3",
    },
    {
        "kode": "TR-07", "topik": "Arsitektur",
        "judul": "Varian Encoder-Only, Decoder-Only, dan Encoder-Decoder",
        "kata_kunci": "varian encoder only decoder only encoder decoder bert roberta indobert gpt llama gemma t5 bart whisper perbedaan contoh model",
        "konten": (
            "Riset selanjutnya memisahkan Transformer menjadi tiga varian. Encoder-Only memakai Bidirectional Self-Attention "
            "dan unggul untuk pemahaman konteks dua arah, klasifikasi teks, NER, dan pencarian semantik; contohnya BERT, "
            "RoBERTa, DeBERTa, IndoBERT. Decoder-Only memakai Causal (Masked) Self-Attention dan unggul untuk generasi teks "
            "panjang, penalaran, dialog, dan kode; contohnya GPT, Gemini, Claude, Llama, Gemma. Encoder-Decoder memakai "
            "keduanya melalui Cross-Attention dan cocok untuk sequence-to-sequence seperti terjemahan, peringkasan, dan "
            "transkripsi audio; contohnya T5, BART, mBART, Whisper."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 4",
    },
    {
        "kode": "TR-08", "topik": "Optimasi",
        "judul": "Tantangan O(n²) dan Optimasi Skalabilitas",
        "kata_kunci": "kompleksitas o n kuadrat memori vram flashattention grouped query attention gqa mqa kv cache mixture of experts moe optimasi konteks panjang",
        "konten": (
            "Self-Attention standar memiliki kompleksitas komputasi dan memori O(n²) terhadap panjang input: dokumen 10 kali "
            "lebih panjang membutuhkan sekitar 100 kali memori GPU. Optimasi modern meliputi FlashAttention (perhitungan "
            "attention IO-aware yang memakai memori cepat SRAM agar matriks n×n tidak berulang ditulis ke HBM), Grouped-Query "
            "Attention dan Multi-Query Attention (berbagi proyeksi Key dan Value antar kelompok head untuk memangkas KV-Cache "
            "saat inferensi), serta Mixture-of-Experts (mengganti FFN tunggal dengan banyak 'pakar' dan router yang hanya "
            "mengaktifkan 1–2 pakar per token sehingga model besar tetap hemat komputasi)."
        ),
        "sumber": "Arsitektur Algoritma Transformer — Bagian 5",
    },
    {
        "kode": "TR-09", "topik": "RAG",
        "judul": "Retrieval-Augmented Generation (RAG)",
        "kata_kunci": "rag retrieval augmented generation tahapan pengetahuan eksternal dokumen open domain question answering tiga tahap",
        "konten": (
            "Retrieval-Augmented Generation (RAG) memungkinkan Transformer menjawab pertanyaan dari sumber eksternal yang tidak "
            "ada saat pelatihan. Prosesnya tiga tahap: (1) Retrieval, mencari potongan dokumen relevan dengan pencarian "
            "vektor; (2) Reranking, menyaring ulang kandidat dengan Cross-Encoder agar lebih presisi; (3) Generation, model "
            "generatif membaca pertanyaan dan dokumen terpilih lalu menyusun jawaban beserta sitasi sumber. RAG tidak otomatis "
            "menjamin kebenaran; relevansi dokumen dan kualitas jawaban tetap perlu dievaluasi."
        ),
        "sumber": "Kompendium RAG — Bagian I & Penjelasan Proses Transformer",
    },
    {
        "kode": "TR-10", "topik": "RAG",
        "judul": "Dense Retrieval dengan Bi-Encoder",
        "kata_kunci": "dense retrieval bi encoder dpr indexing chunking embedding vector database faiss pinecone qdrant milvus cosine similarity top k pencarian semantik query encoder",
        "konten": (
            "Tahap retrieval memakai Bi-Encoder. Saat indexing, dokumen dipotong menjadi chunk (misalnya 200–500 kata), setiap "
            "chunk diubah menjadi vektor oleh Document Encoder (Encoder-Only seperti BERT, 768 atau 1536 dimensi), lalu "
            "disimpan di vector database seperti FAISS, Pinecone, Qdrant, atau Milvus. Saat pencarian, pertanyaan diubah "
            "menjadi vektor oleh Query Encoder, lalu kemiripan dihitung dengan dot product atau cosine similarity "
            "(q·d)/(‖q‖·‖d‖). Karena berbasis makna, sistem tetap menemukan dokumen 'mobil listrik' walau pengguna bertanya "
            "'kendaraan bertenaga baterai'. Sistem mengambil Top-K dokumen dengan skor tertinggi."
        ),
        "sumber": "Kompendium RAG — Bagian I Tahap 1",
    },
    {
        "kode": "TR-11", "topik": "RAG",
        "judul": "Reranking dengan Cross-Encoder",
        "kata_kunci": "reranking reranker cross encoder cls sep full cross token attention skor relevansi presisi urut ulang",
        "konten": (
            "Bi-Encoder cepat tetapi memproses pertanyaan dan dokumen secara terpisah sehingga kehilangan interaksi kata per "
            "kata. Cross-Encoder menggabungkan pertanyaan dan satu kandidat dokumen menjadi satu input "
            "[CLS] Pertanyaan [SEP] Dokumen [SEP], lalu Multi-Head Self-Attention membandingkan setiap kata pertanyaan dengan "
            "setiap kata dokumen (full cross-token attention). Model menghasilkan skor relevansi 0–1 dan mengurutkan ulang "
            "kandidat sehingga hanya 3–5 sumber paling akurat yang diteruskan ke tahap generasi."
        ),
        "sumber": "Kompendium RAG — Bagian I Tahap 2",
    },
    {
        "kode": "TR-12", "topik": "RAG",
        "judul": "Extractive QA dan Generative QA",
        "kata_kunci": "extractive question answering span prediction start end vector generative qa sintesis jawaban reader generator mengutip langsung",
        "konten": (
            "Ada dua cara menghasilkan jawaban. Extractive QA memakai Encoder-Only (BERT, RoBERTa): input [CLS] Pertanyaan "
            "[SEP] Konteks [SEP] diproses, lalu model memprediksi posisi awal dan akhir jawaban (Start Vector dan End Vector "
            "dengan softmax) dan memotong teks persis dari dokumen. Generative QA memakai Decoder-Only (GPT, Gemini, Claude, "
            "Llama) atau Encoder-Decoder (T5): pertanyaan dan dokumen digabung dalam satu prompt, model membaca konteks lalu "
            "menulis jawaban baru token demi token, merangkum beberapa dokumen, dan mencantumkan sitasi."
        ),
        "sumber": "Kompendium RAG — Bagian I Tahap 3",
    },
    {
        "kode": "TR-13", "topik": "Vector Database",
        "judul": "Vector Database dan Algoritma HNSW",
        "kata_kunci": "hnsw hierarchical navigable small world vector database ann approximate nearest neighbor graf berlapis jalan tol greedy search efsearch o log n brute force",
        "konten": (
            "Membandingkan vektor pertanyaan dengan seluruh koleksi satu per satu (brute force) berkompleksitas O(N) dan terlalu "
            "lambat. Vector database memakai Approximate Nearest Neighbor, dengan standar HNSW (Hierarchical Navigable Small "
            "World). HNSW membangun graf berlapis seperti jaringan jalan: lapisan atas seperti jalan tol untuk lompatan jauh, "
            "lapisan tengah seperti jalan arteri, dan lapisan dasar (Layer 0) berisi semua vektor. Pencarian dimulai dari "
            "entry point di lapisan atas, melakukan greedy search ke tetangga terdekat, turun lapisan, lalu mengumpulkan Top-K "
            "di Layer 0 (parameter efSearch). Kompleksitas turun menjadi sekitar O(log N): 100 juta vektor dapat dicari di "
            "bawah 10 milidetik dengan recall 95–99%."
        ),
        "sumber": "Kompendium RAG — Bagian II.1",
    },
    {
        "kode": "TR-14", "topik": "Fine-Tuning",
        "judul": "Fine-Tuning Dense Retriever dengan Contrastive Learning",
        "kata_kunci": "fine tuning contrastive learning triplet positive negative hard negatives in batch negatives bm25 infonce loss temperature knowledge distillation teacher student anisotropic",
        "konten": (
            "Model pralatih seperti BERT dilatih untuk Masked Language Modeling, bukan mengukur kemiripan, sehingga ruang "
            "vektornya tidak merata (anisotropic). Retriever di-fine-tune dengan Contrastive Learning memakai triplet "
            "(q, d+, d-): pertanyaan, dokumen relevan, dan dokumen pengecoh. Negatif dapat berupa In-Batch Negatives (dokumen "
            "milik pertanyaan lain dalam satu batch) atau Hard Negatives (dokumen yang mirip kata kuncinya, misalnya dari BM25, "
            "tetapi tidak menjawab). Fungsi kerugiannya InfoNCE: memaksimalkan kemiripan q dengan d+ dan menekan kemiripan "
            "dengan d-, dengan parameter suhu τ. Teknik lanjutan Knowledge Distillation membuat Bi-Encoder (student) meniru "
            "skor Cross-Encoder (teacher) dengan KL-Divergence atau Margin-MSE."
        ),
        "sumber": "Kompendium RAG — Bagian II.2",
    },
    {
        "kode": "TR-15", "topik": "Proses Jawaban",
        "judul": "Proses Transformer Merangkai Jawaban",
        "kata_kunci": "alur proses input tokenisasi tokenization embedding self attention context processing generation decoding output autoregresif token berikutnya langkah",
        "konten": (
            "Perjalanan pertanyaan menjadi jawaban: (1) User Input, manusia bertanya dalam bahasa alami; (2) Tokenization, teks "
            "dipecah menjadi token; (3) Embedding dan Positional Encoding, token menjadi vektor dengan informasi posisi; "
            "(4) Self-Attention, model mempelajari hubungan antartoken; (5) Context Processing melalui lapisan-lapisan "
            "Transformer; (6) Retrieval/RAG (opsional), mengambil dokumen relevan dari sumber eksternal; (7) Generation, model "
            "memprediksi token berikutnya secara autoregresif; (8) Decoding & Output, token diubah kembali menjadi teks. Model "
            "tidak mengambil jawaban utuh yang tersimpan, melainkan membangunnya token demi token."
        ),
        "sumber": "Penjelasan Proses Transformer Menjadi Jawaban AI — Bagian 1–2",
    },
    {
        "kode": "TR-16", "topik": "Proses Jawaban",
        "judul": "Training, Inference, dan RAG",
        "kata_kunci": "training pelatihan inference inferensi rag perbedaan pengetahuan internal parameter data eksternal internet database organisasi",
        "konten": (
            "Tiga proses yang harus dibedakan: Training (pelatihan), model mempelajari pola bahasa dari data pelatihan melalui "
            "optimasi parameter; Inference, model memakai parameter hasil pelatihan untuk memproses input dan memprediksi token "
            "berikutnya; RAG, sistem mengambil dokumen relevan dan memasukkannya sebagai konteks tambahan. Transformer tidak "
            "otomatis mengetahui seluruh data internet atau database organisasi: pengetahuan internalnya berasal dari pelatihan, "
            "sedangkan data eksternal perlu disediakan lewat RAG atau integrasi sumber data lain."
        ),
        "sumber": "Penjelasan Proses Transformer Menjadi Jawaban AI — Bagian 5",
    },
    {
        "kode": "TR-17", "topik": "Manfaat",
        "judul": "Manfaat dan Contoh Penerapan Transformer",
        "kata_kunci": "manfaat keunggulan kelebihan dampak penerapan aplikasi contoh vision transformer vit multimodal terjemahan mesin paralel gpu tpu skalabel",
        "konten": (
            "Manfaat Transformer: pemahaman konteks global yang lebih baik, pelatihan lebih cepat karena paralel di GPU/TPU, "
            "skalabel untuk model berskala sangat besar (LLM), dan fleksibel untuk berbagai jenis data (teks, gambar, audio, "
            "video). Contoh penerapannya: Large Language Models (GPT, Gemini, Claude), Vision Transformer untuk klasifikasi dan "
            "deteksi gambar, model multimodal (teks, gambar, audio, video), dan terjemahan mesin."
        ),
        "sumber": "Slide Transformer Architecture and Modern AI Systems — Manfaat & Penerapan",
    },
    {
        "kode": "TR-18", "topik": "Praktik",
        "judul": "Langkah Praktik Membangun Prototipe RAG",
        "kata_kunci": "praktik membangun prototipe python sentence transformers faiss qdrant llm langkah evaluasi knowledge base implementasi program",
        "konten": (
            "Langkah membangun prototipe tanya jawab dokumen dengan Python: (1) siapkan dokumen PDF atau teks sebagai knowledge "
            "base; (2) lakukan chunking dan embedding setiap potongan, misalnya dengan Sentence Transformers; (3) bangun indeks "
            "pencarian vektor dengan FAISS atau Qdrant dan uji similarity search; (4) ambil Top-K potongan relevan untuk setiap "
            "pertanyaan; (5) kirim pertanyaan dan konteks terpilih ke LLM; (6) evaluasi relevansi retrieval, ketepatan "
            "jawaban, dan kualitas atribusi sumber."
        ),
        "sumber": "Penjelasan Proses Transformer Menjadi Jawaban AI — Bagian 6",
    },
]

CONTOH_PERTANYAAN = [
    "Apa itu Transformer?",
    "Apa fungsi Query, Key, dan Value?",
    "Apa beda Encoder-Only dan Decoder-Only?",
    "Kenapa RNN lambat dilatih?",
    "Bagaimana cara kerja HNSW?",
    "Apa itu RAG?",
]

# Kalimat uji berlabel (ditulis berbeda dari judul & kata kunci) untuk evaluasi retrieval.
DATA_UJI = [
    ("transformer itu sebenarnya model apa sih", "TR-00"),
    ("siapa penemu arsitektur transformer", "TR-00"),
    ("kenapa rnn susah diparalelkan", "TR-01"),
    ("masalah model lama kalau kalimatnya panjang banget", "TR-01"),
    ("gimana model tahu urutan kata kalau diproses barengan", "TR-02"),
    ("token diubah jadi angka caranya gimana", "TR-02"),
    ("rumus attention itu apa", "TR-03"),
    ("kenapa skor dibagi akar dimensi", "TR-03"),
    ("kenapa attention perlu banyak kepala", "TR-04"),
    ("head yang berbeda mempelajari apa saja", "TR-04"),
    ("fungsi koneksi residual apa", "TR-05"),
    ("jaringan dua lapis di tiap posisi token itu apa", "TR-05"),
    ("bagian mana yang bertugas menghasilkan output satu per satu", "TR-06"),
    ("kenapa decoder pakai masking", "TR-06"),
    ("bert termasuk jenis transformer yang mana", "TR-07"),
    ("contoh model untuk terjemahan dan ringkasan", "TR-07"),
    ("kenapa dokumen panjang bikin memori gpu meledak", "TR-08"),
    ("apa itu flashattention", "TR-08"),
    ("cara ai menjawab pakai dokumen dari luar", "TR-09"),
    ("tahapan sistem rag ada berapa", "TR-09"),
    ("bagaimana pertanyaan dicocokkan dengan potongan dokumen", "TR-10"),
    ("contoh vector database apa saja", "TR-10"),
    ("kenapa kandidat perlu diurutkan ulang", "TR-11"),
    ("pertanyaan dan dokumen digabung jadi satu input untuk menilai relevansi", "TR-11"),
    ("bedanya menjawab dengan mengutip dan menyusun kalimat baru", "TR-12"),
    ("model memprediksi posisi awal dan akhir jawaban", "TR-12"),
    ("pencarian di ratusan juta vektor bisa cepat karena apa", "TR-13"),
    ("graf berlapis seperti jalan tol itu maksudnya apa", "TR-13"),
    ("cara melatih retriever biar lebih tajam", "TR-14"),
    ("apa itu hard negative", "TR-14"),
    ("urutan langkah dari pertanyaan sampai jadi jawaban", "TR-15"),
    ("apakah jawaban disusun kata demi kata", "TR-15"),
    ("bedanya pelatihan dan inferensi", "TR-16"),
    ("apakah transformer tahu isi database kantor saya", "TR-16"),
    ("kelebihan transformer dibanding model sebelumnya", "TR-17"),
    ("transformer dipakai di bidang apa saja", "TR-17"),
    ("langkah bikin prototipe tanya jawab dokumen pakai python", "TR-18"),
    ("library apa untuk embedding dan indeks vektor", "TR-18"),
    ("halo selamat siang", "intent"),
    ("makasih ya", "intent"),
    ("kamu siapa", "intent"),
    ("bantuan", "intent"),
    ("resep rendang padang", "fallback"),
    ("jadwal kereta jakarta bandung", "fallback"),
    ("harga emas hari ini", "fallback"),
    ("cuaca di surabaya besok", "fallback"),
    ("siapa juara liga inggris", "fallback"),
    ("cara daftar bpjs kesehatan", "fallback"),
]
