"""
BolaPedia - RAG Engine (Edukatif & Transparan)
================================================
Modul inti RAG yang memproses setiap langkah secara transparan.
Setiap langkah mengembalikan informasi detail (input, output, waktu, penjelasan)
agar bisa ditampilkan di UI Streamlit untuk pembelajaran.

TIDAK menggunakan LangChain RetrievalQA (terlalu "kotak hitam").
Semua langkah ditulis manual agar setiap proses bisa diamati.

Penggunaan:
    from rag_engine import RAGEngine
    
    engine = RAGEngine()
    engine.initialize()
    
    build_results = engine.build_vectorstore()
    query_results = engine.query("Siapa Erling Haaland?", top_k=3)
"""

import os
import sys
import time
import shutil
from typing import Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# Load environment variables
load_dotenv()

# ============================================================
# KONFIGURASI — Sesuai AGENTS.md
# ============================================================

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSIONS = 384

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

LLM_MODEL = "openai/gpt-4o-mini"
LLM_TEMPERATURE = 0.3
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DOCUMENTS_DIR = "data/documents"
VECTORSTORE_DIR = "vectorstore"
COLLECTION_NAME = "bolapedia"

TOP_K_DEFAULT = 3

# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """Kamu adalah BolaPedia AI, asisten cerdas yang ahli tentang sepak bola.

Aturan:
1. Jawab HANYA dalam Bahasa Indonesia.
2. Jawab HANYA berdasarkan dokumen konteks yang diberikan di bawah.
3. Jika informasi tidak ada di dokumen konteks, katakan: "Maaf, saya tidak menemukan informasi tersebut dalam database saya."
4. JANGAN mengarang atau menambahkan informasi di luar dokumen konteks.
5. Sertakan sumber data di akhir jawaban.
6. Gunakan format yang rapi (bullet points, tabel jika perlu).
7. Jika ditanya perbandingan, sajikan dalam bentuk tabel."""


class RAGEngine:
    """
    Mesin RAG transparan yang memproses setiap langkah secara terpisah
    dan mengembalikan hasil detail untuk ditampilkan di UI.
    """

    def __init__(self):
        """Inisialisasi RAG Engine tanpa memuat model (lazy loading)."""
        self.embedding: Optional[HuggingFaceEmbeddings] = None
        self.vectorstore: Optional[Chroma] = None
        self.llm: Optional[ChatOpenAI] = None
        self._is_initialized = False

    # ============================================================
    # INISIALISASI
    # ============================================================

    def initialize_embedding(self) -> dict:
        """
        Inisialisasi Transformer embedding model.
        
        Returns:
            dict berisi info model dan waktu loading.
        """
        start = time.time()

        self.embedding = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        elapsed = time.time() - start
        return {
            "model_name": EMBEDDING_MODEL,
            "dimensions": EMBEDDING_DIMENSIONS,
            "device": "cpu",
            "time_seconds": round(elapsed, 3)
        }

    def initialize_llm(self) -> dict:
        """
        Inisialisasi LLM via OpenRouter API (GPT-4o Mini).
        
        Returns:
            dict berisi info model.
        """
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY tidak ditemukan!\n"
                "Pastikan file .env berisi: OPENROUTER_API_KEY=sk-or-v1-your_key_here"
            )

        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            openai_api_key=api_key,
            openai_api_base=OPENROUTER_BASE_URL,
            temperature=LLM_TEMPERATURE,
        )

        return {
            "model_name": LLM_MODEL,
            "temperature": LLM_TEMPERATURE,
            "provider": "OpenRouter",
        }

    def initialize(self) -> dict:
        """
        Inisialisasi semua komponen (embedding + LLM).
        
        Returns:
            dict berisi info inisialisasi.
        """
        embedding_info = self.initialize_embedding()
        llm_info = self.initialize_llm()
        self._is_initialized = True

        return {
            "embedding": embedding_info,
            "llm": llm_info
        }

    # ============================================================
    # BUILD VECTOR STORE (dengan langkah transparan)
    # ============================================================

    def build_vectorstore(self, chunk_size: int = CHUNK_SIZE, 
                          chunk_overlap: int = CHUNK_OVERLAP) -> list:
        """
        Bangun vector store dari dokumen teks.
        Mengembalikan hasil setiap langkah untuk ditampilkan di UI.

        Args:
            chunk_size: Ukuran chunk dalam karakter.
            chunk_overlap: Overlap antar chunk.

        Returns:
            List of dict, satu dict per langkah build.
        """
        if self.embedding is None:
            self.initialize_embedding()

        steps = []

        # ── BUILD STEP 1: Load Dokumen ──
        start = time.time()

        if not os.path.exists(DOCUMENTS_DIR):
            raise FileNotFoundError(
                f"Folder '{DOCUMENTS_DIR}' tidak ditemukan!\n"
                f"Buat folder tersebut dan taruh file .txt di dalamnya."
            )

        loader = DirectoryLoader(
            DOCUMENTS_DIR,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        documents = loader.load()
        elapsed = time.time() - start

        doc_details = []
        for doc in documents:
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            char_count = len(doc.page_content)
            doc_details.append({
                "nama_file": source,
                "jumlah_karakter": char_count,
                "preview": doc.page_content[:200] + "..."
            })

        steps.append({
            "step": 1,
            "nama": "Load Dokumen",
            "deskripsi": f"Membaca {len(documents)} file .txt dari folder {DOCUMENTS_DIR}/",
            "penjelasan": (
                "Langkah pertama adalah memuat semua dokumen teks dari folder. "
                "Setiap file dibaca dan disimpan sebagai objek Document yang berisi "
                "konten teks dan metadata (nama file sumber)."
            ),
            "kenapa_penting": (
                "Dokumen ini adalah knowledge base (sumber pengetahuan) dari RAG. "
                "Tanpa dokumen, tidak ada informasi yang bisa di-retrieve."
            ),
            "input": f"Folder: {DOCUMENTS_DIR}/",
            "output": {
                "jumlah_dokumen": len(documents),
                "detail_dokumen": doc_details
            },
            "waktu": round(elapsed, 3)
        })

        # ── BUILD STEP 2: Chunking ──
        start = time.time()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        elapsed = time.time() - start

        chunk_details = []
        for i, chunk in enumerate(chunks[:10]):  # Preview 10 chunks pertama
            source = os.path.basename(chunk.metadata.get("source", "unknown"))
            chunk_details.append({
                "chunk_id": i + 1,
                "sumber": source,
                "jumlah_karakter": len(chunk.page_content),
                "preview": chunk.page_content[:150] + "..."
            })

        steps.append({
            "step": 2,
            "nama": "Text Splitting (Chunking)",
            "deskripsi": f"Memotong {len(documents)} dokumen menjadi {len(chunks)} chunks",
            "penjelasan": (
                f"Dokumen yang panjang dipotong menjadi bagian-bagian kecil (chunks) "
                f"berukuran ~{chunk_size} karakter dengan overlap {chunk_overlap} karakter. "
                f"Splitter memotong secara hierarkis: pertama di paragraf (\\n\\n), "
                f"lalu di baris baru (\\n), lalu di kalimat (. ), lalu di spasi."
            ),
            "kenapa_penting": (
                "Chunking penting karena: (1) LLM memiliki batas panjang input, "
                "(2) potongan kecil lebih presisi saat dicari, "
                "(3) overlap mencegah informasi terpotong di tengah kalimat."
            ),
            "input": {
                "jumlah_dokumen": len(documents),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap
            },
            "output": {
                "jumlah_chunks": len(chunks),
                "rata_rata_per_dokumen": round(len(chunks) / max(len(documents), 1), 1),
                "preview_chunks": chunk_details
            },
            "waktu": round(elapsed, 3)
        })

        # ── BUILD STEP 3: Embedding & Store ──
        start = time.time()

        # Hapus vector store lama jika ada
        if os.path.exists(VECTORSTORE_DIR):
            shutil.rmtree(VECTORSTORE_DIR)

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding,
            persist_directory=VECTORSTORE_DIR,
            collection_name=COLLECTION_NAME
        )
        elapsed = time.time() - start

        # Ambil contoh embedding dari chunk pertama
        sample_embedding = self.embedding.embed_query(chunks[0].page_content)

        steps.append({
            "step": 3,
            "nama": "Embedding & Penyimpanan Vector Store",
            "deskripsi": f"Mengubah {len(chunks)} chunks menjadi vektor dan menyimpan ke ChromaDB",
            "penjelasan": (
                f"Setiap chunk diubah menjadi vektor berdimensi {EMBEDDING_DIMENSIONS} "
                f"menggunakan model Transformer ({EMBEDDING_MODEL}). "
                f"Model ini menggunakan arsitektur BERT dengan mekanisme Self-Attention "
                f"untuk memahami konteks kata. Vektor-vektor ini disimpan di ChromaDB "
                f"(vector database) agar bisa dicari berdasarkan kemiripan."
            ),
            "kenapa_penting": (
                "Embedding adalah jantung dari RAG. Tanpa mengubah teks menjadi vektor numerik, "
                "komputer tidak bisa menghitung kemiripan antar teks. "
                "Teks yang maknanya mirip akan memiliki vektor yang berdekatan."
            ),
            "input": {
                "jumlah_chunks": len(chunks),
                "model_embedding": EMBEDDING_MODEL,
                "dimensi_vektor": EMBEDDING_DIMENSIONS
            },
            "output": {
                "vectorstore_path": VECTORSTORE_DIR,
                "collection_name": COLLECTION_NAME,
                "contoh_embedding_10_dimensi_pertama": [round(x, 6) for x in sample_embedding[:10]],
                "total_dimensi": len(sample_embedding)
            },
            "waktu": round(elapsed, 3)
        })

        return steps

    # ============================================================
    # QUERY (8 langkah transparan)
    # ============================================================

    def query(self, question: str, top_k: int = TOP_K_DEFAULT, 
              show_embedding: bool = True) -> list:
        """
        Proses pertanyaan user melalui 8 langkah RAG yang transparan.

        Args:
            question: Pertanyaan user.
            top_k: Jumlah dokumen teratas yang diambil.
            show_embedding: Apakah menampilkan vektor embedding.

        Returns:
            List of dict, satu dict per langkah (8 langkah).
        """
        if self.embedding is None or self.llm is None:
            self.initialize()

        if self.vectorstore is None:
            self._load_existing_vectorstore()

        steps = []
        total_start = time.time()

        # ── LANGKAH 1: Input Pertanyaan ──
        start = time.time()
        elapsed = time.time() - start

        steps.append({
            "step": 1,
            "nama": "Input Pertanyaan",
            "deskripsi": "Menerima pertanyaan dari pengguna",
            "penjelasan": (
                "Pengguna memasukkan pertanyaan dalam bahasa alami. "
                "Pertanyaan ini akan diproses oleh pipeline RAG untuk "
                "menemukan jawaban dari knowledge base."
            ),
            "kenapa_penting": (
                "Pertanyaan user adalah titik awal seluruh proses RAG. "
                "Kualitas pertanyaan mempengaruhi kualitas retrieval."
            ),
            "input": None,
            "output": {
                "pertanyaan_asli": question,
                "jumlah_karakter": len(question),
                "jumlah_kata": len(question.split())
            },
            "waktu": round(elapsed, 6)
        })

        # ── LANGKAH 2: Preprocessing ──
        start = time.time()
        import re
        processed_query = re.sub(r'\s+', ' ', question.strip().lower())
        elapsed = time.time() - start

        steps.append({
            "step": 2,
            "nama": "Preprocessing Query",
            "deskripsi": "Membersihkan dan menyiapkan pertanyaan",
            "penjelasan": (
                "Query dibersihkan dari spasi berlebih. Pada implementasi lebih kompleks, "
                "tahap ini bisa mencakup: lowercasing, stemming, stopword removal, "
                "atau query expansion. Untuk demo ini, preprocessing dibuat minimal "
                "karena model embedding sudah cukup robust menangani variasi teks."
            ),
            "kenapa_penting": (
                "Preprocessing memastikan query bersih sebelum diproses. "
                "Model embedding modern (Transformer) sudah cukup robust, "
                "sehingga preprocessing berat seringkali tidak diperlukan."
            ),
            "input": {
                "query_mentah": question
            },
            "output": {
                "query_bersih": processed_query
            },
            "waktu": round(elapsed, 6)
        })

        # ── LANGKAH 3: Query Embedding ──
        start = time.time()
        query_embedding = self.embedding.embed_query(processed_query)
        elapsed = time.time() - start

        embedding_output = {
            "model": EMBEDDING_MODEL,
            "arsitektur": "BERT (Transformer) — 12 layers, Self-Attention",
            "dimensi_vektor": len(query_embedding),
        }
        if show_embedding:
            embedding_output["vektor_10_dimensi_pertama"] = [round(x, 6) for x in query_embedding[:10]]
            embedding_output["vektor_5_dimensi_terakhir"] = [round(x, 6) for x in query_embedding[-5:]]

        steps.append({
            "step": 3,
            "nama": "Query Embedding",
            "deskripsi": f"Mengubah pertanyaan menjadi vektor {len(query_embedding)} dimensi",
            "penjelasan": (
                f"Pertanyaan diubah menjadi vektor numerik berdimensi {len(query_embedding)} "
                f"menggunakan model Transformer ({EMBEDDING_MODEL}). "
                f"Model ini memproses teks melalui 12 layer Transformer dengan mekanisme "
                f"Self-Attention, sehingga setiap kata memahami konteks kata-kata di sekitarnya. "
                f"Hasil akhirnya adalah satu vektor yang merepresentasikan makna keseluruhan pertanyaan."
            ),
            "kenapa_penting": (
                "Embedding mengubah teks menjadi angka agar komputer bisa menghitung "
                "kemiripan antara pertanyaan dan dokumen. Tanpa embedding, komputer "
                "hanya bisa mencocokkan kata persis (keyword matching), bukan makna."
            ),
            "input": {
                "query": processed_query
            },
            "output": embedding_output,
            "waktu": round(elapsed, 3)
        })

        # ── LANGKAH 4: Similarity Search ──
        start = time.time()

        # Ambil SEMUA dokumen dengan skor kemiripan
        total_chunks = self.vectorstore._collection.count()
        all_results = self.vectorstore.similarity_search_with_relevance_scores(
            processed_query,
            k=min(total_chunks, 50)  # Ambil semua (maks 50)
        )
        elapsed = time.time() - start

        # Format hasil similarity
        similarity_results = []
        for doc, score in all_results:
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            similarity_results.append({
                "sumber": source,
                "similarity_score": round(score, 4),
                "preview": doc.page_content[:120] + "...",
                "jumlah_karakter": len(doc.page_content)
            })

        steps.append({
            "step": 4,
            "nama": "Similarity Search",
            "deskripsi": f"Menghitung kemiripan terhadap {total_chunks} chunks dokumen",
            "penjelasan": (
                "Vektor pertanyaan dibandingkan dengan semua vektor dokumen di ChromaDB "
                "menggunakan cosine similarity. Cosine similarity menghitung sudut antara "
                "dua vektor — semakin kecil sudutnya, semakin mirip maknanya. "
                "Skor berkisar 0.0 (tidak mirip) hingga 1.0 (sangat mirip)."
            ),
            "kenapa_penting": (
                "Ini adalah proses 'Retrieval' dalam RAG. Tanpa similarity search, "
                "sistem tidak tahu dokumen mana yang relevan dengan pertanyaan. "
                "Similarity search memungkinkan pencarian berdasarkan MAKNA, "
                "bukan hanya kata kunci persis."
            ),
            "input": {
                "vektor_query": f"vektor {len(query_embedding)} dimensi",
                "total_chunks_di_database": total_chunks
            },
            "output": {
                "total_hasil": len(similarity_results),
                "semua_hasil": similarity_results
            },
            "waktu": round(elapsed, 3)
        })

        # ── LANGKAH 5: Ranking & Top-K Selection ──
        start = time.time()

        # Hasil sudah terurut dari similarity_search_with_relevance_scores
        top_k_results = similarity_results[:top_k]
        top_k_docs = all_results[:top_k]
        elapsed = time.time() - start

        steps.append({
            "step": 5,
            "nama": f"Ranking & Top-{top_k} Selection",
            "deskripsi": f"Memilih {top_k} dokumen teratas dari {len(similarity_results)} hasil",
            "penjelasan": (
                f"Dari semua hasil similarity search, hanya {top_k} dokumen dengan skor "
                f"tertinggi yang dipilih. Ini disebut 'Top-K Retrieval'. "
                f"Nilai K yang terlalu kecil bisa kehilangan informasi penting, "
                f"sedangkan K terlalu besar bisa memasukkan noise (dokumen tidak relevan) "
                f"dan membuat prompt terlalu panjang."
            ),
            "kenapa_penting": (
                "Top-K selection menyeimbangkan antara kelengkapan informasi dan "
                "efisiensi. LLM memiliki batas panjang input (context window), "
                "sehingga kita tidak bisa memasukkan semua dokumen."
            ),
            "input": {
                "semua_hasil": len(similarity_results),
                "top_k": top_k
            },
            "output": {
                "dokumen_terpilih": top_k_results
            },
            "waktu": round(elapsed, 6)
        })

        # ── LANGKAH 6: Context Assembly ──
        start = time.time()

        context_parts = []
        for i, (doc, score) in enumerate(top_k_docs):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            context_parts.append(
                f"[Dokumen {i+1} — Sumber: {source}, Skor: {score:.4f}]\n"
                f"{doc.page_content}"
            )

        context = "\n\n---\n\n".join(context_parts)
        elapsed = time.time() - start

        steps.append({
            "step": 6,
            "nama": "Context Assembly",
            "deskripsi": f"Menggabungkan {top_k} dokumen terpilih menjadi context",
            "penjelasan": (
                "Isi dari dokumen-dokumen terpilih digabungkan menjadi satu blok teks "
                "yang disebut 'context'. Context ini yang akan diberikan ke LLM sebagai "
                "sumber informasi untuk menjawab pertanyaan. Setiap dokumen diberi label "
                "sumber dan skor agar bisa dilacak."
            ),
            "kenapa_penting": (
                "Context assembly menyiapkan informasi yang akan 'dibaca' oleh LLM. "
                "Ini yang membedakan RAG dari LLM biasa — LLM biasa hanya mengandalkan "
                "pengetahuan bawaan, sedangkan RAG memberi LLM dokumen spesifik untuk dibaca."
            ),
            "input": {
                "jumlah_dokumen": top_k,
                "sumber_dokumen": [os.path.basename(doc.metadata.get("source", "unknown")) for doc, _ in top_k_docs]
            },
            "output": {
                "context": context,
                "panjang_context_karakter": len(context)
            },
            "waktu": round(elapsed, 6)
        })

        # ── LANGKAH 7: Prompt Construction ──
        start = time.time()

        full_prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Dokumen Konteks:\n{context}\n\n"
            f"Pertanyaan: {processed_query}\n\n"
            f"Jawaban (dalam Bahasa Indonesia):"
        )
        elapsed = time.time() - start

        steps.append({
            "step": 7,
            "nama": "Prompt Construction",
            "deskripsi": "Menyusun prompt lengkap yang akan dikirim ke LLM",
            "penjelasan": (
                "System prompt (instruksi untuk LLM), context (dokumen yang di-retrieve), "
                "dan pertanyaan user digabungkan menjadi satu prompt lengkap. "
                "System prompt berisi aturan: jawab dalam Bahasa Indonesia, "
                "hanya berdasarkan dokumen, dan sertakan sumber."
            ),
            "kenapa_penting": (
                "Prompt engineering menentukan kualitas jawaban. "
                "Dengan instruksi yang tepat, LLM akan menjawab berdasarkan context "
                "(bukan mengarang), dan menolak menjawab jika info tidak tersedia. "
                "Ini yang disebut 'grounding' — menjangkarkan jawaban pada data."
            ),
            "input": {
                "system_prompt": SYSTEM_PROMPT,
                "context_panjang": f"{len(context)} karakter",
                "pertanyaan": processed_query
            },
            "output": {
                "prompt_lengkap": full_prompt,
                "panjang_prompt_karakter": len(full_prompt),
                "panjang_prompt_kata": len(full_prompt.split())
            },
            "waktu": round(elapsed, 6)
        })

        # ── LANGKAH 8: LLM Generation ──
        start = time.time()

        try:
            response = self.llm.invoke([HumanMessage(content=full_prompt)])
            answer = response.content
        except Exception as e:
            answer = f"Maaf, terjadi kesalahan saat menghubungi LLM: {str(e)}"

        elapsed = time.time() - start

        # Kumpulkan sumber dokumen
        sources = []
        for doc, score in top_k_docs:
            source_name = os.path.basename(doc.metadata.get("source", "unknown"))
            if source_name not in sources:
                sources.append(source_name)

        total_elapsed = time.time() - total_start

        steps.append({
            "step": 8,
            "nama": "LLM Generation",
            "deskripsi": "Menghasilkan jawaban berdasarkan context",
            "penjelasan": (
                f"Prompt lengkap dikirim ke LLM ({LLM_MODEL}) melalui API. "
                f"LLM membaca context (dokumen yang di-retrieve) dan menghasilkan "
                f"jawaban dalam bahasa alami berdasarkan informasi dalam context tersebut. "
                f"Temperature diset rendah ({LLM_TEMPERATURE}) agar jawaban bersifat faktual "
                f"dan tidak terlalu kreatif."
            ),
            "kenapa_penting": (
                "Ini adalah bagian 'Generation' dalam RAG. LLM berperan sebagai "
                "'pembaca cerdas' yang merangkum dan menjelaskan informasi dari dokumen "
                "dengan bahasa yang mudah dipahami. Tanpa LLM, user harus membaca "
                "seluruh dokumen sendiri."
            ),
            "input": {
                "model": LLM_MODEL,
                "temperature": LLM_TEMPERATURE,
                "panjang_prompt": f"{len(full_prompt)} karakter"
            },
            "output": {
                "jawaban": answer,
                "sumber_dokumen": sources,
                "panjang_jawaban": len(answer)
            },
            "waktu": round(elapsed, 3),
            "total_waktu_pipeline": round(total_elapsed, 3)
        })

        return steps

    # ============================================================
    # HELPER METHODS
    # ============================================================

    def _load_existing_vectorstore(self) -> None:
        """Load vector store yang sudah ada dari disk."""
        if not os.path.exists(VECTORSTORE_DIR):
            raise FileNotFoundError(
                f"Vector store belum dibangun!\n"
                f"Klik tombol 'Bangun Vector Store' terlebih dahulu."
            )

        if self.embedding is None:
            self.initialize_embedding()

        self.vectorstore = Chroma(
            persist_directory=VECTORSTORE_DIR,
            embedding_function=self.embedding,
            collection_name=COLLECTION_NAME
        )

    def is_vectorstore_ready(self) -> bool:
        """Cek apakah vector store sudah ada di disk."""
        return os.path.exists(VECTORSTORE_DIR)

    def get_vectorstore_stats(self) -> dict:
        """Ambil statistik vector store yang sudah dibangun."""
        if self.vectorstore is None:
            try:
                self._load_existing_vectorstore()
            except FileNotFoundError:
                return {"status": "belum_dibangun"}

        total = self.vectorstore._collection.count()
        return {
            "status": "siap",
            "total_chunks": total,
            "path": VECTORSTORE_DIR,
            "collection": COLLECTION_NAME,
            "embedding_model": EMBEDDING_MODEL
        }


# ============================================================
# TEST — Jalankan langsung untuk testing
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("⚽ BolaPedia — Test RAG Engine")
    print("=" * 60)

    engine = RAGEngine()
    print("\n🔧 Inisialisasi model...")
    init_info = engine.initialize()
    print(f"   Embedding: {init_info['embedding']['model_name']}")
    print(f"   LLM: {init_info['llm']['model_name']}")

    # Build vector store
    print("\n📦 Membangun vector store...")
    build_steps = engine.build_vectorstore()
    for step in build_steps:
        print(f"\n   Langkah {step['step']}: {step['nama']}")
        print(f"   ⏱️  {step['waktu']}s")
        print(f"   {step['deskripsi']}")

    # Test query
    test_q = "Apa itu offside?"
    print(f"\n❓ Testing query: \"{test_q}\"")
    query_steps = engine.query(test_q, top_k=3)
    for step in query_steps:
        print(f"\n   Langkah {step['step']}: {step['nama']} ({step['waktu']}s)")
        if step['step'] == 8:
            print(f"\n   💬 Jawaban: {step['output']['jawaban']}")

    print("\n🎉 Test selesai!")