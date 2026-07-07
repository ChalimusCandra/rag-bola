"""
BolaPedia - Streamlit UI (Edukatif & Transparan)
==================================================
Antarmuka chatbot RAG yang menampilkan setiap langkah proses RAG
secara transparan untuk tujuan pembelajaran.

Penggunaan:
    streamlit run app.py
"""

import streamlit as st
import os
import json
from rag_engine import RAGEngine

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="BolaPedia RAG — Demo Pembelajaran",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================



# ============================================================
# INISIALISASI ENGINE (cached)
# ============================================================

@st.cache_resource
def get_engine():
    """Inisialisasi RAG engine (hanya 1x saat app start)."""
    engine = RAGEngine()
    engine.initialize()
    return engine


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _render_similarity_results(results: list, top_k: int):
    """Render hasil similarity search dengan progress bar visual."""
    st.markdown(f"**{len(results)} chunks ditemukan** (Top-{top_k} dipilih):")

    for i, result in enumerate(results):
        score = result["similarity_score"]
        source = result["sumber"]
        preview = result["preview"][:80]
        is_selected = i < top_k

        # Warna berdasarkan skor
        if score >= 0.7:
            color = "#22c55e"  # hijau
        elif score >= 0.4:
            color = "#eab308"  # kuning
        else:
            color = "#f97316"  # oranye

        # Indikator terpilih
        prefix = f"{'' if is_selected else '  '}"
        rank = f"#{i+1}"

        bar_width = max(int(score * 100), 5)

        st.markdown(f"""
        <div class="sim-bar-container">
            <span style="width: 30px; font-weight: bold;">{prefix}</span>
            <span style="width: 30px; color: #888;">{rank}</span>
            <div style="width: {bar_width}%; height: 18px; background: {color}; border-radius: 4px; min-width: 20px;"></div>
            <span style="font-weight: bold; width: 50px;">{score:.4f}</span>
            <span style="color: #666; font-size: 0.85rem;">{source}</span>
        </div>
        """, unsafe_allow_html=True)

        if is_selected:
            st.caption(f"    ↳ {preview}...")

    st.caption(f"= dipilih (Top-{top_k})")


def _render_selected_docs(docs: list):
    for i, doc in enumerate(docs):
        st.markdown(f"**Rank {i+1}:** {doc['sumber']} (Skor: {doc['similarity_score']})")
        st.caption(f"↳ {doc['preview'][:100]}...")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## Pengaturan RAG")
    st.divider()

    # Top-K slider
    top_k = st.slider(
        "Top-K (jumlah dokumen yang diambil)",
        min_value=1,
        max_value=10,
        value=3,
        help="Berapa banyak dokumen teratas yang dipilih dari hasil similarity search."
    )

    # Toggle
    show_embedding = st.toggle(
        "Tampilkan vektor embedding",
        value=True,
        help="Tampilkan angka-angka vektor embedding di Langkah 3."
    )
    show_prompt = st.toggle(
        "Tampilkan prompt lengkap",
        value=True,
        help="Tampilkan seluruh prompt yang dikirim ke LLM di Langkah 7."
    )

    st.divider()

    # Contoh pertanyaan
    st.markdown("## Contoh Pertanyaan")
    st.caption("Klik untuk langsung mencoba:")

    example_questions = [
        "Apa itu offside?",
        "Sebutkan rekor gol terbanyak",
        "Jelaskan aturan kartu kuning",
        "Apa itu hat-trick?",
        "Ceritakan tentang Piala Dunia",
    ]

    for q in example_questions:
        if st.button(q, use_container_width=True, key=f"ex_{q}"):
            st.session_state["pending_question"] = q

    st.divider()

    # Info RAG
    st.markdown("## Apa itu RAG?")
    st.markdown("""
    **Retrieval-Augmented Generation** adalah teknik AI yang menggabungkan:
    
    1. **Retrieval** — Mencari dokumen yang relevan dari database
    2. **Augmented** — Menambahkan dokumen tsb sebagai konteks
    3. **Generation** — LLM menghasilkan jawaban berdasarkan konteks
    
    Berbeda dari LLM biasa yang hanya mengandalkan pengetahuan bawaan (sering berhalusinasi), 
    RAG menjangkarkan jawaban pada **dokumen nyata**.
    """)


# ============================================================
# AREA UTAMA
# ============================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>BolaPedia RAG</h1>
    <p>Demo Pembelajaran — Lihat bagaimana RAG bekerja langkah demi langkah</p>
</div>
""", unsafe_allow_html=True)

# Tab
tab_query, tab_build = st.tabs(["Tanya RAG", "Bangun Vector Store"])

# ============================================================
# TAB: BANGUN VECTOR STORE
# ============================================================

with tab_build:
    st.markdown("### Proses Indexing (Bangun Vector Store)")
    st.markdown("""
    Sebelum RAG bisa menjawab pertanyaan, dokumen harus diproses terlebih dahulu:
    **Load → Chunk → Embed → Store**. Proses ini hanya perlu dilakukan **1 kali**.
    """)

    # Cek status vector store
    engine = get_engine()
    stats = engine.get_vectorstore_stats()

    if stats["status"] == "siap":
        st.success(f"Vector store sudah siap! ({stats['total_chunks']} chunks tersimpan)")
        rebuild = st.checkbox("Saya ingin rebuild (bangun ulang)")
        show_build_button = rebuild
    else:
        st.warning("Vector store belum dibangun. Klik tombol di bawah untuk membangun.")
        show_build_button = True

    if show_build_button:
        if st.button("Bangun Vector Store", type="primary", use_container_width=True):
            with st.status("Membangun vector store...", expanded=True) as status:
                try:
                    build_steps = engine.build_vectorstore()

                    for step in build_steps:
                        st.markdown(f"#### Langkah {step['step']}: {step['nama']}")

                        # Penjelasan
                        st.markdown(f"**Apa yang terjadi:** {step['penjelasan']}")
                        st.markdown(f"**Kenapa penting:** {step['kenapa_penting']}")

                        col1, col2, col3 = st.columns([2, 2, 1])

                        with col1:
                            st.markdown("**Input:**")
                            if isinstance(step['input'], dict):
                                for k, v in step['input'].items():
                                    st.text(f"  {k}: {v}")
                            else:
                                st.text(f"  {step['input']}")

                        with col2:
                            st.markdown("**Output:**")
                            output = step['output']
                            if isinstance(output, dict):
                                # Tampilkan info kunci
                                for k, v in output.items():
                                    if k == "detail_dokumen":
                                        for doc_info in v:
                                            st.text(f"  {doc_info['nama_file']} ({doc_info['jumlah_karakter']:,} karakter)")
                                    elif k == "preview_chunks":
                                        st.text(f"  (preview {len(v)} chunk pertama)")
                                        for chunk_info in v[:5]:
                                            st.text(f"  Chunk {chunk_info['chunk_id']}: {chunk_info['preview'][:80]}...")
                                    elif k == "contoh_embedding_10_dimensi_pertama":
                                        st.code(f"[{', '.join(str(x) for x in v)}]", language=None)
                                    else:
                                        st.text(f"  {k}: {v}")

                        with col3:
                            st.metric("Waktu", f"{step['waktu']}s")

                        st.divider()

                    status.update(label="Vector store berhasil dibangun!", state="complete")
                    
                except Exception as e:
                    status.update(label="Gagal!", state="error")
                    st.error(f"Error: {str(e)}")


# ============================================================
# TAB: TANYA RAG
# ============================================================

with tab_query:

    # Cek apakah vector store sudah siap
    if not engine.is_vectorstore_ready():
        st.warning("Vector store belum dibangun. Buka tab **Bangun Vector Store** terlebih dahulu.")
        st.stop()

    # Input pertanyaan
    st.markdown("### Masukkan Pertanyaan")

    # Ambil pertanyaan dari tombol contoh jika ada
    default_question = st.session_state.pop("pending_question", "")
    question = st.text_input(
        "Ketik pertanyaan tentang sepak bola:",
        value=default_question,
        placeholder="Contoh: Apa itu offside?",
        label_visibility="collapsed"
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        process_button = st.button("Proses RAG", type="primary", use_container_width=True)
    with col_info:
        st.caption(f"Top-K: {top_k} | Embedding: {'Ya' if show_embedding else 'Tidak'} | Prompt: {'Ya' if show_prompt else 'Tidak'}")

    # Proses pertanyaan
    if process_button and question:
        st.divider()

        # Jalankan RAG pipeline
        with st.spinner("Memproses pertanyaan melalui 8 langkah RAG..."):
            try:
                query_steps = engine.query(
                    question=question,
                    top_k=top_k,
                    show_embedding=show_embedding
                )
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.stop()

        # ── TAMPILKAN JAWABAN AKHIR ──
        final_step = query_steps[-1]  # Langkah 8
        answer = final_step["output"]["jawaban"]
        sources = final_step["output"]["sumber_dokumen"]
        total_time = final_step.get("total_waktu_pipeline", 0)

        st.markdown("### Jawaban")
        st.info(answer)

        col_src, col_time = st.columns([3, 1])
        with col_src:
            if sources:
                st.markdown(f"**Sumber:** {', '.join(sources)}")
        with col_time:
            st.metric("Total Waktu", f"{total_time}s")

        st.divider()

        # ── TAMPILKAN 8 LANGKAH RAG ──
        st.markdown("### Detail 8 Langkah RAG")
        st.caption("Klik setiap langkah untuk melihat detail prosesnya.")

        for step in query_steps:
            step_num = step["step"]
            step_name = step["nama"]
            step_time = step["waktu"]

            # Emoji per langkah
            step_emojis = {
                1: "", 2: "🧹", 3: "🧮", 4: "",
                5: "🏆", 6: "📋", 7: "", 8: "🤖"
            }
            emoji = step_emojis.get(step_num, "")

            with st.expander(f"Langkah {step_num}: {step_name} ({step_time}s)"):

                # Deskripsi & penjelasan
                st.markdown(f"**Apa yang terjadi:**")
                st.info(step["penjelasan"])
                st.markdown(f"**Kenapa penting:**")
                st.success(step["kenapa_penting"])

                # Input & Output
                col_in, col_out = st.columns(2)

                with col_in:
                    st.markdown("#### Input")
                    input_data = step["input"]
                    if input_data is None:
                        st.caption("(Tidak ada input — langkah pertama)")
                    elif isinstance(input_data, dict):
                        for k, v in input_data.items():
                            if k == "system_prompt" and not show_prompt:
                                st.text(f"{k}: [disembunyikan — aktifkan di sidebar]")
                            else:
                                st.text(f"{k}: {v}")
                    else:
                        st.text(str(input_data))

                with col_out:
                    st.markdown("#### Output")
                    output_data = step["output"]
                    if isinstance(output_data, dict):
                        for k, v in output_data.items():
                            # Penanganan khusus per jenis output
                            if k == "semua_hasil":
                                _render_similarity_results(v, top_k)
                            elif k == "dokumen_terpilih":
                                _render_selected_docs(v)
                            elif k == "context" and step_num == 6:
                                with st.container(height=300):
                                    st.text(v)
                            elif k == "prompt_lengkap":
                                if show_prompt:
                                    with st.container(height=300):
                                        st.code(v, language=None)
                                else:
                                    st.caption("[Prompt disembunyikan — aktifkan di sidebar]")
                            elif k == "jawaban":
                                st.markdown(v)
                            elif k == "vektor_10_dimensi_pertama":
                                st.code(f"[{', '.join(str(x) for x in v)}, ...]", language=None)
                                st.caption(f"↑ 10 dari {output_data.get('dimensi_vektor', 384)} dimensi")
                            elif k == "vektor_5_dimensi_terakhir":
                                st.code(f"[..., {', '.join(str(x) for x in v)}]", language=None)
                                st.caption("↑ 5 dimensi terakhir")
                            elif k == "sumber_dokumen":
                                st.text(f"{k}: {', '.join(v)}")
                            else:
                                st.text(f"{k}: {v}")
                    else:
                        st.text(str(output_data))

                # Waktu
                st.caption(f"Waktu eksekusi: {step_time} detik")

    elif process_button and not question:
        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")


