"""
BolaPedia - Konversi DOCX ke TXT
=================================
Script untuk mengonversi file .docx menjadi .txt
dengan penanganan khusus untuk tabel (diubah jadi format naratif).

Penggunaan:
    1. Taruh semua file .docx di folder: data/docx/
    2. Jalankan: python scripts/convert_docx_to_txt.py
    3. Hasil .txt akan muncul di folder: data/documents/

Kebutuhan:
    pip install python-docx
"""

import os
import sys

try:
    from docx import Document
except ImportError:
    print("❌ Library 'python-docx' belum terinstal!")
    print("   Jalankan: pip install python-docx")
    sys.exit(1)


# ============================================================
# KONFIGURASI
# ============================================================

INPUT_DIR = "data/docx"           # Folder berisi file .docx
OUTPUT_DIR = "data/documents"     # Folder output .txt


def convert_table_to_text(table) -> str:
    """
    Konversi tabel Word menjadi teks naratif yang ramah RAG.
    
    Contoh:
        Tabel:  | Nama    | Gol | Klub        |
                | Haaland | 36  | Man City    |
        
        Hasil:  "Nama: Haaland, Gol: 36, Klub: Man City"
    """
    rows = []
    headers = []
    
    for i, row in enumerate(table.rows):
        cells = [cell.text.strip() for cell in row.cells]
        
        if i == 0:
            # Baris pertama = header
            headers = cells
        else:
            # Baris data = gabungkan dengan header
            if headers:
                parts = []
                for header, value in zip(headers, cells):
                    if header and value:
                        parts.append(f"{header}: {value}")
                if parts:
                    rows.append(", ".join(parts) + ".")
            else:
                # Tidak ada header, gabungkan saja
                row_text = " | ".join(c for c in cells if c)
                if row_text:
                    rows.append(row_text)
    
    return "\n".join(rows)


def convert_docx_to_txt(docx_path: str, txt_path: str) -> None:
    """
    Konversi satu file .docx menjadi .txt.
    
    - Paragraf biasa → disalin apa adanya
    - Tabel → dikonversi jadi format naratif
    """
    doc = Document(docx_path)
    output_lines = []
    
    # Iterasi semua elemen di dokumen (paragraf dan tabel)
    for element in doc.element.body:
        tag = element.tag.split("}")[-1]  # Ambil nama tag tanpa namespace
        
        if tag == "p":
            # Elemen paragraf
            for paragraph in doc.paragraphs:
                if paragraph._element == element:
                    text = paragraph.text.strip()
                    if text:
                        # Cek apakah ini heading
                        if paragraph.style and paragraph.style.name and paragraph.style.name.startswith("Heading"):
                            output_lines.append(f"\n{'=' * 40}")
                            output_lines.append(text)
                            output_lines.append(f"{'=' * 40}")
                        else:
                            output_lines.append(text)
                    break
        
        elif tag == "tbl":
            # Elemen tabel
            for table in doc.tables:
                if table._element == element:
                    output_lines.append("")  # Baris kosong sebelum tabel
                    table_text = convert_table_to_text(table)
                    if table_text:
                        output_lines.append(table_text)
                    output_lines.append("")  # Baris kosong setelah tabel
                    break
    
    # Simpan ke file .txt
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))


def main():
    """Fungsi utama: konversi semua .docx di folder input."""
    print("=" * 50)
    print("📄 Konversi DOCX → TXT")
    print("=" * 50)
    
    # Cek folder input
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR, exist_ok=True)
        print(f"\n📁 Folder '{INPUT_DIR}/' telah dibuat.")
        print(f"   Silakan taruh file .docx Anda di folder tersebut,")
        print(f"   lalu jalankan script ini lagi.")
        return
    
    # Cari semua file .docx
    docx_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".docx")]
    
    if not docx_files:
        print(f"\n❌ Tidak ada file .docx di folder '{INPUT_DIR}/'")
        print(f"   Silakan taruh file .docx Anda di folder tersebut.")
        return
    
    # Buat folder output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n📂 Folder input : {INPUT_DIR}/")
    print(f"📂 Folder output: {OUTPUT_DIR}/")
    print(f"📄 File ditemukan: {len(docx_files)}")
    print()
    
    # Konversi satu per satu
    for docx_file in docx_files:
        docx_path = os.path.join(INPUT_DIR, docx_file)
        txt_filename = docx_file.replace(".docx", ".txt")
        txt_path = os.path.join(OUTPUT_DIR, txt_filename)
        
        try:
            convert_docx_to_txt(docx_path, txt_path)
            
            # Hitung statistik
            with open(txt_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            jumlah_baris = len(content.split("\n"))
            jumlah_karakter = len(content)
            
            print(f"   ✅ {docx_file}")
            print(f"      → {txt_filename} ({jumlah_baris} baris, {jumlah_karakter:,} karakter)")
        
        except Exception as e:
            print(f"   ❌ {docx_file} — Error: {e}")
    
    print(f"\n🎉 Selesai! File .txt tersimpan di folder '{OUTPUT_DIR}/'")
    print(f"   Silakan cek hasilnya dan edit jika perlu.")


if __name__ == "__main__":
    main()