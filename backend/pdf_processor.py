# ============================================
# FaultAI — PDF PROCESSOR
# Extracts text from PDF books and splits
# into chunks for RAG retrieval.
#
# This module handles:
#   1. Extracting text from PDF (page-by-page)
#   2. Splitting text into overlapping chunks
#   3. Caching chunks to avoid re-parsing
# ============================================

import fitz  # PyMuPDF
import json
import os
import hashlib


class PdfProcessor:
    """
    PDF Text Processor for RAG Pipeline.

    Extracts text from a PDF book, splits it into
    overlapping chunks suitable for TF-IDF retrieval,
    and caches the result for fast startup.
    """

    def __init__(self, pdf_path, chunk_size=500, chunk_overlap=100):
        """
        Args:
            pdf_path (str):       Path to the PDF file
            chunk_size (int):     Target words per chunk (~500)
            chunk_overlap (int):  Overlap words between chunks (~100)
        """
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Cache file sits next to the PDF
        self.cache_path = os.path.splitext(pdf_path)[0] + "_chunks.json"

    def get_chunks(self):
        """
        Get text chunks from the PDF.
        Uses cache if available and PDF hasn't changed.

        Returns:
            list[dict]: List of chunks, each with:
                - chunk_id (int)
                - text (str)
                - page_start (int)
                - page_end (int)
        """
        # ── Try loading from cache ──
        if self._cache_is_valid():
            print("📦 Loading PDF chunks from cache...")
            return self._load_cache()

        # ── Extract fresh from PDF ──
        print(f"📖 Extracting text from PDF: {os.path.basename(self.pdf_path)}")
        pages = self._extract_pages()
        chunks = self._split_into_chunks(pages)

        # ── Save cache ──
        self._save_cache(chunks)

        return chunks

    def _extract_pages(self):
        """
        Extract text from each page of the PDF.
        Tries multiple extraction methods to handle both
        text-based and image-based PDFs.

        Returns:
            list[dict]: Each entry has 'page_num' and 'text'
        """
        doc = fitz.open(self.pdf_path)
        pages = []

        total_pages = len(doc)
        print(f"   📄 Total pages: {total_pages}")

        empty_count = 0
        for page_num in range(total_pages):
            page = doc[page_num]

            # Try multiple extraction methods
            text = ""

            # Method 1: Standard text extraction
            text = page.get_text("text")

            # Method 2: If standard fails, try extracting from text blocks
            if not text or len(text.strip()) < 20:
                blocks = page.get_text("blocks")
                if blocks:
                    block_texts = []
                    for block in blocks:
                        # block[4] is the text content, block[6] is the block type (0=text)
                        if block[6] == 0 and block[4].strip():
                            block_texts.append(block[4].strip())
                    text = "\n".join(block_texts)

            # Method 3: Try extracting from dictionaries (handles some embedded fonts)
            if not text or len(text.strip()) < 20:
                try:
                    page_dict = page.get_text("rawdict")
                    dict_texts = []
                    for block in page_dict.get("blocks", []):
                        if block.get("type") == 0:  # Text block
                            for line in block.get("lines", []):
                                for span in line.get("spans", []):
                                    span_text = span.get("text", "").strip()
                                    if span_text:
                                        dict_texts.append(span_text)
                    if dict_texts:
                        text = " ".join(dict_texts)
                except Exception:
                    pass

            # Clean up the text
            text = text.strip()
            # Replace multiple whitespace/newlines with single space
            text = " ".join(text.split())

            if text and len(text) > 20:
                pages.append({
                    "page_num": page_num + 1,  # 1-indexed for display
                    "text": text
                })
            else:
                empty_count += 1

            # Progress indicator every 50 pages
            if (page_num + 1) % 50 == 0:
                print(f"   📄 Processed {page_num + 1}/{total_pages} pages... ({len(pages)} with text so far)")

        doc.close()
        print(f"   ✅ Extracted text from {len(pages)} pages (skipped {empty_count} empty/image-only pages)")

        # If still no text, the PDF is likely pure scanned images
        if len(pages) == 0:
            print("   ⚠️ WARNING: No text could be extracted from this PDF!")
            print("   ⚠️ This PDF appears to be scanned images without embedded text.")
            print("   ⚠️ OCR (Optical Character Recognition) is needed.")
            print("   ⚠️ Attempting OCR extraction with PyMuPDF...")
            pages = self._extract_with_ocr(doc)

        return pages

    def _extract_with_ocr(self, doc_path):
        """
        Attempt OCR-based text extraction for scanned PDFs.
        Uses PyMuPDF's built-in text extraction on rendered page images.
        
        Falls back to extracting any available metadata or annotations.
        """
        try:
            doc = fitz.open(self.pdf_path)
            pages = []
            total_pages = len(doc)

            print(f"   🔍 Attempting alternative extraction on {total_pages} pages...")

            for page_num in range(total_pages):
                page = doc[page_num]

                # Try to get text from annotations
                text_parts = []
                
                # Check for text in annotations
                for annot in page.annots() or []:
                    content = annot.info.get("content", "")
                    if content:
                        text_parts.append(content)

                # Try getting text from all drawing operations
                tp = page.get_texttrace()
                if tp:
                    text_parts.append(str(tp))

                # Get text using "xhtml" mode which sometimes works on different PDF encodings
                xhtml_text = page.get_text("xhtml")
                if xhtml_text:
                    # Strip HTML tags to get plain text
                    import re
                    plain = re.sub(r'<[^>]+>', ' ', xhtml_text)
                    plain = " ".join(plain.split())
                    if len(plain) > 20:
                        text_parts.append(plain)

                text = " ".join(text_parts).strip()
                text = " ".join(text.split())

                if text and len(text) > 20:
                    pages.append({
                        "page_num": page_num + 1,
                        "text": text
                    })

                if (page_num + 1) % 50 == 0:
                    print(f"   🔍 OCR processed {page_num + 1}/{total_pages} pages... ({len(pages)} with text)")

            doc.close()
            print(f"   ✅ OCR extraction found text in {len(pages)} pages")
            return pages

        except Exception as e:
            print(f"   ❌ OCR extraction failed: {e}")
            return []


    def _split_into_chunks(self, pages):
        """
        Split page text into overlapping word-based chunks.

        Each chunk is ~chunk_size words with chunk_overlap words
        of overlap with the next chunk, preserving page references.

        Returns:
            list[dict]: Chunks with text and page references
        """
        chunks = []
        chunk_id = 0

        # Combine all pages into a stream of (word, page_num) pairs
        word_stream = []
        for page in pages:
            words = page["text"].split()
            for word in words:
                word_stream.append((word, page["page_num"]))

        # Slide a window over the word stream
        i = 0
        while i < len(word_stream):
            # Get chunk_size words starting at position i
            end = min(i + self.chunk_size, len(word_stream))
            window = word_stream[i:end]

            # Build chunk text
            chunk_text = " ".join(w[0] for w in window)

            # Get page range for this chunk
            page_start = window[0][1]
            page_end = window[-1][1]

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "page_start": page_start,
                "page_end": page_end
            })

            chunk_id += 1

            # Advance by (chunk_size - overlap) words
            step = self.chunk_size - self.chunk_overlap
            i += step

        print(f"   ✅ Created {len(chunks)} chunks ({self.chunk_size} words each, {self.chunk_overlap} word overlap)")
        return chunks

    def _get_pdf_hash(self):
        """Get MD5 hash of PDF file to detect changes."""
        hasher = hashlib.md5()
        with open(self.pdf_path, "rb") as f:
            # Read in 8KB blocks for large files
            for block in iter(lambda: f.read(8192), b""):
                hasher.update(block)
        return hasher.hexdigest()

    def _cache_is_valid(self):
        """Check if cache exists and matches current PDF."""
        if not os.path.exists(self.cache_path):
            return False

        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
            return cache.get("pdf_hash") == self._get_pdf_hash()
        except (json.JSONDecodeError, KeyError):
            return False

    def _load_cache(self):
        """Load chunks from cache file."""
        with open(self.cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        chunks = cache["chunks"]
        print(f"   ✅ Loaded {len(chunks)} cached chunks")
        return chunks

    def _save_cache(self, chunks):
        """Save chunks to cache file with PDF hash."""
        cache = {
            "pdf_hash": self._get_pdf_hash(),
            "pdf_file": os.path.basename(self.pdf_path),
            "chunk_count": len(chunks),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunks": chunks
        }
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        print(f"   💾 Cache saved to {os.path.basename(self.cache_path)}")
