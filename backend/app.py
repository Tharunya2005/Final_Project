# ============================================
# FaultAI - Main Flask App (SAFE VERSION)
# ============================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import os

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Import your modules
from grok_client import GrokClient
from rag_engine import RAGEngine

app = Flask(__name__)
CORS(app)

# ✅ Load API key from environment (NOT hardcoded)
API_KEY = os.getenv("API_KEY")

# Initialize components
grok = GrokClient(api_key=API_KEY)
pdf_path = os.path.join(os.path.dirname(__file__), "pdfcoffee.com_vickers-industrial-hydraulics-manual-pdf-free.pdf")
rag = RAGEngine(pdf_path=pdf_path)

# --------------------------------------------
# Health check route
# --------------------------------------------
@app.route("/", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "message": "FaultAI Backend Running 🚀",
        "total_chunks": rag.get_chunk_count(),
        "pdf_source": rag.get_source_info()
    })

# --------------------------------------------
# Knowledge Base API
# --------------------------------------------
@app.route("/api/knowledge-base", methods=["GET"])
def knowledge_base():
    try:
        page = int(request.args.get("page", 1))
        per_page = int(request.args.get("per_page", 12))
        all_chunks = rag.get_all_chunks()
        total = len(all_chunks)
        start = (page - 1) * per_page
        end = start + per_page
        
        return jsonify({
            "source": rag.get_source_info(),
            "total": total,
            "total_pages": (total + per_page - 1) // per_page,
            "chunks": all_chunks[start:end]
        })
    except Exception as e:
        return jsonify({"error": "Internal server error"}), 500


# --------------------------------------------
# Diagnosis API
# --------------------------------------------
@app.route("/api/diagnose", methods=["POST"])
def diagnose():
    try:
        data = request.get_json()

        # Validate input
        if not data or "symptoms" not in data:
            return jsonify({"error": "Missing 'symptoms'"}), 400

        symptoms = data["symptoms"]
        category = data.get("category", None)
        api_key = data.get("api_key", None)

        if api_key:
            grok.set_api_key(api_key)

        print(f"\n🔍 Diagnosis Request: {symptoms}")

        # Step 1: Retrieve relevant passages (RAG)
        rag_results = rag.retrieve(query=symptoms, category=category)

        # Step 2: Generate solution using Grok
        result = grok.generate_solution(symptoms, rag_results)

        # Step 3: Format response for frontend
        source_pages = list(set([p["page_start"] for p in rag_results] + [p.get("page_end", p["page_start"]) for p in rag_results]))
        source_pages.sort()

        response_data = {
            "fault": result.get("fault_name", "Unknown Fault"),
            "confidence": 85 if len(rag_results) > 0 else 0,
            "pdf_source": rag.get_source_info()["filename"],
            "source_pages": source_pages,
            "retrieved_passages": rag_results,
            "grok_solution": result.get("solution_html", ""),
            "total_passages_searched": rag.get_chunk_count()
        }

        return jsonify(response_data)

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": "Internal server error"}), 500


# --------------------------------------------
# Run server
# --------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)