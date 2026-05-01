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
rag = RAGEngine()

# --------------------------------------------
# Health check route
# --------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "FaultAI Backend Running 🚀"})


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

        print(f"\n🔍 Diagnosis Request: {symptoms}")

        # Step 1: Retrieve relevant passages (RAG)
        rag_results = rag.retrieve(query=symptoms, category=category)

        # Step 2: Generate solution using Grok
        result = grok.generate_solution(symptoms, rag_results)

        return jsonify(result)

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": "Internal server error"}), 500


# --------------------------------------------
# Run server
# --------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)