"""
============================================================
 COMPANY POLICY PORTAL — Flask Frontend
============================================================

Flask serves HTML pages and acts as a thin proxy to the FastAPI backend.
It does NOT do any RAG logic — that's entirely in backend/main.py.

Separation of concerns:
  Flask  → UI rendering, form handling, session
  FastAPI → BM25 indexing, reranking, LLM calls
"""

from flask import Flask, render_template, request, jsonify, session
import requests
import os

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "dev-secret-change-in-production")

# FastAPI backend URL
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


@app.route("/")
def index():
    """Main portal page."""
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """Proxy file upload to FastAPI backend."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    
    try:
        # Forward the file to FastAPI
        response = requests.post(
            f"{BACKEND_URL}/upload",
            files={"file": (file.filename, file.read(), file.content_type)},
            timeout=60
        )
        return jsonify(response.json()), response.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Cannot connect to backend. Is FastAPI running?"}), 503


@app.route("/query", methods=["POST"])
def query():
    """Proxy query to FastAPI backend."""
    data = request.get_json()
    if not data or not data.get("query"):
        return jsonify({"error": "No query provided"}), 400
    
    try:
        response = requests.post(
            f"{BACKEND_URL}/query",
            json={"query": data["query"]},
            timeout=30
        )
        return jsonify(response.json()), response.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Cannot connect to backend. Is FastAPI running?"}), 503


@app.route("/documents")
def documents():
    """Fetch list of uploaded documents from backend."""
    try:
        response = requests.get(f"{BACKEND_URL}/documents", timeout=10)
        return jsonify(response.json()), response.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"documents": [], "error": "Backend offline"}), 503


@app.route("/documents/<doc_id>", methods=["DELETE"])
def delete_doc(doc_id):
    """Delete a document via backend."""
    try:
        response = requests.delete(f"{BACKEND_URL}/documents/{doc_id}", timeout=10)
        return jsonify(response.json()), response.status_code
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Backend offline"}), 503


if __name__ == "__main__":
    app.run(debug=True, port=5000)