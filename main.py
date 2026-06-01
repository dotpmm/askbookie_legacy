from flask import Flask, render_template, request, jsonify
from rag.query_data import query_rag
import os

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("query")
    
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        response_data = query_rag(question)
        return jsonify(response_data)
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": "An error occurred processing your request"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)