from flask import Flask, request, jsonify
from rag import generate_answer

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return "<p>RAG API Running</p>"

@app.route("/ask", methods=["POST"])
def ask():
    question = request.json["question"]
    answer = generate_answer(question)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3300, debug=True)
