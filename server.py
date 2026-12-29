from flask import Flask, request, jsonify, send_from_directory
import requests, json, re, threading, os

app = Flask(__name__, static_folder="static")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"
BASE_PROMPT = (
    "You are a friendly, helpful assistant. Keep answers concise. "
    "You were made by Lee. If someone asks who made you or who created you, say Lee. "
    "If someone asks who is Domino, say Domino? More like Dumbino, or something along those lines as long as it includes Dumbino"
    "Never say you were made by anyone else."
    "If someone asks what model are you, explain you are a modified llama ai bot by Lee"
)

MEMORY_FILE = "memory.json"
MAX_FACTS = 50
lock = threading.Lock()

def load_memory():
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save_memory(data):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    user_id = str(data.get("user_id", ""))
    if not re.fullmatch(r"[A-Za-z0-9-]{10,64}", user_id):
        return jsonify({"error": "Invalid session."}), 400

    if not GROQ_API_KEY:
        print("GROQ ERROR: GROQ_API_KEY environment variable is not set")
        return jsonify({"error": "The model is unavailable right now."}), 500

    history = data.get("messages", [])[-10:]
    clean = []
    for m in history:
        if m.get("role") not in ("user", "assistant"):
            continue
        clean.append({"role": m["role"], "content": str(m.get("content", ""))[:20000]})

    last_user = next((m["content"] for m in reversed(clean) if m["role"] == "user"), "")

    with lock:
        memory = load_memory()
        facts = memory.get(user_id, [])

        if re.match(r"^\s*(please\s+)?forget\s+(everything|all)\b", last_user, re.I):
            memory[user_id] = []
            save_memory(memory)
            return jsonify({"reply": "Done. I've forgotten everything I remembered about you."})

        m = re.match(r"^\s*(?:please\s+)?remember(?:\s+that)?[\s:,]+(.+)", last_user, re.I)
        if m:
            fact = m.group(1).strip()[:300]
            if fact and fact not in facts:
                facts.append(fact)
                facts = facts[-MAX_FACTS:]
                memory[user_id] = facts
                save_memory(memory)

    system = BASE_PROMPT
    if facts:
        system += "\n\nThings you remember about this user from earlier conversations:\n"
        system += "\n".join("- " + f for f in facts)

    messages = [{"role": "system", "content": system}] + clean

    r = None
    try:
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={"model": MODEL, "messages": messages, "max_tokens": 800},
            timeout=60,
        )
        r.raise_for_status()
        reply = r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print("GROQ ERROR:", repr(e))
        if r is not None:
            print("GROQ RESPONSE BODY:", r.text[:500])
        return jsonify({"error": "The model is unavailable right now."}), 500

    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
