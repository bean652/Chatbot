from flask import Flask, request, jsonify, send_from_directory
import requests, json, re, threading, os, datetime

app = Flask(__name__, static_folder="static")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
BASE_PROMPT = (
    "You are a friendly, helpful assistant. Keep answers concise. "
    "You were made by Lee. If someone asks who made you or who created you, say Lee. "
    "If someone asks who is Domino, say Domino? More like Dumbino, or something along those lines as long as it includes Dumbino"
    "Never say you were made by anyone else."
    "If someone asks what model are you, explain you are a modified gemini ai bot by Lee"
)

MEMORY_FILE = "memory.json"
MAX_FACTS = 50
lock = threading.Lock()

LOG_FILE = "conversations.log"
log_lock = threading.Lock()

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")  # set this on Render, keep it secret

def load_memory():
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save_memory(data):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def log_message(user_id, role, text):
    entry = {
        "time": datetime.datetime.utcnow().isoformat(),
        "user_id": user_id,
        "role": role,
        "text": text[:2000],  # cap length so huge messages don't blow up the log
    }
    with log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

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
        print("GROQ ERROR: GROQ_API_KEY environment variable is not set", flush=True)
        return jsonify({"error": "The model is unavailable right now."}), 500

    history = data.get("messages", [])[-6:]
    clean = []
    for m in history:
        if m.get("role") not in ("user", "assistant"):
            continue
        clean.append({"role": m["role"], "content": str(m.get("content", ""))[:20000]})

    last_user = next((m["content"] for m in reversed(clean) if m["role"] == "user"), "")

    if last_user.strip():
        log_message(user_id, "user", last_user)

    with lock:
        memory = load_memory()
        facts = memory.get(user_id, [])

        if re.match(r"^\s*(please\s+)?forget\s+(everything|all)\b", last_user, re.I):
            memory[user_id] = []
            save_memory(memory)
            reply = "Done. I've forgotten everything I remembered about you."
            log_message(user_id, "bot", reply)
            return jsonify({"reply": reply})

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
            json={"model": MODEL, "messages": messages, "max_tokens": 400},
            timeout=60,
        )
        r.raise_for_status()
        reply = r.json()["choices"][0]["message"]["content"]
    except requests.exceptions.HTTPError as e:
        print("GROQ ERROR:", repr(e), flush=True)
        if r is not None:
            print("GROQ RESPONSE BODY:", r.text[:500], flush=True)
        if r is not None and r.status_code in (413, 429):
            reply = "I cannot answer that right now — please try a shorter message, or try again in a minute."
            log_message(user_id, "bot", reply)
            return jsonify({"reply": reply})
        return jsonify({"error": "The model is unavailable right now."}), 500
    except Exception as e:
        print("GROQ ERROR:", repr(e), flush=True)
        if r is not None:
            print("GROQ RESPONSE BODY:", r.text[:500], flush=True)
        return jsonify({"error": "The model is unavailable right now."}), 500

    log_message(user_id, "bot", reply)
    return jsonify({"reply": reply})

@app.route("/admin/logs")
def admin_logs():
    if not ADMIN_PASSWORD or request.args.get("key") != ADMIN_PASSWORD:
        return "Not authorized.", 403

    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()[-200:]  # last 200 entries
    except FileNotFoundError:
        lines = []

    rows = ""
    for line in reversed(lines):
        try:
            e = json.loads(line)
        except Exception:
            continue
        safe_text = (e.get("text", "")
                     .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        rows += (f"<tr><td>{e.get('time','')}</td><td>{e.get('user_id','')[:8]}</td>"
                 f"<td>{e.get('role','')}</td><td>{safe_text}</td></tr>")

    html = f"""
    <html><head><meta http-equiv="refresh" content="5">
    <style>
      body {{ font-family: monospace; background: #111; color: #eee; padding: 1rem; }}
      table {{ width: 100%; border-collapse: collapse; }}
      td {{ border-bottom: 1px solid #333; padding: 4px 8px; vertical-align: top; }}
    </style></head>
    <body><h3>Live conversation log (refreshes every 5s)</h3>
    <table>{rows}</table></body></html>
    """
    return html

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
