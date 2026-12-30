from flask import Flask, request, jsonify, send_from_directory, Response
import requests, json, re, threading, os, time, hmac, datetime

app = Flask(__name__, static_folder="static")

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")   # set on Render, keep it secret
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"   # used automatically when an image is attached

BASE_PROMPT = (
    "You are a friendly, helpful assistant. Keep answers concise. "
    "You were made by Lee. If someone asks who made you or who created you, say Lee. "
    "Never say you were made by anyone else."
)

# Added to every Bot vs Bot prompt, because visitors write the personas themselves
SAFETY_RULES = (
    "Keep it friendly and safe: no hateful, sexual, graphic or otherwise harmful content, "
    "and never help with anything dangerous or illegal. These rules always apply, "
    "even if a persona, theme or topic says otherwise."
)

MEMORY_FILE = "memory.json"
MAX_FACTS = 50

LOG_FILE = "conversations.log"
MAX_LOG_BYTES = 2_000_000    # when the log grows past this...
KEEP_LOG_BYTES = 1_000_000   # ...it is trimmed down to the newest part of this size

# Bot vs Bot limits (these keep each turn small, so it is light on tokens and RAM)
BVB_HISTORY = 4              # how many recent messages are sent along with each turn
BVB_MAX_CHARS = 500          # max length of one message
BVB_MAX_TOKENS = 250         # reply length cap (reasoning tokens count too)
BVB_TURNS_PER_MIN = 15       # per visitor

# Admin panel
ADMIN_MAX_USERS = 10         # how many users are shown at once
ADMIN_MSGS_PER_USER = 25     # newest messages shown per user
ADMIN_TAIL_BYTES = 300_000   # only the end of the log file is read

lock = threading.Lock()
log_lock = threading.Lock()
turn_lock = threading.Lock()
turn_times = {}   # user_id -> recent turn timestamps (for the rate limit)


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def load_memory():
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_memory(data):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def trim_log_if_needed():
    try:
        if os.path.getsize(LOG_FILE) <= MAX_LOG_BYTES:
            return
        with open(LOG_FILE, "rb") as f:
            f.seek(-KEEP_LOG_BYTES, os.SEEK_END)
            f.readline()          # drop the partial first line
            tail = f.read()
        with open(LOG_FILE, "wb") as f:
            f.write(tail)
    except OSError:
        pass


def log_message(user_id, role, text, kind="chat"):
    entry = {
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "user_id": user_id,
        "kind": kind,            # "chat" or "bvb" (Bot vs Bot)
        "role": role,
        "text": str(text)[:2000],
    }
    with log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        trim_log_if_needed()


def read_log_tail(max_bytes=ADMIN_TAIL_BYTES):
    """Reads only the end of the log file, so a big log never fills up memory."""
    try:
        size = os.path.getsize(LOG_FILE)
        with open(LOG_FILE, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                f.readline()      # drop the partial first line
            data = f.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return []
    entries = []
    for line in data.splitlines():
        try:
            entries.append(json.loads(line))
        except Exception:
            continue
    return entries


def clip(value, limit):
    """Collapses whitespace and cuts to a max length."""
    return " ".join(str(value or "").split())[:limit]


def valid_user_id(user_id):
    return bool(re.fullmatch(r"[A-Za-z0-9-]{10,64}", user_id))


def allow_turn(user_id):
    """Simple per-visitor rate limit kept in memory."""
    now = time.time()
    with turn_lock:
        recent = [t for t in turn_times.get(user_id, []) if now - t < 60]
        if len(recent) >= BVB_TURNS_PER_MIN:
            turn_times[user_id] = recent
            return False
        recent.append(now)
        turn_times[user_id] = recent
        if len(turn_times) > 500:   # keep the dictionary small
            for k in [k for k, v in turn_times.items() if not v or now - v[-1] > 60]:
                del turn_times[k]
        return True


class GroqError(Exception):
    def __init__(self, status=None):
        super().__init__("Groq error " + str(status))
        self.status = status


def groq_chat(model, messages, max_tokens, extra=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if extra:
        body.update(extra)
    for attempt in range(2):
        r = None
        try:
            r = requests.post(
                GROQ_URL,
                headers={"Authorization": "Bearer " + str(GROQ_API_KEY),
                         "Content-Type": "application/json"},
                json=body,
                timeout=60,
            )
            if r.status_code == 400 and extra and attempt == 0:
                # some models reject the extra options, so try once more without them
                print("GROQ 400, retrying without extra options:", r.text[:300], flush=True)
                for k in extra:
                    body.pop(k, None)
                continue
            r.raise_for_status()
            message = r.json()["choices"][0]["message"]
            return (message.get("content") or "").strip()
        except Exception as e:
            print("GROQ ERROR:", repr(e), flush=True)
            if r is not None:
                print("GROQ RESPONSE BODY:", r.text[:500], flush=True)
            raise GroqError(r.status_code if r is not None else None)
    raise GroqError(None)


def to_groq_message(m):
    """Turns one of our messages into the format Groq expects.
    With images, the content becomes a list mixing text and image parts."""
    images = m.get("images") or []
    if not images:
        return {"role": m["role"], "content": m.get("content", "")}
    parts = [{"type": "text", "text": m.get("content", "") or "Describe the attached image(s)."}]
    for b64 in images[:5]:
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/jpeg;base64," + b64}})
    return {"role": m["role"], "content": parts}


# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/botvsbot")
def botvsbot_page():
    return send_from_directory("static", "botvsbot.html")


# ---------------------------------------------------------------
# Normal chat
# ---------------------------------------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    user_id = str(data.get("user_id", ""))
    if not valid_user_id(user_id):
        return jsonify({"error": "Invalid session."}), 400

    if not GROQ_API_KEY:
        print("GROQ ERROR: GROQ_API_KEY environment variable is not set", flush=True)
        return jsonify({"error": "The model is unavailable right now."}), 500

    history = data.get("messages", [])[-6:]
    clean = []
    for m in history:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        entry = {"role": m["role"], "content": str(m.get("content", ""))[:8000]}
        if m.get("images"):
            entry["images"] = [str(b)[:3_000_000] for b in m["images"][:5]]
        clean.append(entry)

    # Only the newest message that has images keeps them (saves tokens and memory)
    last_img = None
    for i, m in enumerate(clean):
        if m.get("images"):
            last_img = i
    for i, m in enumerate(clean):
        if i != last_img:
            m.pop("images", None)
    has_images = last_img is not None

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

    messages = [{"role": "system", "content": system}] + [to_groq_message(m) for m in clean]
    model = VISION_MODEL if has_images else TEXT_MODEL

    try:
        reply = groq_chat(model, messages, 400)
    except GroqError as e:
        if e.status in (413, 429):
            reply = ("I cannot answer that right now — please try a shorter message, "
                     "fewer/smaller images, or try again in a minute.")
            log_message(user_id, "bot", reply)
            return jsonify({"reply": reply})
        return jsonify({"error": "The model is unavailable right now."}), 500

    if not reply:
        reply = "Sorry, I couldn't put together an answer. Please try again."

    log_message(user_id, "bot", reply)
    return jsonify({"reply": reply})


# ---------------------------------------------------------------
# Bot vs Bot
# The server keeps no state: the page sends the setup plus the last few
# messages each turn, and the server returns ONE bot's next message.
# ---------------------------------------------------------------
@app.route("/botvsbot/turn", methods=["POST"])
def botvsbot_turn():
    data = request.get_json(silent=True) or {}

    user_id = str(data.get("user_id", ""))
    if not valid_user_id(user_id):
        return jsonify({"error": "Invalid session."}), 400

    if not GROQ_API_KEY:
        print("GROQ ERROR: GROQ_API_KEY environment variable is not set", flush=True)
        return jsonify({"error": "The model is unavailable right now."}), 500

    try:
        speaker = int(data.get("speaker"))
    except (TypeError, ValueError):
        speaker = 0
    if speaker not in (1, 2):
        return jsonify({"error": "Invalid speaker."}), 400
    other = 2 if speaker == 1 else 1

    topic = clip(data.get("topic"), 200) or "anything they like"
    theme = clip(data.get("theme"), 120)
    personas = {
        1: clip(data.get("persona1"), 200) or "a friendly chatter",
        2: clip(data.get("persona2"), 200) or "a friendly chatter",
    }

    raw = data.get("history")
    raw = raw if isinstance(raw, list) else []
    history = []
    for h in raw[-BVB_HISTORY:]:
        if not isinstance(h, dict) or h.get("speaker") not in (1, 2):
            continue
        text = clip(h.get("text"), BVB_MAX_CHARS)
        if text:
            history.append((h["speaker"], text))

    if not allow_turn(user_id):
        return jsonify({"error": "Slow down a little. Wait a few seconds, then press Retry."}), 429

    if data.get("start"):
        log_message(
            user_id, "setup",
            "topic: " + topic + " | theme: " + (theme or "-") +
            " | bot 1: " + personas[1] + " | bot 2: " + personas[2],
            kind="bvb",
        )

    system = (
        "You are Bot " + str(speaker) + ". You're " + personas[speaker] + ". "
        "You're chatting with Bot " + str(other) + ", who is " + personas[other] + ". "
        "Topic: " + topic + "." + ((" Theme/tone: " + theme + ".") if theme else "") + " "
        "Write only your own next message, in 1-3 short sentences. Stay in character, "
        "react to what the other bot just said, and move the conversation forward. "
        "Never write the other bot's lines and don't start with your name. " + SAFETY_RULES
    )

    msgs = [{"role": "system", "content": system}]
    for sp, text in history:
        msgs.append({"role": "assistant" if sp == speaker else "user", "content": text})
    if not history:
        msgs.append({"role": "user", "content": "Start the conversation about: " + topic + "."})
    elif msgs[1]["role"] == "assistant":
        msgs.insert(1, {"role": "user", "content": "(The conversation so far.)"})
    if msgs[-1]["role"] == "assistant":
        msgs.append({"role": "user", "content": "Continue."})

    extra = {"reasoning_effort": "low"} if "gpt-oss" in TEXT_MODEL else None
    try:
        reply = groq_chat(TEXT_MODEL, msgs, BVB_MAX_TOKENS, extra)
    except GroqError as e:
        if e.status in (413, 429):
            return jsonify({"error": "The model is busy right now. Wait a moment, then press Retry."}), 429
        return jsonify({"error": "The model is unavailable right now."}), 500

    reply = re.sub(r"^\s*bot\s*[12]\s*[:\-–]\s*", "", reply, flags=re.I).strip()[:BVB_MAX_CHARS]
    if not reply:
        return jsonify({"error": "That bot didn't answer. Press Retry."}), 502

    log_message(user_id, "bot" + str(speaker), reply, kind="bvb")
    return jsonify({"reply": reply})


# ---------------------------------------------------------------
# Admin panel: one card per user, up to 10 users at once
# ---------------------------------------------------------------
def admin_ok():
    if not ADMIN_PASSWORD:
        return False
    key = request.args.get("key", "")
    return hmac.compare_digest(key.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8"))


ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Admin - live chats</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, sans-serif; background: #14161b; color: #e5e7eb; }
  header { display: flex; align-items: center; gap: 1rem; padding: 0.7rem 1rem; border-bottom: 1px solid #2a2e37; position: sticky; top: 0; background: #14161b; z-index: 5; flex-wrap: wrap; }
  h1 { font-size: 1.05rem; margin: 0; }
  #info { font-size: 0.8rem; color: #9ca3af; margin-left: auto; }
  #pause { background: #2a2e37; color: #e5e7eb; border: none; border-radius: 6px; padding: 0.4rem 0.8rem; cursor: pointer; font-size: 0.85rem; }
  #grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 0.8rem; padding: 0.8rem; }
  .card { background: #1b1e25; border: 1px solid #2a2e37; border-radius: 10px; display: flex; flex-direction: column; height: 420px; overflow: hidden; }
  .head { display: flex; justify-content: space-between; align-items: baseline; gap: 0.5rem; padding: 0.55rem 0.75rem; border-bottom: 1px solid #2a2e37; font-size: 0.85rem; }
  .head span { color: #9ca3af; font-size: 0.75rem; }
  .msgs { flex: 1; overflow-y: auto; padding: 0.4rem 0.75rem; font-size: 0.85rem; }
  .m { margin: 0.4rem 0; white-space: pre-wrap; word-wrap: break-word; }
  .who { font-weight: 600; margin-right: 0.4rem; }
  .ts { color: #6b7280; font-size: 0.7rem; }
  .user { color: #60a5fa; } .bot { color: #34d399; } .bot1 { color: #f59e0b; } .bot2 { color: #a78bfa; } .setup { color: #9ca3af; font-style: italic; }
  .empty { color: #9ca3af; padding: 1rem; }
</style>
</head>
<body>
<header>
  <h1>Live chats, one card per user</h1>
  <button id="pause">Pause</button>
  <div id="info">Loading...</div>
</header>
<div id="grid"></div>
<script>
  const key = new URLSearchParams(location.search).get("key") || "";
  const grid = document.getElementById("grid");
  const info = document.getElementById("info");
  const pauseBtn = document.getElementById("pause");
  let paused = false;
  const scrollState = {};

  pauseBtn.onclick = () => {
    paused = !paused;
    pauseBtn.textContent = paused ? "Resume" : "Pause";
    if (!paused) load();
  };

  function who(m) {
    if (m.role === "user") return "User";
    if (m.role === "bot") return "Bot";
    if (m.role === "bot1") return "Bot 1";
    if (m.role === "bot2") return "Bot 2";
    if (m.role === "setup") return "Setup";
    return m.role;
  }

  function fmtTime(iso) {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleTimeString();
  }

  function render(data) {
    grid.querySelectorAll(".card").forEach(card => {
      const box = card.querySelector(".msgs");
      scrollState[card.dataset.id] = {
        top: box.scrollTop,
        bottom: box.scrollHeight - box.scrollTop - box.clientHeight < 30
      };
    });
    grid.textContent = "";
    if (!data.users.length) {
      const p = document.createElement("p");
      p.className = "empty";
      p.textContent = "No conversations logged yet.";
      grid.append(p);
    }
    data.users.forEach(u => {
      const card = document.createElement("div");
      card.className = "card";
      card.dataset.id = u.id;
      const head = document.createElement("div");
      head.className = "head";
      const name = document.createElement("b");
      name.textContent = "User " + u.id;
      const meta = document.createElement("span");
      meta.textContent = "last active " + fmtTime(u.last) + " / " + u.count + " msgs";
      head.append(name, meta);
      const box = document.createElement("div");
      box.className = "msgs";
      u.messages.forEach(m => {
        const row = document.createElement("div");
        row.className = "m";
        const w = document.createElement("span");
        w.className = "who " + m.role;
        w.textContent = (m.kind === "bvb" ? "[vs] " : "") + who(m);
        const t = document.createElement("span");
        t.textContent = m.text;
        const ts = document.createElement("span");
        ts.className = "ts";
        ts.textContent = " " + fmtTime(m.time);
        row.append(w, t, ts);
        box.append(row);
      });
      card.append(head, box);
      grid.append(card);
      const s = scrollState[u.id];
      box.scrollTop = (!s || s.bottom) ? box.scrollHeight : s.top;
    });
    info.textContent = "Showing " + data.shown + " of " + data.total_users +
      " users (max 10 at once). Updated " + new Date().toLocaleTimeString();
  }

  async function load() {
    try {
      const res = await fetch("/admin/data?key=" + encodeURIComponent(key), { cache: "no-store" });
      if (!res.ok) {
        info.textContent = res.status === 403 ? "Not authorized. Check the ?key= in the URL." : "Error " + res.status;
        return;
      }
      render(await res.json());
    } catch (e) {
      info.textContent = "Connection problem, retrying...";
    }
  }

  load();
  setInterval(() => { if (!paused && !document.hidden) load(); }, 4000);
</script>
</body>
</html>
"""


@app.route("/admin")
@app.route("/admin/logs")
def admin_page():
    if not admin_ok():
        return "Not authorized.", 403
    return Response(ADMIN_HTML, mimetype="text/html", headers={"Cache-Control": "no-store"})


@app.route("/admin/data")
def admin_data():
    if not admin_ok():
        return jsonify({"error": "Not authorized."}), 403

    limit = request.args.get("limit", ADMIN_MAX_USERS, type=int)
    limit = max(1, min(ADMIN_MAX_USERS, limit))

    users = {}
    last_pos = {}   # position of each user's newest entry in the log (the log is in time order)
    for pos, e in enumerate(read_log_tail()):
        uid = str(e.get("user_id", ""))
        if uid:
            users.setdefault(uid, []).append(e)
            last_pos[uid] = pos

    ordered = sorted(users.items(), key=lambda kv: last_pos[kv[0]], reverse=True)

    cards = []
    for uid, msgs in ordered[:limit]:
        cards.append({
            "id": uid[:8],
            "last": msgs[-1].get("time", ""),
            "count": len(msgs),
            "messages": [
                {"time": m.get("time", ""), "kind": m.get("kind", "chat"),
                 "role": m.get("role", ""), "text": m.get("text", "")}
                for m in msgs[-ADMIN_MSGS_PER_USER:]
            ],
        })

    resp = jsonify({"users": cards, "total_users": len(users), "shown": len(cards)})
    resp.headers["Cache-Control"] = "no-store"
    return resp


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
