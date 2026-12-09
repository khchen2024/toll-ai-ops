import asyncio, glob, io, json, logging, os, re, tarfile, time, yaml, zipfile, httpx, httpx2, psycopg
import xml.etree.ElementTree as ET
import threading

from logging.handlers import RotatingFileHandler
from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pypdf import PdfReader
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from langdetect import detect


OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5:14b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DB_URL = os.environ["DATABASE_URL"]
MCP_TOKEN = os.environ["MCP_AUTH_TOKEN"]

os.makedirs("/app/logs", exist_ok=True)
logger = logging.getLogger("ai-agent")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler("/app/logs/ai_agent.log", maxBytes=10_000_000, backupCount=5)
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)

app = FastAPI()

# Per-session state so parallel web users + CLI toll-ask never overwrite each other's /good, /bad, /fix context
USER_STATE: dict[str, dict] = {}

def get_session(sid: str) -> dict:
    return USER_STATE.setdefault(sid, {"used_ids": [], "query": "", "answer": "", "was_bad": False})

@app.get("/")
async def web_ui():
    return FileResponse("/app/index.html")

@app.get("/brief")
async def executive_brief():
    return FileResponse("/app/brief.html", headers={"Cache-Control": "no-store"})

def load_sites() -> dict:
    if not os.path.exists("/app/config/sites.yaml"):
        return {}
    with open("/app/config/sites.yaml") as f:
        return (yaml.safe_load(f) or {}).get("sites", {})

def get_embedding(text: str) -> list[float]:
    r = httpx.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text[:4000]}, timeout=30)
    r.raise_for_status()
    return r.json()["embedding"]

CODE_AND_TEXT_EXTS = (
    ".md", ".txt", ".log", ".yaml", ".yml", ".json", ".csv", ".xml",
    ".py", ".cpp", ".cc", ".cxx", ".c", ".hpp", ".h", ".sh", ".bash",
    ".sql", ".ini", ".conf", ".msg", ".srv"
)

def init_db():
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id SERIAL PRIMARY KEY,
                source TEXT,
                kind TEXT,
                status TEXT DEFAULT 'verified',
                content TEXT UNIQUE,
                trust_score INT DEFAULT 1,
                usage_count INT DEFAULT 0,
                last_used_at TIMESTAMPTZ DEFAULT NOW(),
                embedding vector(1024)
            );
        """)
        conn.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'verified';")
        conn.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS trust_score INT DEFAULT 1;")
        conn.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS usage_count INT DEFAULT 0;")
        conn.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS last_used_at TIMESTAMPTZ DEFAULT NOW();")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS qa_cache (
                question TEXT PRIMARY KEY,
                answer TEXT,
                chunk_ids INT[],
                embedding vector(1024),
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        conn.execute("ALTER TABLE qa_cache ADD COLUMN IF NOT EXISTS embedding vector(1024);")
        conn.execute("ALTER TABLE qa_cache ADD COLUMN IF NOT EXISTS lang TEXT DEFAULT 'en';")


def ingest_docs():
    files = [p for p in glob.glob("/app/docs/**/*", recursive=True) if os.path.isfile(p)]
    current_paths = set(files)

    with psycopg.connect(DB_URL, autocommit=True) as conn:
        # 1. Remove chunks from files deleted out of /app/docs
        known = dict(conn.execute("SELECT path, mtime FROM doc_manifest").fetchall())
        for old_path in set(known) - current_paths:
            conn.execute("DELETE FROM knowledge_chunks WHERE source LIKE %s", (f"{os.path.basename(old_path)}%",))
            conn.execute("DELETE FROM doc_manifest WHERE path = %s", (old_path,))

        # 2. Only parse & embed files whose mtime or size changed
        for path in files:
            st = os.stat(path)
            row = conn.execute("SELECT mtime, size FROM doc_manifest WHERE path = %s", (path,)).fetchone()
            if row and row[0] == st.st_mtime and row[1] == st.st_size:
                continue  # Unchanged: skip in <1ms!

            # File is new or modified: purge stale chunks for this file first
            conn.execute("DELETE FROM knowledge_chunks WHERE source LIKE %s", (f"{os.path.basename(path)}%",))

            norm = path.replace("\\", "/")
            is_code_folder = "/src/" in norm or "/code/" in norm or os.path.basename(path).upper().startswith("SRC.")

            items = []
            if path.lower().endswith(".zip"):
                with zipfile.ZipFile(path) as z:
                    for member in z.namelist():
                        if not member.endswith("/"):
                            items.append((f"{os.path.basename(path)}:{member}", z.read(member)))
            elif path.lower().endswith((".tgz", ".tar.gz")):
                with tarfile.open(path, "r:gz") as tf:
                    for member in tf.getmembers():
                        if member.isfile():
                            fobj = tf.extractfile(member)
                            if fobj:
                                items.append((f"{os.path.basename(path)}:{member.name}", fobj.read()))
            else:
                with open(path, "rb") as f:
                    items.append((path, f.read()))

            for label, raw_bytes in items:
                if is_code_folder and len(raw_bytes) > 512_000:
                    continue
                text = extract_text_from_bytes(label, raw_bytes)
                if not text.strip():
                    continue
                kind = "code" if is_code_folder else "manual"
                chunks = [text[i:i+1200] for i in range(0, len(text), 1000) if text[i:i+1200].strip()]
                for chunk in chunks:
                    emb = get_embedding(chunk)
                    conn.execute(
                        """
                        INSERT INTO knowledge_chunks (source, kind, content, trust_score, embedding)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (content) DO NOTHING
                        """,
                        (os.path.basename(label), kind, chunk, 1, str(emb))
                    )

            conn.execute(
                """
                INSERT INTO doc_manifest (path, mtime, size) VALUES (%s, %s, %s)
                ON CONFLICT (path) DO UPDATE SET mtime = EXCLUDED.mtime, size = EXCLUDED.size
                """,
                (path, st.st_mtime, st.st_size)
            )


def extract_text_from_bytes(name: str, data: bytes) -> str:
    low = name.lower()
    if any(skip in low for skip in ("/.git/", "/__pycache__/", "/build/", "/install/", "/node_modules/")):
        return ""
    if low.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    if low.endswith(".docx"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        return "\n".join("".join(p.itertext()) for p in root.iter() if p.tag.endswith("}p"))
    if low.endswith(".pptx"):
        slides = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            sfiles = sorted(
                [n for n in z.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")],
                key=lambda s: int(re.search(r"slide(\d+)\.xml", s).group(1))
            )
            for idx, sname in enumerate(sfiles, 1):
                root = ET.fromstring(z.read(sname))
                txt = " ".join(t.strip() for t in root.itertext() if t.strip())
                if txt:
                    slides.append(f"[Slide {idx}] {txt}")
        return "\n".join(slides)
    if low.endswith(".xlsx"):
        out = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            strings = []
            if "xl/sharedStrings.xml" in z.namelist():
                sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
                strings = ["".join(si.itertext()) for si in sroot.iter() if si.tag.endswith("}si")]
            for sname in sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
                out.append(f"[{os.path.basename(sname)}]")
                wroot = ET.fromstring(z.read(sname))
                for row in wroot.iter():
                    if row.tag.endswith("}row"):
                        vals = []
                        for c in row:
                            if c.tag.endswith("}c"):
                                t = c.attrib.get("t", "")
                                v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                                if v_el is not None and v_el.text is not None:
                                    vals.append((strings[int(v_el.text)] if t == "s" else v_el.text).strip())
                        if vals:
                            out.append(" | ".join(vals))
        return "\n".join(out)
    if low.endswith((".html", ".htm")):
        raw = data.decode("utf-8", errors="ignore")
        clean = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", clean)).strip()
    if low.endswith(CODE_AND_TEXT_EXTS) or os.path.basename(name) == "CMakeLists.txt":
        lines = data.decode("utf-8", errors="ignore").splitlines()
        base = os.path.basename(name)
        return "\n".join(f"{base}:{i}: {line}" for i, line in enumerate(lines, 1))
    return ""

                    #ORDER BY embedding <=> %s::vector ASC

def search_knowledge(query: str, sid: str = "cli", limit: int = 2, max_dist: float = 0.72) -> str:
    try:
        emb = get_embedding(query)
        ACRO = {"DVAS", "AVI", "VES", "TSSI", "NTP", "PTP", "VSN", "OCR", "RFID", "STAR"}
        found_acros = [a for a in ACRO if re.search(rf"\b{a}\b|(?<![A-Za-z]){a}(?![A-Za-z])", query, re.IGNORECASE)]
        identifiers = re.findall(r"[A-Za-z_][A-Za-z0-9_.:-]{3,}", query)
        stop = {"Why", "does", "throw", "what", "manual", "about", "connection", "recovery", "error", "file", "descriptor"}
        specific = [w for w in identifiers if w not in stop and ("_" in w or ":" in w)]
        generic = [w for w in identifiers if w not in stop and ("." in w or w[0].isupper())]
        kw = (specific + generic)[0] if (specific or generic) else None

        with psycopg.connect(DB_URL, autocommit=True) as conn:
            exact = []
            if kw:
                exact = conn.execute(
                    """
                    SELECT id, source, kind, content, trust_score
                    FROM knowledge_chunks
                    WHERE content ILIKE %s
                    ORDER BY (embedding <=> %s::vector) - (trust_score * 0.03) ASC, id ASC
                    LIMIT %s
                    """,
                    (f"%{kw}%", str(emb), limit)
                ).fetchall()

            # 1. Verified engineer playbooks (approved via /approve)
            playbooks = conn.execute(
                """
                SELECT id, source, kind, content, trust_score
                FROM knowledge_chunks
                WHERE kind = 'playbook' AND status = 'verified' AND trust_score >= 0 AND (embedding <=> %s::vector) < %s
                ORDER BY (embedding <=> %s::vector) - (LEAST(trust_score, 5) * 0.03) ASC, id ASC
                LIMIT %s
                """,
                (str(emb), max_dist, str(emb), limit)
            ).fetchall()

            # 2. Manuals, design docs, ICDs, PowerPoints
            manuals = conn.execute(
                """
                SELECT id, source, kind, content, trust_score
                FROM knowledge_chunks
                WHERE kind = 'manual' AND (embedding <=> %s::vector) < %s
                ORDER BY (embedding <=> %s::vector) - (LEAST(trust_score, 5) * 0.03) ASC, id ASC
                LIMIT %s
                """,
                (str(emb), max_dist, str(emb), limit)
            ).fetchall()

            # 3. Source code chunks (SRC.tgz)
            code = conn.execute(
                """
                SELECT id, source, kind, content, trust_score
                FROM knowledge_chunks
                WHERE kind = 'code' AND (embedding <=> %s::vector) < %s
                ORDER BY embedding <=> %s::vector ASC, id ASC
                LIMIT %s
                """,
                (str(emb), max_dist, str(emb), limit)
            ).fetchall()

            seen, rows = set(), []
            for bucket in (exact[:1], playbooks[:1], manuals[:1], code[:1]):
                for r in bucket:
                    if r[0] not in seen:
                        seen.add(r[0])
                        rows.append(r)

            st = get_session(sid)
            st["used_ids"] = [r[0] for r in rows]
            if st["used_ids"]:
               conn.execute(
                  "UPDATE knowledge_chunks SET usage_count = usage_count + 1, last_used_at = NOW() WHERE id = ANY(%s)",
                 (st["used_ids"],)
               )
        if not rows:
            return "None"
        return "\n---\n".join(f"[{kind.upper()} | {src}]\n{cnt[:700]}" for _, src, kind, cnt, _ in rows)
    except Exception as e:
        return f"(Knowledge lookup skipped: {e})"


def save_resolution(summary: str, trust: int = 2):
    emb = get_embedding(summary)
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO knowledge_chunks (source, kind, content, trust_score, embedding)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (content) DO UPDATE SET trust_score = knowledge_chunks.trust_score + 1, last_used_at = NOW()
            """,
            ("verified-resolution", "playbook", summary, trust, str(emb))
        )


def ingest_url(url: str) -> int:
    r = httpx.get(url, follow_redirects=True, timeout=30)
    r.raise_for_status()
    # Strip script/style blocks and HTML tags into clean text
    clean = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", r.text, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<[^>]+>", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    chunks = [clean[i:i+1200] for i in range(0, len(clean), 1000) if clean[i:i+1200].strip()]
    added = 0
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        for chunk in chunks:
            exists = conn.execute("SELECT 1 FROM knowledge_chunks WHERE content = %s", (chunk,)).fetchone()
            if not exists:
                emb = get_embedding(chunk)
                conn.execute(
                    "INSERT INTO knowledge_chunks (source, kind, content, embedding) VALUES (%s, %s, %s, %s)",
                    (url, "web", chunk, str(emb))
                )
                added += 1
    return added


async def call_remote_mcp(site_id: str, tool_name: str, arguments: dict) -> str:
    sites = load_sites()
    target = sites.get(site_id)

    # 1. If user passed a raw IP or hostname directly (e.g., @10.34.133.199)
    if not target and re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,3}){3}", site_id):
        target = site_id

    # 2. If user passed a partial site name (e.g., @CROFTON or @105)
    if not target:
        matches = [(k, v) for k, v in sites.items() if site_id.lower() in k.lower() or site_id in str(v)]
        if len(matches) == 1:
            site_id, target = matches.pop(0)
        elif len(matches) > 1:
            return f"Ambiguous site '{site_id}', matches: {[k for k, _ in matches]}"


    if not target:
        return f"Unknown site '{site_id}'. Configured sites: {list(sites.keys())}"

    url = target if target.startswith("http") else f"http://{target}:8001/mcp"
    logger.info("Calling %s.%s(%s) -> %s", site_id, tool_name, arguments, url)
    headers = {"Authorization": f"Bearer {MCP_TOKEN}"}
    try:
        async with httpx2.AsyncClient(headers=headers, timeout=30) as http_client:
            async with streamable_http_client(url, http_client=http_client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)
                    return "\n".join(c.text for c in result.content if hasattr(c, "text"))
    except Exception as e:
        logger.error("MCP call failed on %s: %s", site_id, e)
        return f"Error calling {tool_name} on {site_id}: {e}"


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_available_utilities",
            "description": "List executable container-proxy diagnostic utilities on a production toll site.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": "Exact site ID from configured sites"}
                },
                "required": ["site_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "scan_log_anomalies",
            "description": "Scan recent lane logs on a toll site for deduplicated WARN/ERROR/FATAL lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": "Exact site ID from configured sites"}
                },
                "required": ["site_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "trace_vsn_raw",
            "description": "Pull verbatim raw log lines matching a VSN across all logs on a toll site.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": "Exact site ID"},
                    "vsn": {"type": "string", "description": "Vehicle Sequence Number"}
                },
                "required": ["site_id", "vsn"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_log_keyword",
            "description": "Search recent lane logs on a toll site for a verbatim keyword, IP, or error string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": "Exact site ID"},
                    "keyword": {"type": "string", "description": "Search string"}
                },
                "required": ["site_id", "keyword"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_site_utility",
            "description": "Run an approved container-proxy diagnostic utility on a toll site.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": "Exact site ID"},
                    "tool_name": {"type": "string", "description": "Utility name from list_available_utilities"},
                    "args": {"type": "string", "description": "Optional space-separated arguments"}
                },
                "required": ["site_id", "tool_name"]
            }
        }
    }
]

@app.on_event("startup")
def startup():
    def _bg_init():
        for _ in range(15):
            try:
                init_db()
                ingest_docs()
                logger.info("Database initialized and docs indexed.")
                break
            except Exception as e:
                logger.warning("Startup init retry: %s", e)
                time.sleep(2)
    threading.Thread(target=_bg_init, daemon=True).start()

@app.get("/health")
def health():
    return {"status": "ok", "sites": list(load_sites().keys())}

@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": "toll-ops-agent", "object": "model"}]}

class ChatRequest(BaseModel):
    model: str = "toll-ops-agent"
    messages: list[dict]
    
def detect_lang(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if text.isascii():
        return "en"
    try:
        return detect(text)
    except Exception:
        return "en"

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest, x_session_id: str = Header(default="cli")):

    lang_directive = "\n\n[IMPORTANT: Detect the exact language of the user's question above and respond strictly in that same language, keeping code symbols, filenames, and commands verbatim.]"
    st = get_session(x_session_id)
    user_msg = req.messages[-1]["content"]
    q_clean = user_msg.strip()
    q_low = q_clean.lower()

    if user_msg.strip().startswith("/learn "):
        lesson = user_msg.strip()[7:].strip()
        save_resolution(lesson)
        reply = f"SAVED PLAYBOOK:\n{lesson}"
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}

    if user_msg.strip().startswith("/learn-url "):
        target_url = user_msg.strip()[11:].strip()
        count = ingest_url(target_url)
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"INDEXED {count} CHUNKS FROM: {target_url}"}, "finish_reason": "stop"}]}

    if user_msg.strip() == "/reindex":
          ingest_docs()
          return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "REINDEXED /app/docs"}, "finish_reason": "stop"}]}
      
    # /good -> boost trust_score (+1) on chunks used in the last answer
    if q_low == "/good":
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            if st["used_ids"]:
                conn.execute("UPDATE knowledge_chunks SET trust_score = trust_score + 1, last_used_at = NOW() WHERE id = ANY(%s)", (st["used_ids"],))
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Verified (+1 trust on {len(st['used_ids'])} chunks)."}, "finish_reason": "stop"}]}


    # /bad -> penalize trust_score (-2), evict from qa_cache, and arm st["was_bad"] for /fix
    if q_low == "/bad":
        st["was_bad"] = True
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            if st["used_ids"]:
                conn.execute("UPDATE knowledge_chunks SET trust_score = trust_score - 2 WHERE id = ANY(%s)", (st["used_ids"],))
            if st["query"]:
                conn.execute("DELETE FROM qa_cache WHERE question = %s", (st["query"],))
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Marked bad (-2 trust) and evicted from cache. Run '/fix <correct resolution>' to save the true fix."}, "finish_reason": "stop"}]}

    # /fix <resolution> -> pairs with st["query"] only if preceded by /bad; otherwise saves standalone rule
    if q_low.startswith("/fix "):
        fix_text = q_clean[5:].strip()
        entry = f"Symptom: {st['query']}\nVerified Fix: {fix_text}" if (st["was_bad"] and st["query"]) else fix_text
        st["was_bad"] = False
        emb = get_embedding(entry)
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            conn.execute(
                "INSERT INTO knowledge_chunks (source, kind, status, content, trust_score, embedding) VALUES (%s, 'playbook', 'pending_review', %s, 2, %s) ON CONFLICT (content) DO NOTHING",
                ("engineer-fix", entry, str(emb))
            )
            if st["query"]:
                conn.execute("DELETE FROM qa_cache WHERE question = %s", (st["query"],))
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Saved candidate playbook (pending weekly review):\n{entry}"}, "finish_reason": "stop"}]}

    # /consolidate -> prune dead notes & export pending_review.md into /app/logs/pending_review.md
    if q_low == "/consolidate":
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            pruned = conn.execute("DELETE FROM knowledge_chunks WHERE kind = 'playbook' AND trust_score <= 0 AND last_used_at < NOW() - INTERVAL '30 days'").rowcount
            pending = conn.execute("SELECT id, content, trust_score FROM knowledge_chunks WHERE status = 'pending_review' ORDER BY id ASC").fetchall()
        md_lines = ["# Pending Playbook Review (Run `/approve <id>` or `/reject <id>`)\n"]
        for pid, pcnt, pscore in pending:
            md_lines.append(f"## ID {pid} (trust={pscore})\n```text\n{pcnt}\n```\n")
        review_path = "/app/logs/pending_review.md"
        with open(review_path, "w") as f:
            f.write("\n".join(md_lines) if pending else "# No pending items for review.\n")
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Consolidated: pruned {pruned} stale notes; {len(pending)} items ready in /opt/ai-stack/logs/pending_review.md"}, "finish_reason": "stop"}]}

    # /pending -> list all unreviewed candidate playbooks directly in terminal output
    if q_low == "/pending":
        with psycopg.connect(DB_URL) as conn:
            pending = conn.execute(
                "SELECT id, content, trust_score FROM knowledge_chunks WHERE status = 'pending_review' ORDER BY id ASC"
            ).fetchall()
        if not pending:
            msg_out = "No pending playbooks for review."
        else:
            lines = ["Pending Playbooks (Run `/approve <id...>` or `/reject <id...>`):"]
            for pid, pcnt, pscore in pending:
                lines.append(f"\n--- ID {pid} (trust={pscore}) ---\n{pcnt}")
            msg_out = "\n".join(lines)
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": msg_out}, "finish_reason": "stop"}]}

    # /approve <id...> -> promote one or more IDs to 'verified'
    if q_low.startswith("/approve "):
        ids = [int(x) for x in q_clean.split()[1:] if x.isdigit()]
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            conn.execute(
                "UPDATE knowledge_chunks SET status = 'verified', trust_score = GREATEST(trust_score, 3) WHERE id = ANY(%s)",
                (ids,)
            )
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Approved playbook IDs {ids} -> status='verified'."}, "finish_reason": "stop"}]}

    # /reject <id...> -> delete one or more rejected IDs
    if q_low.startswith("/reject "):
        ids = [int(x) for x in q_clean.split()[1:] if x.isdigit()]
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            conn.execute("DELETE FROM knowledge_chunks WHERE id = ANY(%s)", (ids,))
        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Deleted rejected playbook IDs {ids}."}, "finish_reason": "stop"}]}

    # Fast path: "@<site_id|all> <action> [args]"
    # Examples:
    #   @LAM-105-CROFTON-PZC chk
    #   @all anomalies
    #   @all patterns          <-- sweeps all sites in 0.3s, then asks Qwen to group shared patterns!
    #   @all vsn 104928
    if user_msg.strip().startswith("@"):
        parts = user_msg.strip()[1:].split()
        target = parts[0]
        action = parts[1] if len(parts) > 1 else "anomalies"
        extra_args = " ".join(parts[2:])

        all_sites = list(load_sites().keys())
        target_sites = all_sites if target.lower() == "all" else [target]

        async def run_one(sid: str) -> str:
            if action in ("anomalies", "errors", "patterns"):
                out = await call_remote_mcp(sid, "scan_log_anomalies", {})
            elif action in ("list", "utils", "utilities"):
                out = await call_remote_mcp(sid, "list_available_utilities", {})
            elif action == "vsn" and extra_args:
                out = await call_remote_mcp(sid, "trace_vsn_raw", {"vsn": extra_args})
            elif action == "grep" and extra_args:
                out = await call_remote_mcp(sid, "search_log_keyword", {"keyword": extra_args})
            else:
                out = await call_remote_mcp(sid, "run_site_utility", {"tool_name": action, "args": extra_args})
            return f"=== {sid} ===\n{out}"

        results = await asyncio.gather(*(run_one(s) for s in target_sites))
        combined = "\n\n".join(results)

        # If user asked "@all patterns", pass the collected anomalies to Qwen once to spot fleet-wide patterns
        if action == "patterns":
            prompt = (
                "Analyze these raw anomaly scans across toll sites. "
                "Group identical/shared errors across sites first, then list site-specific outliers. Be terse, no filler:\n\n"
                f"{combined[:12000]}"
            )
            async with httpx2.AsyncClient(timeout=180) as client:
                resp = await client.post(
                    f"{OLLAMA_URL}/api/chat",
                    json={"model": MODEL_NAME, "messages": [{"role": "user", "content": prompt}], "options": {"temperature": 0.0, "repeat_penalty": 1.15, "num_ctx": 8192, "num_predict": 1024}, "stream": False}
                )
                analysis = resp.json().get("message", {}).get("content", "")
            combined = f"{analysis}\n\n--- RAW SCANS ---\n{combined}"

        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": combined}, "finish_reason": "stop"}]}


    sites = list(load_sites().keys())
    q_lang = detect_lang(q_clean)
    q_emb = get_embedding(q_clean)
    with psycopg.connect(DB_URL) as conn:
        cached = conn.execute(
            """
            SELECT answer FROM qa_cache
            WHERE lang = %s AND (question = %s OR (embedding IS NOT NULL AND (embedding <=> %s::vector) < 0.25))
            ORDER BY (question = %s) DESC, (embedding <=> %s::vector) ASC
            LIMIT 1
            """,
            (q_lang, q_clean, str(q_emb), q_clean, str(q_emb))
        ).fetchone()
        if cached:
            return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"[CACHED]\n{cached[0]}"}, "finish_reason": "stop"}]}

    kb_context = search_knowledge(user_msg, sid=x_session_id)
    system_prompt = (
        "You are a toll lane engineering assistant and raw-log retrieval router.\n"
        "RULES:\n"
        "1. Always respond in the exact same language as the user's question (e.g., Chinese if asked in Chinese, Spanish if asked in Spanish), while keeping exact code symbols, filenames, commands, and log lines verbatim.\n"
        "2. NEVER paraphrase, rewrite, or summarize raw log lines.\n"
        "3. When quoting raw logs or code snippets, put them inside a ```text block.\n"
        "4. Cite the exact [MANUAL | filename] and [CODE | filename:line] sources provided in Context. "
            "Only say 'Manual match: None' if no [MANUAL] block appears in Context.\n"
        "5. Be concise and technical. No greetings or conversational filler.\n\n"
        f"Configured sites: {sites}\nContext:\n{kb_context}"
    )

    LANG_NAMES = {
        "en": "English",
        "zh": "Chinese (中文)",
        "es": "Spanish (Español)",
        "fr": "French (Français)",
        "de": "German (Deutsch)",
        "ja": "Japanese (日本語)",
        "ko": "Korean (한국어)",
    }
    target_lang = LANG_NAMES.get(q_lang, q_lang)
    lang_directive = f"\n\n[CRITICAL INSTRUCTION: You MUST write your entire response strictly in {target_lang}, regardless of what language appears in the Context snippets above. Keep code symbols, filenames, and commands verbatim.]"

    messages = [{"role": "system", "content": system_prompt}] + req.messages[:-1] + [
        {"role": "user", "content": user_msg + lang_directive}
    ]

    mentions_site = any(s.lower() in user_msg.lower() for s in sites) or any( w in user_msg.lower() for w in ("site", "lane", "plaza", "utility", "utilities", "anomalies", "vsn"))
    payload = {
                "model": MODEL_NAME,
                "messages": messages,
                "options": {"temperature": 0.15, "repeat_penalty": 1.15, "num_ctx": 4096, "num_predict": 300},
                "stream": False,
    }
    if mentions_site:
        payload["tools"] = TOOLS_SCHEMA

    async with httpx2.AsyncClient(timeout=240) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            data = resp.json()
            logger.info("Ollama reply: %s", json.dumps(data)[:1500])
            if resp.status_code != 200 or "error" in data:
                err = data.get("error", resp.text)
                logger.error("Ollama error (%s): %s", resp.status_code, err)
                return {
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Ollama error: {err}"}, "finish_reason": "stop"}]
                }
            msg = data.get("message",{})
            messages.append(msg)

            # Fallback: catch raw JSON tool call leaked into content
            if not msg.get("tool_calls") and '"name"' in msg.get("content", "") and '"arguments"' in msg.get("content", ""):
                m = re.search(r'\{.*"name"\s*:\s*"[^"]+".*"arguments"\s*:\s*\{.*\}.*\}', msg["content"], re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    msg["tool_calls"] = [{"function": {"name": parsed["name"], "arguments": parsed["arguments"]}}]


            if not msg.get("tool_calls"):
                ans = msg.get("content", "")
                st["query"] = q_clean
                st["answer"] = ans
                with psycopg.connect(DB_URL, autocommit=True) as conn:
                     conn.execute(
                    """
                    INSERT INTO qa_cache (question, lang, answer, chunk_ids, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (question) DO UPDATE SET lang = EXCLUDED.lang, answer = EXCLUDED.answer, embedding = EXCLUDED.embedding
                    """,
                    (q_clean, q_lang, ans, st["used_ids"], str(q_emb))
                )
                return {
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": msg.get("content", "")}, "finish_reason": "stop"}]
                }

            for tc in msg["tool_calls"]:
                fn_name = tc["function"]["name"]
                fn_args = tc["function"]["arguments"]
                if isinstance(fn_args, str):
                    fn_args = json.loads(fn_args)
                site_id = fn_args.pop("site_id", "")
                tool_out = await call_remote_mcp(site_id, fn_name, fn_args)

                show_kb = fn_name != "list_available_utilities" and kb_context and kb_context != "None"
                footer = f"\n\n--- KB / Playbook Matches ---\n{kb_context}" if show_kb else ""
                final_text = f"[{site_id} -> {fn_name}]\n{tool_out}{footer}"
                return {
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": final_text}, "finish_reason": "stop"}]
                }

    return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Max tool steps reached."}, "finish_reason": "stop"}]}

