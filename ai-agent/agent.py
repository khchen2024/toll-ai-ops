import asyncio, glob, json, logging, os, re, time, yaml, zipfile, httpx, httpx2, psycopg
import xml.etree.ElementTree as ET

from logging.handlers import RotatingFileHandler
from fastapi import FastAPI
from pydantic import BaseModel
from pypdf import PdfReader
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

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

def load_sites() -> dict:
    if not os.path.exists("/app/config/sites.yaml"):
        return {}
    with open("/app/config/sites.yaml") as f:
        return (yaml.safe_load(f) or {}).get("sites", {})

def get_embedding(text: str) -> list[float]:
    r = httpx.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text[:4000]}, timeout=30)
    r.raise_for_status()
    return r.json()["embedding"]

def init_db():
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id SERIAL PRIMARY KEY,
                source TEXT,
                kind TEXT,
                content TEXT UNIQUE,
                embedding vector(768)
            );
        """)

CODE_AND_TEXT_EXTS = (
            ".md", ".txt", ".log", ".yaml", ".yml", ".json", ".csv", ".xml",
                ".py", ".cpp", ".cc", ".cxx", ".c", ".hpp", ".h", ".sh", ".bash", ".sql", ".ini", ".conf"
                )

def extract_text_from_bytes(name: str, data: bytes) -> str:
    low = name.lower()
    # Skip build artifacts, binaries, and hidden git folders
    if any(skip in low for skip in ("/.git/", "/__pycache__/", "/build/", "/install/", "/node_modules/")):
        return ""
    if low.endswith(".pdf"):
        import io
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    if low.endswith(".docx"):
        import io
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        return "\n".join("".join(p.itertext()) for p in root.iter() if p.tag.endswith("}p"))
    if low.endswith(".pptx"):
        import io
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
        import io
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
    if low.endswith(CODE_AND_TEXT_EXTS):
        # Prefix source code lines with file:line numbers so log tracebacks match exact line numbers!
        lines = data.decode("utf-8", errors="ignore").splitlines()
        base = os.path.basename(name)
        return "\n".join(f"{base}:{i}: {line}" for i, line in enumerate(lines, 1))
    return ""

def ingest_docs():
    files = glob.glob("/app/docs/**/*.*", recursive=True)
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        for path in files:
            if not os.path.isfile(path):
                continue
            items = []
            if path.lower().endswith(".zip"):
                with zipfile.ZipFile(path) as z:
                    for member in z.namelist():
                        if not member.endswith("/"):
                            items.append((f"{os.path.basename(path)}:{member}", z.read(member)))
            else:
                with open(path, "rb") as f:
                    items.append((path, f.read()))

            for label, raw_bytes in items:
                text = extract_text_from_bytes(label, raw_bytes)
                if not text.strip():
                    continue
                chunks = [text[i:i+1200] for i in range(0, len(text), 1000) if text[i:i+1200].strip()]
                for chunk in chunks:
                    exists = conn.execute("SELECT 1 FROM knowledge_chunks WHERE content = %s", (chunk,)).fetchone()
                    if not exists:
                        emb = get_embedding(chunk)
                        conn.execute(
                            "INSERT INTO knowledge_chunks (source, kind, content, embedding) VALUES (%s, %s, %s, %s)",
                            (os.path.basename(label), "code" if label.lower().endswith((".cpp", ".py", ".sh", ".h", ".hpp")) else "manual", chunk, str(emb))
                        )

def search_knowledge(query: str, limit: int = 3, max_dist: float = 0.55) -> str:
    try:
        emb = get_embedding(query)
        with psycopg.connect(DB_URL) as conn:
            docs = conn.execute(
                """
                SELECT source, kind, content
                FROM knowledge_chunks
                WHERE kind != 'code' AND (embedding <=> %s::vector) < %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (str(emb), max_dist, str(emb), limit)
            ).fetchall()
            code = conn.execute(
                """
                SELECT source, kind, content
                FROM knowledge_chunks
                WHERE kind = 'code' AND (embedding <=> %s::vector) < %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (str(emb), max_dist, str(emb), limit)
            ).fetchall()
        rows = docs + code
        if not rows:
            return "None"
        return "\n---\n".join(f"[{kind.upper()} | {src}]\n{cnt}" for src, kind, cnt in rows)
    except Exception as e:
        return f"(Knowledge lookup skipped: {e})"

def save_resolution(summary: str):
    emb = get_embedding(summary)
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO knowledge_chunks (source, kind, content, embedding) VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            ("verified-resolution", "playbook", summary, str(emb))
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
    for _ in range(15):
        try:
            init_db()
            ingest_docs()
            logger.info("Database initialized and docs indexed.")
            break
        except Exception:
            time.sleep(2)

@app.get("/health")
def health():
    return {"status": "ok", "sites": list(load_sites().keys())}

@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": "toll-ops-agent", "object": "model"}]}

class ChatRequest(BaseModel):
    model: str = "toll-ops-agent"
    messages: list[dict]

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_msg = req.messages[-1]["content"]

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
                    json={"model": MODEL_NAME, "messages": [{"role": "user", "content": prompt}], "options": {"temperature": 0}, "stream": False}
                )
                analysis = resp.json().get("message", {}).get("content", "")
            combined = f"{analysis}\n\n--- RAW SCANS ---\n{combined}"

        return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": combined}, "finish_reason": "stop"}]}


    sites = list(load_sites().keys())
    kb_context = search_knowledge(user_msg)
    system_prompt = (
        "You are a raw-log retrieval router for toll lane engineers.\n"
        "RULES:\n"
        "1. NEVER paraphrase, rewrite, or summarize log lines.\n"
        "2. Output verbatim raw tool output inside a single ```text block.\n"
        "3. Below the code block, add at most 2 terse bullet lines noting any matching manual/ICD rule or past fix (or 'Manual match: None').\n"
        "4. No greetings, no Markdown tables, no conversational filler.\n\n"
        f"Configured sites: {sites}\nContext:\n{kb_context}"
    )

    messages = [{"role": "system", "content": system_prompt}] + req.messages

    async with httpx2.AsyncClient(timeout=180) as client:
        for _ in range(5):
            resp = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": MODEL_NAME, "messages": messages, "tools": TOOLS_SCHEMA, "options": {"temperature": 0}, "stream": False, }
            )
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

#            for tc in msg["tool_calls"]:
#                fn_name = tc["function"]["name"]
#                fn_args = tc["function"]["arguments"]
#                if isinstance(fn_args, str):
#                    fn_args = json.loads(fn_args)
#                site_id = fn_args.pop("site_id", "")
#                tool_out = await call_remote_mcp(site_id, fn_name, fn_args)
#                messages.append({"role": "tool", "content": tool_out})

#            for tc in msg["tool_calls"]:
#                fn_args = tc["function"]["arguments"]
#                if isinstance(fn_args, str):
#                    fn_args = json.loads(fn_args)
#                site_id = fn_args.get("site_id", "")
#                tool_name = fn_args.get("tool_name", "")
#                raw_inner = fn_args.get("args_json", "{}")
#                inner_args = json.loads(raw_inner) if isinstance(raw_inner, str) else raw_inner
#                tool_out = await call_remote_mcp(site_id, tool_name, inner_args)
#                messages.append({"role": "tool", "content": tool_out})

    return {"id": "chatcmpl-local", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Max tool steps reached."}, "finish_reason": "stop"}]}

