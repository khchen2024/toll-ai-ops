import contextlib, glob, logging, pty, os, re, subprocess
from collections import Counter
from logging.handlers import RotatingFileHandler
from fastapi import FastAPI, Request, HTTPException
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings


SITE_ID = os.getenv("SITE_ID", "UNKNOWN-SITE")
AUTH_TOKEN = os.environ["MCP_AUTH_TOKEN"]
LOG_DIR = os.getenv("LOG_DIR", "/data/logs")
PROXY_BIN = os.getenv("PROXY_BIN", "/runtime/bin")

BLOCKED_TOOLS = {"container_proxy", "start_lane", "start_remote_cmd"}

os.makedirs("/app/logs", exist_ok=True)
logger = logging.getLogger("site-mcp")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler("/app/logs/site_mcp.log", maxBytes=5_000_000, backupCount=3)
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)

mcp = MCPServer(f"toll-site-{SITE_ID}")

@mcp.tool()
def trace_vsn_raw(vsn: str) -> str:
    """Pulls verbatim raw log lines matching a VSN across all lane logs, sorted chronologically."""
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{2,64}", vsn):
        return "Error: Invalid VSN format."
    hits = []
    for path in sorted(glob.glob(f"{LOG_DIR}/**/*.log", recursive=True), key=os.path.getmtime, reverse=True)[:20]:
        fname = os.path.basename(path)
        with open(path, "r", errors="ignore") as f:
            for idx, line in enumerate(f, 1):
                if vsn in line:
                    hits.append((line.strip()[:30], f"[{fname}:{idx}] {line.rstrip()}"))
    if not hits:
        return f"No raw lines found for {vsn}."
    hits.sort(key=lambda x: x)
    return "\n".join(h for h in hits)[:6000]

@mcp.tool()
def scan_log_anomalies(max_files: int = 15, tail_kb: int = 512) -> str:
    """Scans the tail of recent lane logs for deduplicated WARN/ERROR/FATAL lines in <0.2s."""
    counts = Counter()
    samples = {}
    tail_bytes = tail_kb * 1024
    for path in sorted(glob.glob(f"{LOG_DIR}/**/*.log", recursive=True), key=os.path.getmtime, reverse=True)[:max_files]:
        fname = os.path.basename(path)
        size = os.path.getsize(path)
        with open(path, "r", errors="ignore") as f:
            if size > tail_bytes:
                f.seek(size - tail_bytes)
                f.readline()  # discard partial first line after seek
                line_label = "tail"
            else:
                line_label = None
            for idx, line in enumerate(f, 1):
                if any(lvl in line for lvl in ("ERROR", "WARN", "FATAL", "CRITICAL", "Exception")):
                    # Normalize hex IDs (010_00010000_M.jpg) and numbers so identical file errors collapse into 1 line!
                    sig = re.sub(r"[0-9a-fA-F]{4,}|\d+", "<N>", line.strip())[:160]
                    counts[sig] += 1
                    loc = f"{fname}:{line_label}" if line_label else f"{fname}:{idx}"
                    samples.setdefault(sig, f"[{loc}] {line.rstrip()[:240]}")
    if not counts:
        return "No WARN/ERROR entries found in recent log tails."
    return "\n".join(f"[{cnt}x] {samples[sig]}" for sig, cnt in counts.most_common(25))

@mcp.tool()
def read_log_window(filename: str, center_line: int, window: int = 40) -> str:
    """Reads verbatim raw lines before and after a target line number in a specific log file."""
    safe_name = os.path.basename(filename)
    matches = glob.glob(f"{LOG_DIR}/**/{safe_name}", recursive=True)
    if not matches:
        return f"File {safe_name} not found."
    start, end = max(1, center_line - window), center_line + window
    out = []
    with open(matches, "r", errors="ignore") as f:
        for i, line in enumerate(f, 1):
            if start <= i <= end:
                out.append(f"{i}: {line.rstrip()}")
            elif i > end:
                break
    return "\n".join(out)[:6000]

@mcp.tool()
def search_log_keyword(keyword: str, max_hits: int = 40) -> str:
    """Searches recent lane logs for a verbatim keyword, IP, tag ID, or error string."""
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{2,64}", keyword):
        return "Error: Invalid keyword format."
    hits = []
    for path in sorted(glob.glob(f"{LOG_DIR}/**/*.log", recursive=True), key=os.path.getmtime, reverse=True)[:15]:
        fname = os.path.basename(path)
        with open(path, "r", errors="ignore") as f:
            for idx, line in enumerate(f, 1):
                if keyword in line:
                    hits.append(f"[{fname}:{idx}] {line.rstrip()[:240]}")
                    if len(hits) >= max_hits:
                        return "\n".join(hits)
    return "\n".join(hits) if hits else f"No matches for '{keyword}'."

@mcp.tool()
def list_available_utilities() -> str:
    """Lists executable container-proxy utilities in PROXY_BIN on this toll site."""
    if not os.path.isdir(PROXY_BIN):
        return f"Proxy directory {PROXY_BIN} not mounted."
    tools = [
        f for f in sorted(os.listdir(PROXY_BIN))
        if f not in BLOCKED_TOOLS and os.access(os.path.join(PROXY_BIN, f), os.X_OK)
    ]
    return "\n".join(tools) if tools else "No executable utilities found."

@mcp.tool()
def run_site_utility(tool_name: str, args: str = "") -> str:
    """Executes an approved container-proxy diagnostic utility on this toll site under lane_admin."""
    safe_tool = os.path.basename(tool_name)
    if safe_tool in BLOCKED_TOOLS or safe_tool.startswith("start_"):
        return f"Error: '{safe_tool}' is restricted from remote execution."

    tool_path = os.path.join(PROXY_BIN, safe_tool)
    if not os.path.isfile(tool_path) or not os.access(tool_path, os.X_OK):
        return f"Error: Utility '{safe_tool}' not found or not executable."
    if args and not re.fullmatch(r"[A-Za-z0-9_.:/ =-]{1,128}", args):
        return "Error: Unsafe characters in arguments."

    logger.info("Executing utility: %s %s", safe_tool, args)
    cmd = [tool_path] + (args.split() if args else [])

    # Allocate a pseudo-TTY so `docker exec -it` inside container_proxy succeeds
    master_fd, slave_fd = pty.openpty()
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
        os.close(slave_fd)
        chunks = []
        while True:
            try:
                data = os.read(master_fd, 4096)
                if not data:
                    break
                chunks.append(data.decode("utf-8", errors="replace"))
            except OSError:
                break
        proc.wait(timeout=20)
        # Strip ANSI escape codes from TTY output for clean logs
        raw_out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", "".join(chunks)).strip()
        return raw_out[:6000] or "(Command completed with no output)"
    finally:
        os.close(master_fd)

# Build the MCP ASGI sub-app first so mcp.session_manager is initialized
#mcp_app = mcp.streamable_http_app(stateless_http=True)
mcp_app = mcp.streamable_http_app( stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "site_id": SITE_ID}

@app.middleware("http")
async def verify_token(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    if request.headers.get("Authorization") != f"Bearer {AUTH_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    return await call_next(request)

app.mount("/", mcp_app)

