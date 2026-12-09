import hashlib, hmac, ipaddress, json, logging, os, re, secrets, time, httpx, yaml
from fastapi import FastAPI, Form, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [GATEWAY] %(levelname)s %(message)s")
logger = logging.getLogger("ai-gateway")

app = FastAPI()
BACKEND = os.getenv("BACKEND_URL", "http://ai-agent:8000")
USERS_FILE = "/app/config/users.yaml"
COOKIE_SECRET = os.getenv("MCP_AUTH_TOKEN", "toll-ai-gateway-secret").encode()
ADMIN_CMDS = ("/reindex", "/learn", "/pending", "/consolidate", "/approve", "/reject")

LOGIN_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Sign In — Toll AI Copilot</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 28px 32px; width: 320px; box-shadow: 0 10px 25px rgba(0,0,0,0.4); }
  h2 { margin: 0 0 6px 0; color: #38bdf8; font-size: 18px; }
  p { margin: 0 0 18px 0; color: #94a3b8; font-size: 12px; }
  label { display: block; font-size: 12px; color: #cbd5e1; margin-bottom: 4px; }
  input { width: 100%; box-sizing: border-box; background: #0f172a; color: #fff; border: 1px solid #475569; border-radius: 6px; padding: 9px 10px; margin-bottom: 14px; font-size: 14px; }
  button { width: 100%; background: #0284c7; color: #fff; border: none; border-radius: 6px; padding: 10px; font-weight: 600; font-size: 14px; cursor: pointer; }
  button:hover { background: #0369a1; }
  .err { background: #450a0a; border: 1px solid #991b1b; color: #fca5a5; padding: 8px 10px; border-radius: 6px; font-size: 12px; margin-bottom: 14px; }
</style></head><body>
<form class="card" method="post" action="/login" autocomplete="on">
  <h2>Toll AI Operations Copilot</h2>
  <p>Sign in with your assigned engineering account</p>
  {ERR}
  <label for="username">Username</label>
  <input id="username" name="username" type="text" autocomplete="username" required autofocus>
  <label for="password">Password</label>
  <input id="password" name="password" type="password" autocomplete="current-password" required>
  <button type="submit">Sign In</button>
</form></body></html>"""

def check_ip(request: Request) -> str:
    ip = request.client.host if request.client else "unknown"
    cidrs = [c.strip() for c in os.getenv("ALLOWED_CIDRS", "").split(",") if c.strip()]
    try:
        if cidrs and not any(ipaddress.ip_address(ip) in ipaddress.ip_network(c, strict=False) for c in cidrs):
            logger.warning("BLOCKED IP: %s", ip)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="IP address not allowed")
    except ValueError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid client IP")
    return ip

def load_users() -> dict:
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("users", {})
    return {}

def sign_cookie(user: str, role: str) -> str:
    payload = f"{user}|{role}|{int(time.time()) + 43200}"
    sig = hmac.new(COOKIE_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}|{sig}"

def verify_cookie(token: str | None) -> dict | None:
    if not token or token.count("|") != 3:
        return None
    user, role, exp_s, sig = token.split("|")
    payload = f"{user}|{role}|{exp_s}"
    expected = hmac.new(COOKIE_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected) or int(exp_s) < int(time.time()):
        return None
    return {"user": user, "role": role}

def require_session(request: Request) -> dict | None:
    ip = check_ip(request)
    sess = verify_cookie(request.cookies.get("toll_ai_session"))
    if sess:
        sess["ip"] = ip
    return sess

@app.get("/login")
async def login_page(request: Request, err: str = ""):
    check_ip(request)
    err_box = '<div class="err">Invalid username or password.</div>' if err else ""
    return HTMLResponse(LOGIN_HTML.replace("{ERR}", err_box))

@app.post("/login")
async def login_submit(request: Request, username: str = Form(...), password: str = Form(...)):
    ip = check_ip(request)
    users = load_users()
    u_clean = username.strip()
    rec = users.get(u_clean)
    if not rec or not secrets.compare_digest(password, str(rec.get("password", ""))):
        logger.warning("FAILED login user=%s ip=%s", u_clean, ip)
        return RedirectResponse("/login?err=1", status_code=303)
    role = str(rec.get("role", "viewer")).lower()
    logger.info("LOGIN user=%s role=%s ip=%s", u_clean, role, ip)
    resp = RedirectResponse("/", status_code=303)
    resp.set_cookie("toll_ai_session", sign_cookie(u_clean, role), httponly=True, samesite="lax", max_age=43200)
    return resp

@app.get("/logout")
async def logout():
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie("toll_ai_session")
    return resp

@app.get("/")
async def ui(request: Request):
    if not require_session(request):
        return RedirectResponse("/login", status_code=303)
    return FileResponse("/app/index.html", headers={"Cache-Control": "no-store"})

@app.get("/brief")
async def brief(request: Request):
    if not require_session(request):
        return RedirectResponse("/login", status_code=303)
    return FileResponse("/app/brief.html", headers={"Cache-Control": "no-store"})

@app.get("/me")
async def me(request: Request):
    sess = require_session(request)
    if not sess:
        raise HTTPException(status_code=401, detail="Not signed in")
    return {"user": sess["user"], "role": sess["role"]}

@app.post("/v1/chat/completions")
async def proxy_chat(request: Request):
    sess = require_session(request)
    if not sess:
        raise HTTPException(status_code=401, detail="Session expired — please reload and sign in.")
    body = await request.json()
    q_raw = body.get("messages", [{}])[-1].get("content", "").strip()
    q_low = q_raw.lower()
    role = sess["role"]
    logger.info("user=%s role=%s ip=%s query=%s", sess["user"], role, sess["ip"], q_raw[:80])

    if role != "admin" and any(q_low == c or q_low.startswith(c + " ") for c in ADMIN_CMDS):
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "Permission denied: Admin role required."}}]})

    if role == "viewer" and (q_low in ("/good", "/bad") or q_low.startswith("/fix ")):
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "Permission denied: Viewer role is read-only."}}]})

    headers = {k: v for k, v in request.headers.items() if k.lower() in ("content-type", "x-session-id")}
    async with httpx.AsyncClient(timeout=240.0) as client:
        r = await client.post(f"{BACKEND}/v1/chat/completions", json=body, headers=headers)

    data = r.json()
    if role != "admin" and "choices" in data:
        txt = data["choices"][0]["message"]["content"]
        txt = re.sub(r"\[CODE\s*\|[^\]]+\]", "[Internal System Logic]", txt)
        txt = re.sub(r"/opt/[A-Za-z0-9_./-]+", "[Internal Path]", txt)
        data["choices"][0]["message"]["content"] = txt

    return JSONResponse(data, status_code=r.status_code)
