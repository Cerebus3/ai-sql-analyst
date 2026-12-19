"""
AI SQL ANALYST  -  single-file FastAPI app (backend + frontend in one file).

Setup
    pip install fastapi uvicorn pandas google-genai
    export GEMINI_API_KEY="your-key"      (Windows PowerShell:  $env:GEMINI_API_KEY="your-key")
    # Optional: GEMINI_MODEL (default gemini-3.5-flash-lite)
    # An existing .streamlit/secrets.toml with GEMINI_API_KEY is also picked up.

Run
    python app.py            ->  http://127.0.0.1:8000
    (or)  uvicorn app:app --reload

Keep olist.db in the same folder as this file.
"""

import io
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from google import genai

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
DEFAULT_DB = BASE_DIR / "olist.db"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
MAX_ROWS_TO_CLIENT = 500


def _load_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    secrets = BASE_DIR / ".streamlit" / "secrets.toml"
    if secrets.exists():
        try:
            import tomllib

            return tomllib.loads(secrets.read_text(encoding="utf-8")).get("GEMINI_API_KEY")
        except Exception:
            return None
    return None


API_KEY = _load_api_key()
client = genai.Client(api_key=API_KEY) if API_KEY else None

ACTIVE = {"path": DEFAULT_DB, "label": DEFAULT_DB.name, "is_default": True}

app = FastAPI(title="AI SQL ANALYST")


# ----------------------------------------------------------------------------
# Database helpers (read-only)
# ----------------------------------------------------------------------------
def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def list_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def get_schema(conn: sqlite3.Connection) -> str:
    """CREATE statements plus two sample rows per table (helps the model pick real values)."""
    parts = []
    for name, sql in conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall():
        block = sql or ""
        try:
            cur = conn.execute(f'SELECT * FROM "{name}" LIMIT 2')
            cols = [d[0] for d in cur.description]
            sample = "\n".join(
                "-- sample: " + json.dumps(dict(zip(cols, r)), default=str)[:300] for r in cur.fetchall()
            )
            if sample:
                block += "\n" + sample
        except Exception:
            pass
        parts.append(block)
    return "\n\n".join(parts)


FORBIDDEN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|ATTACH|DETACH|PRAGMA|VACUUM)\b", re.I
)


def clean_sql(raw: str) -> str:
    s = re.sub(r"```(?:sql)?", "", raw or "", flags=re.I).strip()
    return s.rstrip(";").strip()


def is_safe_sql(query: str) -> bool:
    s = query.strip()
    if not re.match(r"(?is)^(select|with)\b", s):
        return False
    without_strings = re.sub(r"'(?:[^']|'')*'", "''", s)
    if ";" in without_strings:
        return False
    return not FORBIDDEN.search(without_strings)


# ----------------------------------------------------------------------------
# LLM helpers
# ----------------------------------------------------------------------------
def llm(prompt: str) -> str:
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return res.text or ""


def generate_sql(question: str, schema: str, error: str = "", prev_sql: str = "") -> str:
    retry = (
        f"\nYour previous query:\n{prev_sql}\nfailed with error: {error}\nFix it."
        if error
        else ""
    )
    prompt = f"""You are a senior Business Analyst and SQL expert.
Write ONLY a single valid SQLite SELECT query that answers the user's question. No markdown, no explanations, no trailing semicolon.
Rules:
- If a 'category_translation' table exists, JOIN it so product categories show in English.
- Use strftime() for dates; date columns are stored as text.
- Give columns clear aliases. Add LIMIT 100 when listing rows. Order results meaningfully.

Schema:
{schema}

Question: {question}{retry}"""
    return clean_sql(llm(prompt))


ALLOWED_TAGS = "h3|ul|li|b|p|strong|em"


def sanitize_html(html: str) -> str:
    html = re.sub(r"```(?:html)?", "", html).strip()
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>", "", html)
    html = re.sub(rf"(?i)<(?!/?({ALLOWED_TAGS})\b)[^>]*>", "", html)
    html = re.sub(rf"(?i)<({ALLOWED_TAGS})\s[^>]*>", r"<\1>", html)
    return html


def generate_insight(question: str, sql: str, df: pd.DataFrame) -> str:
    prompt = f"""You are a Senior Business Analyst presenting to leadership.
Using the question, the SQL you ran and the data, respond with EXACTLY these 3 sections as HTML (only <h3>, <ul>, <li>, <b> tags, no markdown, no code fences):

<h3>Business Insights</h3>
<ul><li>3-4 sharp bullets with specific numbers from the data and 1 concrete action to take.</li></ul>

<h3>What I Did</h3>
<ul><li>2-3 short bullets on which tables/columns were joined, filtered or aggregated.</li></ul>

<h3>How This Decision Was Made</h3>
<ul><li>2-3 short bullets on the analytical reasoning, assumptions and caveats.</li></ul>

User question: {question}
SQL executed: {sql}
Data (top 15 rows of {len(df)}):
{df.head(15).to_string(index=False)}"""
    return sanitize_html(llm(prompt))


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
class Ask(BaseModel):
    question: str


def fail(message: str, sql: str = "", detail: str = "") -> dict:
    return {"ok": False, "error": message, "sql": sql, "detail": detail}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX_HTML)


@app.get("/api/info")
def info():
    try:
        with closing(connect(ACTIVE["path"])) as conn:
            tables = []
            for t in list_tables(conn):
                try:
                    n = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                except Exception:
                    n = 0
                tables.append({"name": t, "rows": n})
    except Exception as e:
        return {
            "label": ACTIVE["label"],
            "is_default": ACTIVE["is_default"],
            "tables": [],
            "suggestions": [],
            "problem": f"Could not open {ACTIVE['label']}: {e}",
            "has_key": client is not None,
        }
    names = {t["name"] for t in tables}
    if {"orders", "order_items"} <= names:
        suggestions = [
            "What are the top 10 product categories by revenue?",
            "How has monthly order volume changed over time?",
            "Which states have the longest average delivery time?",
            "What share of orders are delivered late?",
            "Which payment types are used most, and what is their average order value?",
        ]
    else:
        first = [t["name"] for t in tables[:2]]
        suggestions = ["How many rows are in each table?"] + [
            q for t in first for q in (f"Show the first 10 rows of {t}", f"Summarize the main numeric columns in {t}")
        ]
    return {
        "label": ACTIVE["label"],
        "is_default": ACTIVE["is_default"],
        "tables": tables,
        "suggestions": suggestions,
        "has_key": client is not None,
    }


@app.post("/api/query")
def run_query(body: Ask):
    question = body.question.strip()
    if not question:
        return fail("Type a question first.")
    if client is None:
        return fail("No Gemini API key found. Set the GEMINI_API_KEY environment variable and restart the server.")
    try:
        conn = connect(ACTIVE["path"])
    except Exception as e:
        return fail("I couldn't open the dataset.", detail=str(e))

    sql, error, df = "", "", None
    with closing(conn):
        schema = get_schema(conn)
        for _ in range(2):  # first try + one automatic retry
            try:
                sql = generate_sql(question, schema, error, sql)
            except Exception as e:
                return fail(
                    "The AI service didn't respond. Check your API key and quota, then try again.",
                    detail=str(e),
                )
            if not is_safe_sql(sql):
                return fail("Only read-only SELECT queries are allowed, so I blocked that one.", sql=sql)
            try:
                df = pd.read_sql_query(sql, conn)
                error = ""
                break
            except Exception as e:
                error, df = str(e), None

    if df is None:
        return fail(
            "I couldn't build a working query for that question. Try naming the metric and table, "
            "for example: 'total revenue by product category'.",
            sql=sql,
            detail=error,
        )

    if df.empty:
        insight = (
            "<h3>Business Insights</h3><ul><li>The query ran successfully but returned no rows. "
            "Try widening the filters or rephrasing the question.</li></ul>"
        )
    else:
        try:
            insight = generate_insight(question, sql, df)
        except Exception:
            insight = (
                f"<h3>Business Insights</h3><ul><li>The query returned {len(df):,} rows. The written summary "
                "isn't available right now, but the chart, table and SQL are accurate.</li></ul>"
            )

    view = df.head(MAX_ROWS_TO_CLIENT)
    return {
        "ok": True,
        "sql": sql,
        "columns": [str(c) for c in df.columns],
        "rows": json.loads(view.to_json(orient="values", date_format="iso")),
        "total_rows": int(len(df)),
        "insight": insight,
    }


def _safe_name(stem: str) -> str:
    name = re.sub(r"\W+", "_", stem).strip("_").lower() or "data"
    return f"t_{name}" if name[0].isdigit() else name


def _ingest(filename: str, data: bytes) -> dict:
    ext = Path(filename).suffix.lower()
    stem = _safe_name(Path(filename).stem)

    if ext == ".csv":
        df = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc)
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                return {"ok": False, "error": f"That CSV couldn't be read: {e}"}
        if df is None or len(df.columns) == 0:
            return {"ok": False, "error": "That CSV looks empty."}
        path = UPLOAD_DIR / f"{stem}.db"
        path.unlink(missing_ok=True)
        with closing(sqlite3.connect(path)) as conn:
            df.to_sql(stem, conn, index=False, if_exists="replace")
            conn.commit()
        ACTIVE.update(path=path, label=f"{Path(filename).name}", is_default=False)
        return {"ok": True, "label": ACTIVE["label"]}

    if ext in (".db", ".sqlite", ".sqlite3"):
        if not data.startswith(b"SQLite format 3\x00"):
            return {"ok": False, "error": "That file isn't a valid SQLite database."}
        path = UPLOAD_DIR / f"{stem}{ext}"
        path.write_bytes(data)
        try:
            with closing(connect(path)) as conn:
                if not list_tables(conn):
                    return {"ok": False, "error": "That database has no tables."}
        except Exception as e:
            return {"ok": False, "error": f"That database couldn't be opened: {e}"}
        ACTIVE.update(path=path, label=Path(filename).name, is_default=False)
        return {"ok": True, "label": ACTIVE["label"]}

    return {"ok": False, "error": "Upload a .csv, .db, .sqlite or .sqlite3 file."}


@app.post("/api/upload")
async def upload(request: Request, filename: str):
    data = await request.body()
    if not data:
        return {"ok": False, "error": "The file was empty."}
    if len(data) > MAX_UPLOAD_BYTES:
        return {"ok": False, "error": "That file is larger than 150 MB."}
    return await run_in_threadpool(_ingest, filename, data)


# ----------------------------------------------------------------------------
# Frontend (served as one HTML page)
# ----------------------------------------------------------------------------
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI SQL ANALYST</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>📊</text></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly-basic.min.js"></script>
<style>
:root{
  --canvas:#F4F5F7; --card:#FFFFFF; --line:#E3E5EA; --ink:#1F2430; --muted:#667085;
  /* Brand palette: blue -> violet gradient */
  --grad-start:#1845A0; --grad-end:#524ADB;
  --grad:linear-gradient(135deg,#1845A0 0%,#524ADB 100%);
  --brand:#3648BD; --brand-d:#2A3A9E; --brand-t:#EEF0FB;
  --accent:#524ADB; --accent-d:#4338C4; --accent-t:#EFEEFD;
  --danger:#B42318; --danger-t:#FEF3F2;
  --sans:"Plus Jakarta Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  --mono:"JetBrains Mono",Consolas,"SF Mono",monospace;
}
*{box-sizing:border-box}
html,body{height:100%;margin:0;overflow:hidden;background:var(--canvas);color:var(--ink);font-family:var(--sans);font-size:15px}
button{font-family:inherit}

/* ---- Locked viewport grid: header / main / query bar ---- */
.app{height:100vh;height:100dvh;display:grid;grid-template-rows:56px minmax(0,1fr) auto;gap:12px;padding:0 14px 14px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;min-width:0}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:1.05rem;letter-spacing:.04em;color:var(--brand);white-space:nowrap}
.brand-mark{width:28px;height:28px;border-radius:8px;background:var(--grad);display:grid;place-items:center}
.top-actions{display:flex;align-items:center;gap:8px;min-width:0}
.chip-ds{display:inline-flex;align-items:center;gap:6px;max-width:260px;padding:6px 12px;border:1px solid var(--line);border-radius:999px;background:#fff;color:var(--muted);font-size:.82rem;white-space:nowrap}
.chip-ds b{color:var(--ink);font-weight:600;overflow:hidden;text-overflow:ellipsis}
.btn{border:1px solid var(--line);background:#fff;color:var(--ink);padding:8px 14px;border-radius:999px;font-size:.85rem;font-weight:600;cursor:pointer;transition:background .15s,border-color .15s}
.btn:hover{background:var(--brand-t);border-color:var(--brand)}

.main{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,7fr);gap:12px;min-height:0}
.right{display:grid;grid-template-rows:minmax(0,6fr) minmax(0,4fr);gap:12px;min-height:0;min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:18px;box-shadow:0 1px 2px rgba(16,24,40,.04),0 4px 14px rgba(16,24,40,.05);display:flex;flex-direction:column;min-height:0;min-width:0;overflow:hidden}
.card-head{flex:none;height:48px;display:flex;align-items:center;justify-content:space-between;padding:0 18px;border-bottom:1px solid var(--line);font-weight:700;font-size:.95rem}
.card-head .tag{display:inline-flex;align-items:center;gap:8px}
.card-head .dot{width:8px;height:8px;border-radius:50%}
.card-body{flex:1 1 auto;min-height:0;overflow:auto;padding:16px 18px;scrollbar-width:thin;scrollbar-color:#C9CDD6 transparent}
.card-body::-webkit-scrollbar,.tbl-wrap::-webkit-scrollbar{width:8px;height:8px}
.card-body::-webkit-scrollbar-thumb,.tbl-wrap::-webkit-scrollbar-thumb{background:#C9CDD6;border-radius:999px}
.card-body::-webkit-scrollbar-track,.tbl-wrap::-webkit-scrollbar-track{background:transparent}
.mini{border:1px solid var(--line);background:#fff;color:var(--muted);border-radius:8px;padding:4px 10px;font-size:.78rem;font-weight:600;cursor:pointer}
.mini:hover{color:var(--brand);border-color:var(--brand)}
.mini[hidden]{display:none}

/* ---- Insights ---- */
#insight{line-height:1.6;font-size:.92rem}
#insight h3{font-size:.95rem;font-weight:700;color:var(--brand);margin:18px 0 6px;padding-left:10px;border-left:3px solid var(--accent)}
#insight h3:first-child{margin-top:0}
#insight ul{margin:0;padding-left:20px}
#insight li{margin:5px 0}
.welcome h2{margin:0 0 6px;font-size:1.15rem;color:var(--ink)}
.welcome p{margin:0 0 16px;color:var(--muted);line-height:1.55}
.chips{display:flex;flex-direction:column;gap:8px}
.chip{text-align:left;border:1px solid var(--line);background:#FAFAFB;border-radius:12px;padding:10px 12px;font-size:.86rem;color:var(--ink);cursor:pointer;line-height:1.4;transition:border-color .15s,background .15s}
.chip:hover{border-color:var(--accent);background:var(--accent-t)}
.notice{border-radius:12px;padding:14px 16px;line-height:1.55}
.notice.error{background:var(--danger-t);border:1px solid #FDA29B;color:#7A271A}
.notice p{margin:6px 0 0}
.notice details{margin-top:8px;font-size:.8rem;color:#7A271A}
.notice summary{cursor:pointer}
.notice code{font-family:var(--mono);font-size:.76rem;word-break:break-word}

/* ---- Visualization ---- */
.viz-body{display:flex;flex-direction:column;gap:12px}
.chart-title{flex:none;font-size:.85rem;font-weight:600;color:var(--muted)}
.chart{flex:none;height:290px;width:100%}
.tbl-note{flex:none;font-size:.78rem;color:var(--muted)}
.tbl-wrap{flex:1 0 220px;min-height:0;overflow:auto;border:1px solid var(--line);border-radius:12px;scrollbar-width:thin;scrollbar-color:#C9CDD6 transparent}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:.84rem}
th{position:sticky;top:0;background:#F9FAFB;text-align:left;font-weight:600;color:var(--muted);padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:8px 12px;border-bottom:1px solid #F0F1F4;white-space:nowrap}
tr:last-child td{border-bottom:none}
th.num,td.num{text-align:right;font-variant-numeric:tabular-nums}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{border:1px solid var(--line);border-radius:12px;padding:14px;background:#FAFAFB}
.kpi-v{font-size:1.45rem;font-weight:700;color:var(--brand);font-variant-numeric:tabular-nums;word-break:break-word}
.kpi-l{font-size:.8rem;color:var(--muted);margin-top:2px;word-break:break-word}
.section-title{font-weight:700;font-size:.95rem;margin:0 0 2px}
.muted{color:var(--muted);font-size:.88rem;line-height:1.55;margin:0}
.empty{display:grid;place-items:center;text-align:center;color:var(--muted);height:100%;min-height:120px}

/* ---- SQL ---- */
pre.sql{margin:0;font-family:var(--mono);font-size:.84rem;line-height:1.65;white-space:pre-wrap;word-break:break-word;color:var(--ink)}
.kw{color:var(--brand);font-weight:500}.str{color:var(--accent-d)}.num-l{color:#B54708}

/* ---- Query bar ---- */
.askbar{display:flex;align-items:center;gap:10px;height:66px;padding:8px 9px 8px 24px;background:#fff;border:1px solid var(--line);border-radius:999px;box-shadow:0 4px 18px rgba(16,24,40,.10);transition:border-color .15s,box-shadow .15s}
.askbar:focus-within{border-color:var(--accent);box-shadow:0 0 0 4px rgba(82,74,219,.16),0 4px 18px rgba(16,24,40,.10)}
.askbar input{flex:1;min-width:0;border:none;outline:none;background:transparent;font:inherit;font-size:1.05rem;color:var(--ink)}
.askbar input::placeholder{color:#98A2B3}
.go{flex:none;width:50px;height:50px;border-radius:50%;border:none;background:var(--grad);color:#fff;font-weight:700;font-size:.95rem;cursor:pointer;transition:filter .15s,transform .1s}
.go:hover{filter:brightness(1.1)}.go:active{transform:scale(.95)}
.go:disabled,.askbar input:disabled{opacity:.55;cursor:not-allowed}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

/* ---- Toast ---- */
.toast{position:fixed;left:50%;bottom:96px;transform:translateX(-50%);background:var(--ink);color:#fff;padding:10px 16px;border-radius:10px;font-size:.85rem;z-index:50;max-width:90vw;box-shadow:0 8px 24px rgba(0,0,0,.2)}
.toast.error{background:var(--danger)}
.toast[hidden]{display:none}

/* ---- Loader ---- */
.loader{position:fixed;inset:0;z-index:100;display:grid;place-items:center;background:rgba(244,245,247,.82);backdrop-filter:blur(5px)}
.loader[hidden]{display:none}
.loader-card{background:#fff;border:1px solid var(--line);border-radius:22px;padding:26px 44px;text-align:center;box-shadow:0 18px 45px rgba(16,24,40,.16)}
.loader-title{font-weight:700;font-size:1.05rem;margin-top:10px}
.loader-sub{color:var(--muted);font-size:.88rem;margin-top:4px;min-height:1.3em}
@keyframes tL{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
@keyframes tR{0%,100%{transform:translateY(-4px)}50%{transform:translateY(0)}}
@keyframes glow{0%,100%{opacity:.6}50%{opacity:1}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(2px)}}
.arm-l{animation:tL .45s ease-in-out infinite}.arm-r{animation:tR .45s ease-in-out infinite}
.scr{animation:glow 1.1s ease-in-out infinite}.head{animation:bob 1.8s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.arm-l,.arm-r,.scr,.head{animation:none}}

/* ---- Narrow screens: stack the three cards, page stays locked ---- */
@media (max-width:860px){
  .main{grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,4fr) minmax(0,4fr) minmax(0,3fr)}
  .right{display:contents}
  .chip-ds{display:none}
}
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark"><svg width="16" height="16" viewBox="0 0 16 16" fill="none"><rect x="2" y="8" width="3" height="6" rx="1" fill="#fff"/><rect x="6.5" y="4" width="3" height="10" rx="1" fill="#fff"/><rect x="11" y="2" width="3" height="12" rx="1" fill="#fff"/></svg></span>
      AI SQL ANALYST
    </div>
    <div class="top-actions">
      <span class="chip-ds">Dataset <b id="dsLabel">…</b></span>
      <button class="btn" id="uploadBtn" type="button">Upload data</button>
      <input type="file" id="file" accept=".csv,.db,.sqlite,.sqlite3" hidden>
    </div>
  </header>

  <main class="main">
    <section class="card" aria-label="Insights">
      <div class="card-head"><span class="tag"><span class="dot" style="background:var(--brand)"></span>Insights</span></div>
      <div class="card-body" id="insight"></div>
    </section>
    <div class="right">
      <section class="card" aria-label="Visualization">
        <div class="card-head"><span class="tag"><span class="dot" style="background:var(--accent)"></span>Visualization</span></div>
        <div class="card-body viz-body" id="viz"></div>
      </section>
      <section class="card" aria-label="SQL query">
        <div class="card-head"><span class="tag"><span class="dot" style="background:var(--grad-start)"></span>SQL query</span><button class="mini" id="copyBtn" type="button" hidden>Copy</button></div>
        <div class="card-body" id="sql"></div>
      </section>
    </div>
  </main>

  <form class="askbar" id="askForm" autocomplete="off">
    <input id="q" type="text" placeholder="Type your query here" aria-label="Type your query here" autofocus>
    <button class="go" id="goBtn" type="submit" aria-label="Run query">Go</button>
  </form>
</div>

<div class="toast" id="toast" hidden role="status"></div>

<div class="loader" id="loader" hidden role="alert" aria-live="polite">
  <div class="loader-card">
    <svg width="210" height="150" viewBox="0 0 210 150" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="20" y="122" width="170" height="8" rx="4" fill="#CBD0D8"/>
      <rect x="38" y="62" width="14" height="58" rx="6" fill="#98A2B3"/>
      <path d="M52 122C52 96 64 80 86 80C102 80 112 90 116 122H52Z" fill="#3648BD"/>
      <g class="head"><circle cx="84" cy="56" r="18" fill="#FDBA74"/><path d="M66 53C66 40 76 34 86 34C96 34 102 42 102 52C95 48 80 46 66 53Z" fill="#1E293B"/></g>
      <path class="arm-l" d="M88 92L114 108" stroke="#FDBA74" stroke-width="8" stroke-linecap="round"/>
      <path class="arm-r" d="M74 96L108 112" stroke="#F59E0B" stroke-width="8" stroke-linecap="round"/>
      <rect x="108" y="114" width="66" height="8" rx="3" fill="#475569"/>
      <polygon points="122,114 166,114 176,72 132,72" fill="#1F2430" stroke="#475569" stroke-width="2"/>
      <g class="scr"><line x1="138" y1="84" x2="164" y2="84" stroke="#8FA3F5" stroke-width="3" stroke-linecap="round"/><line x1="136" y1="93" x2="158" y2="93" stroke="#B7B2F5" stroke-width="3" stroke-linecap="round"/><line x1="134" y1="102" x2="160" y2="102" stroke="#8FA3F5" stroke-width="3" stroke-linecap="round"/></g>
      <rect x="176" y="106" width="12" height="16" rx="3" fill="#524ADB"/>
      <path d="M188 110H192C194 110 194 117 192 117H188" stroke="#524ADB" stroke-width="2"/>
    </svg>
    <div class="loader-title">Analyzing your data</div>
    <div class="loader-sub" id="loaderStep">Writing the SQL…</div>
  </div>
</div>

<script>
(() => {
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v) => v === null || v === undefined ? '–' : (typeof v === 'number' ? v.toLocaleString(undefined, {maximumFractionDigits: 2}) : esc(v));
  const STEPS = ['Writing the SQL…', 'Running it on your data…', 'Writing up the insights…'];
  let info = null, busy = false, stepTimer = null, lastSql = '', toastTimer = null;

  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }

  function toast(msg, kind) {
    const t = $('#toast');
    t.textContent = msg; t.className = 'toast' + (kind === 'error' ? ' error' : ''); t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 3500);
  }

  /* ---------- Empty states (same card sizes as results) ---------- */
  function renderEmpty() {
    purge();
    if (info.problem) {
      $('#insight').innerHTML = `<div class="notice error"><b>Dataset problem</b><p>${esc(info.problem)}</p><p>Put <code>olist.db</code> next to app.py, or upload a dataset.</p></div>`;
    } else {
      const chips = info.suggestions.map((s) => `<button type="button" class="chip" data-q="${esc(s)}">${esc(s)}</button>`).join('');
      const keyWarn = info.has_key ? '' : `<div class="notice error" style="margin-bottom:14px"><b>No API key found</b><p>Set GEMINI_API_KEY and restart the server.</p></div>`;
      $('#insight').innerHTML = `<div class="welcome">${keyWarn}<h2>Ask a business question</h2><p>I'll write the SQL, run it on <b>${esc(info.label)}</b>, and explain what the numbers mean. Try one of these:</p><div class="chips">${chips}</div></div>`;
    }
    const kpis = info.tables.slice(0, 12).map((t) => `<div class="kpi"><div class="kpi-v">${t.rows.toLocaleString()}</div><div class="kpi-l">rows in ${esc(t.name)}</div></div>`).join('');
    $('#viz').innerHTML = `<div><p class="section-title">Your dataset at a glance</p><p class="muted" style="margin-bottom:12px">Charts and a data table appear here after you ask a question.</p><div class="kpis">${kpis}</div></div>`;
    $('#sql').innerHTML = `<p class="muted">The SQL for your question will appear here.</p>`;
    lastSql = ''; $('#copyBtn').hidden = true;
  }

  function renderChip() {
    $('#dsLabel').textContent = info.label;
  }

  async function loadInfo() {
    try { info = await api('/api/info'); }
    catch (e) { info = {label: 'unavailable', is_default: true, tables: [], suggestions: [], problem: 'The server did not respond.', has_key: true}; }
    renderChip(); renderEmpty();
  }

  /* ---------- SQL formatting + highlighting ---------- */
  const KW = 'SELECT|DISTINCT|FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|OFFSET|JOIN|LEFT|RIGHT|INNER|OUTER|CROSS|FULL|ON|AS|AND|OR|NOT|IN|IS|NULL|LIKE|BETWEEN|CASE|WHEN|THEN|ELSE|END|WITH|UNION|ALL|DESC|ASC|COUNT|SUM|AVG|MIN|MAX|ROUND|STRFTIME|COALESCE|CAST|OVER|PARTITION BY|EXISTS';
  const KW_RE = new RegExp('(&#39;.*?&#39;)|\\b(' + KW + ')\\b|\\b(\\d+(?:\\.\\d+)?)\\b', 'gi');
  function formatSql(s) {
    return s.replace(/\s+/g, ' ').trim()
      .replace(/\s+(FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|UNION ALL|UNION)\b/gi, '\n$1')
      .replace(/\s+((?:LEFT |RIGHT |INNER |CROSS |FULL )?(?:OUTER )?JOIN)\b/gi, '\n$1')
      .replace(/\s+ON\s+/gi, '\n  ON ');
  }
  function highlight(s) {
    return esc(formatSql(s)).replace(KW_RE, (m, str, kw, num) => str ? `<span class="str">${m}</span>` : kw ? `<span class="kw">${m}</span>` : `<span class="num-l">${m}</span>`);
  }

  /* ---------- Visualization ---------- */
  function purge() { const c = $('#chart'); if (c && window.Plotly) { try { Plotly.purge(c); } catch (e) {} } }

  function buildViz(cols, rows, total) {
    if (!rows.length) return {html: `<div class="empty">The query ran but returned no rows.</div>`, chart: null};
    const numeric = cols.map((_, i) => rows.some((r) => typeof r[i] === 'number') && rows.every((r) => r[i] === null || typeof r[i] === 'number'));
    const numIdx = numeric.lastIndexOf(true);
    let html = '', chart = null;

    if (rows.length === 1 && numIdx >= 0) {
      html += `<div class="kpis">${cols.map((c, i) => `<div class="kpi"><div class="kpi-v">${fmt(rows[0][i])}</div><div class="kpi-l">${esc(c)}</div></div>`).join('')}</div>`;
    } else if (numIdx >= 0) {
      let catIdx = numeric.indexOf(false);
      if (catIdx < 0) catIdx = numeric.findIndex((v, i) => v && i !== numIdx);
      const slice = rows.slice(0, 12);
      const labels = slice.map((r, i) => catIdx >= 0 ? String(r[catIdx]) : String(i + 1));
      const values = slice.map((r) => r[numIdx]);
      const title = catIdx >= 0 ? `${esc(cols[numIdx])} by ${esc(cols[catIdx])}${rows.length > 12 ? ' (top 12)' : ''}` : esc(cols[numIdx]);
      html += `<div class="chart-title">${title}</div><div class="chart" id="chart"></div>`;
      chart = {labels, values, horiz: labels.some((l) => l.length > 10), yName: cols[numIdx]};
    }

    const head = cols.map((c, i) => `<th class="${numeric[i] ? 'num' : ''}">${esc(c)}</th>`).join('');
    const body = rows.map((r) => `<tr>${r.map((v, i) => `<td class="${numeric[i] ? 'num' : ''}">${fmt(v)}</td>`).join('')}</tr>`).join('');
    const note = total > rows.length ? `Showing the first ${rows.length.toLocaleString()} of ${total.toLocaleString()} rows` : `${total.toLocaleString()} row${total === 1 ? '' : 's'}`;
    html += `<div class="tbl-note">${note}</div><div class="tbl-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    return {html, chart};
  }

  function drawChart(c) {
    if (!c || !window.Plotly) return;
    const short = (l) => l.length > 30 ? l.slice(0, 29) + '…' : l;
    const max = Math.max(...c.values.filter((v) => typeof v === 'number'), 0);
    const valAxis = {gridcolor: '#EEF0F3', zeroline: false, automargin: true, tickfont: {size: 11}, tickformat: max >= 10000 ? '~s' : ',', color: '#667085'};
    const catAxis = {type: 'category', tickvals: c.labels, ticktext: c.labels.map(short), automargin: true, tickfont: {size: 11}, color: '#1F2430'};
    const trace = {
      type: 'bar', orientation: c.horiz ? 'h' : 'v',
      x: c.horiz ? c.values : c.labels, y: c.horiz ? c.labels : c.values,
      customdata: c.labels,
      marker: {
        color: c.labels.map((_, i) => i),
        colorscale: [[0, '#1845A0'], [1, '#524ADB']],
        cmin: 0, cmax: Math.max(1, c.labels.length - 1), showscale: false, cornerradius: 4,
      },
      hovertemplate: c.horiz ? '%{customdata}<br>%{x:,.2f}<extra></extra>' : '%{customdata}<br>%{y:,.2f}<extra></extra>',
    };
    const layout = {
      autosize: true, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      margin: {l: 8, r: 16, t: 6, b: 8}, bargap: 0.3,
      font: {family: 'Plus Jakarta Sans, sans-serif', color: '#1F2430'},
      xaxis: c.horiz ? valAxis : {...catAxis, tickangle: -30},
      yaxis: c.horiz ? {...catAxis, autorange: 'reversed'} : valAxis,
    };
    Plotly.react($('#chart'), [trace], layout, {displayModeBar: false, responsive: true});
  }

  /* ---------- Render a response ---------- */
  function render(d) {
    purge();
    if (!d.ok) {
      const detail = d.detail ? `<details><summary>Technical details</summary><code>${esc(d.detail)}</code></details>` : '';
      $('#insight').innerHTML = `<div class="notice error"><b>I couldn't answer that</b><p>${esc(d.error)}</p><p>Try rephrasing, or pick one of the suggestions by clearing the box.</p>${detail}</div>`;
      $('#viz').innerHTML = `<div class="empty">No results to show.</div>`;
    } else {
      $('#insight').innerHTML = d.insight;
      const v = buildViz(d.columns, d.rows, d.total_rows);
      $('#viz').innerHTML = v.html;
      drawChart(v.chart);
    }
    lastSql = d.sql || '';
    $('#sql').innerHTML = lastSql ? `<pre class="sql">${highlight(lastSql)}</pre>` : `<p class="muted">No SQL was produced for this question.</p>`;
    $('#copyBtn').hidden = !lastSql;
    ['#insight', '#viz', '#sql'].forEach((s) => { $(s).scrollTop = 0; });
  }

  /* ---------- Busy state ---------- */
  function setBusy(on) {
    busy = on;
    $('#loader').hidden = !on;
    $('#q').disabled = on; $('#goBtn').disabled = on;
    clearInterval(stepTimer);
    if (on) {
      let i = 0; $('#loaderStep').textContent = STEPS[0];
      stepTimer = setInterval(() => { i = Math.min(i + 1, STEPS.length - 1); $('#loaderStep').textContent = STEPS[i]; }, 3000);
    } else { $('#q').focus(); }
  }

  async function run(q) {
    setBusy(true);
    try {
      const d = await api('/api/query', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q})});
      render(d);
    } catch (e) {
      render({ok: false, error: 'I could not reach the server. Make sure it is still running, then try again.'});
    } finally { setBusy(false); }
  }

  /* ---------- Events ---------- */
  $('#askForm').addEventListener('submit', (e) => {
    e.preventDefault();               // Enter or Go both submit
    const q = $('#q').value.trim();
    if (!q || busy) return;
    run(q);
  });
  document.addEventListener('click', (e) => {
    const c = e.target.closest('.chip');
    if (c && !busy) { $('#q').value = c.dataset.q; run(c.dataset.q); }
  });
  $('#copyBtn').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(lastSql); toast('SQL copied'); } catch (e) { toast('Copy failed', 'error'); }
  });
  $('#uploadBtn').addEventListener('click', () => $('#file').click());
  $('#file').addEventListener('change', async (e) => {
    const f = e.target.files[0]; if (!f) return;
    toast('Uploading ' + f.name + '…');
    try {
      const d = await api('/api/upload?filename=' + encodeURIComponent(f.name), {method: 'POST', body: f});
      if (d.ok) { await loadInfo(); toast('Loaded ' + d.label); } else { toast(d.error, 'error'); }
    } catch (err) { toast('Upload failed. Is the server running?', 'error'); }
    e.target.value = '';
  });

  loadInfo();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
