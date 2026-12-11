import json
import os
import re
import sqlite3
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv
from ingest import CSV_PATH, DB_PATH, load_csv_into_sqlite

load_dotenv()

app = FastAPI(title="PrecedentAI - Real-Time Legal Matter Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "gemini-3.5-flash-lite"
BASE_DIR = Path(__file__).resolve().parent


def resolve_path(filename: str) -> Path:
    """Finds a file whether working directory is repo root or backend/."""
    candidates = [
        BASE_DIR / filename,
        BASE_DIR.parent / filename,
        Path.cwd() / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    return BASE_DIR / filename


def resolve_frontend_path() -> Path:
    """Checks common frontend locations for single-service Render deployment."""
    candidates = [
        BASE_DIR.parent / "frontend" / "index.html",
        BASE_DIR / "frontend" / "index.html",
        BASE_DIR / "static" / "index.html",
        BASE_DIR.parent / "static" / "index.html",
        Path.cwd() / "frontend" / "index.html",
        Path.cwd() / "index.html",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise HTTPException(status_code=404, detail="index.html not found on server.")


@app.on_event("startup")
def startup_init_db():
    db_file = resolve_path(DB_PATH)
    csv_file = resolve_path(CSV_PATH)
    if not db_file.exists() and csv_file.exists():
        count = load_csv_into_sqlite(str(csv_file), str(db_file))
        print(f"Auto-initialized SQLite DB '{db_file}' with {count} records.")


@app.get("/")
async def serve_frontend():
    html_file = resolve_frontend_path()
    return FileResponse(html_file, media_type="text/html")


class ChatRequest(BaseModel):
    session_id: str
    message: str


def get_gemini_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in environment variables.",
        )
    return genai.Client(api_key=api_key)


def get_db() -> sqlite3.Connection:
    db_file = resolve_path(DB_PATH)
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    return conn


def extract_legal_issues_and_keywords(client: genai.Client, user_matter: str) -> dict:
    prompt = f"""
    Analyze the user's real-time legal matter or dispute.
    Return JSON with:
    - "is_realtime_matter": boolean
    - "identified_issues": list of 1-3 concise legal issues
    - "search_keywords": list of 4-8 clean alphanumeric legal keywords/terms (no punctuation)

    User Input: {user_matter}
    """

    res = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    try:
        parsed = json.loads(res.text or "{}")
        clean_terms = []
        for kw in parsed.get("search_keywords", []):
            alnum = " ".join(re.findall(r"[A-Za-z0-9]+", str(kw)))
            if alnum:
                clean_terms.append(alnum)
        return {
            "is_realtime_matter": bool(parsed.get("is_realtime_matter", True)),
            "identified_issues": parsed.get("identified_issues", []),
            "search_keywords": clean_terms[:8],
        }
    except json.JSONDecodeError:
        tokens = re.findall(r"[A-Za-z0-9]{3,}", user_matter)
        return {
            "is_realtime_matter": True,
            "identified_issues": ["General Legal Matter"],
            "search_keywords": tokens[:6],
        }


def retrieve_matching_precedents_fts(keywords: list[str], limit: int = 6) -> list[dict]:
    conn = get_db()
    cursor = conn.cursor()

    try:
        # Check if FTS5 table exists
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='judgments_fts';"
        )
        has_fts = cursor.fetchone() is not None

        if has_fts and keywords:
            fts_expr = " OR ".join(f'"{kw}"' for kw in keywords if kw.strip())
            if fts_expr:
                cursor.execute(
                    """
                    SELECT j.*
                    FROM judgments_fts f
                    JOIN judgments j ON j.rowid = f.rowid
                    WHERE judgments_fts MATCH ?
                    ORDER BY bm25(judgments_fts)
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                )
                rows = [dict(r) for r in cursor.fetchall()]
                if rows:
                    return rows

        cursor.execute("SELECT * FROM judgments LIMIT ?;", (limit,))
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


@app.post("/api/chat")
async def analyze_matter_endpoint(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    client = get_gemini_client()
    analysis_meta = extract_legal_issues_and_keywords(client, req.message)
    matched_judgments = retrieve_matching_precedents_fts(
        analysis_meta["search_keywords"], limit=6
    )

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            message TEXT NOT NULL,
            matched_cases TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(
        "SELECT role, message FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT 6",
        (req.session_id,),
    )
    history = list(reversed([dict(r) for r in cursor.fetchall()]))

    system_instruction = """
    You are an AI Legal Research Assistant that maps real-time legal matters to historical government judgments stored in SQLite.
    Rules:
    1. Ground your analysis strictly in the Retrieved Historical Judgments provided below. Never invent case names, citations, or holdings.
    2. Clearly present:
       - Identified Legal Issue(s)
       - Applicable Historical Precedent(s) with exact case_title, judgment_id, year, and citation_ref
       - How the Precedent(s) Apply to the user's real-time facts
    3. If no retrieved record directly matches the real-time matter's domain, state that clearly and summarize what is present in the retrieved records.
    4. End with a short note that this is automated precedent research from the dataset, not formal legal counsel.
    """

    prompt = f"""
    Extracted Legal Issues: {json.dumps(analysis_meta["identified_issues"])}
    Search Keywords Used: {json.dumps(analysis_meta["search_keywords"])}

    Retrieved Historical Judgments from SQLite:
    {json.dumps(matched_judgments, indent=2)}

    Recent Conversation History:
    {json.dumps(history, indent=2)}

    User Real-Time Matter / Query:
    {req.message}
    """

    ai_res = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    reply_text = ai_res.text or ""

    matched_titles = [
        f"{j.get('case_title', 'Unknown')} ({j.get('citation_ref', j.get('judgment_id', ''))})"
        for j in matched_judgments
    ]

    cursor.execute(
        "INSERT INTO chat_history (session_id, role, message, matched_cases) VALUES (?, ?, ?, ?)",
        (req.session_id, "user", req.message, json.dumps(matched_titles)),
    )
    cursor.execute(
        "INSERT INTO chat_history (session_id, role, message, matched_cases) VALUES (?, ?, ?, ?)",
        (req.session_id, "assistant", reply_text, json.dumps(matched_titles)),
    )
    conn.commit()
    conn.close()

    return {
        "reply": reply_text,
        "identified_issues": analysis_meta["identified_issues"],
        "keywords_used": analysis_meta["search_keywords"],
        "matched_cases": matched_titles,
        "records_used": len(matched_judgments),
    }


@app.post("/api/upload-csv")
async def upload_csv_endpoint(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    data = await file.read()
    csv_file = resolve_path(CSV_PATH)
    db_file = resolve_path(DB_PATH)

    with open(csv_file, "wb") as f:
        f.write(data)

    try:
        rows_count = load_csv_into_sqlite(str(csv_file), str(db_file))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV import failed: {e}")

    return {
        "message": "SQLite database & FTS5 index updated successfully.",
        "rows_imported": rows_count,
    }


@app.get("/api/judgments")
async def list_all_judgments():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM judgments LIMIT 50;")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"judgments": rows}