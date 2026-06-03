import json
import os
import re
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

# --- AI backend config ---
AI_BACKEND = os.getenv("AI_BACKEND", "gemini")  # "ollama" or "gemini"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
GEMINI_TIMEOUT = 60.0
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5-coder:7b"
OLLAMA_TIMEOUT = 360.0

# --- Other config ---
GITHUB_API = "https://api.github.com"
CODE_EXTENSIONS = {".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs", ".go", ".rb", ".php", ".kt", ".rs"}

SYSTEM_PROMPT = (
    "You are an anti-plagiarism quiz generator. Analyze the code and generate exactly 10 "
    "multiple-choice questions that ONLY the real author could answer. Focus on: specific "
    "variable names, exact logic, specific function names, why certain approaches were chosen. "
    "Questions in Russian. Respond ONLY with valid JSON, no markdown."
)


class AnalyzeRequest(BaseModel):
    repo_url: str


def parse_repo(url: str) -> tuple[str, str]:
    url = url.strip().rstrip("/")
    match = re.search(r"github\.com/([^/]+)/([^/]+)", url)
    if not match:
        raise HTTPException(400, "Invalid GitHub URL")
    return match.group(1), match.group(2)


async def fetch_code_files(owner: str, repo: str) -> str:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    collected: list[str] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            r = await client.get(f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/HEAD?recursive=1", headers=headers)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise HTTPException(404, f"Repo not found or not accessible: {e.response.status_code}")
        except httpx.RequestError as e:
            raise HTTPException(502, f"GitHub API error: {e}")

        tree = r.json().get("tree", [])
        code_files = [
            item for item in tree
            if item["type"] == "blob" and Path(item["path"]).suffix in CODE_EXTENSIONS
        ][:5]

        if not code_files:
            raise HTTPException(422, "No supported code files found in repository")

        for item in code_files:
            try:
                raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{item['path']}"
                rc = await client.get(raw_url, headers={"Accept": "text/plain"})
                rc.raise_for_status()
                content = rc.text[:3000]
                collected.append(f"# File: {item['path']}\n{content}")
            except Exception:
                continue

    if not collected:
        raise HTTPException(502, "Could not fetch any file contents")

    return "\n\n".join(collected)


def _parse_ai_response(raw: str, backend: str) -> dict:
    json_match = re.search(r"\{[\s\S]*\}", raw)
    if not json_match:
        raise HTTPException(502, f"{backend} returned non-JSON response")
    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        raise HTTPException(502, f"{backend} returned malformed JSON")
    questions = data.get("questions", [])
    if not questions:
        raise HTTPException(502, f"No questions in {backend} response")
    return {"questions": questions}


async def _call_gemini(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise HTTPException(500, "GEMINI_API_KEY is not set")
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3},
    }
    async with httpx.AsyncClient(timeout=GEMINI_TIMEOUT) as client:
        try:
            r = await client.post(GEMINI_URL, json=payload)
            r.raise_for_status()
        except httpx.TimeoutException:
            raise HTTPException(504, "Gemini timed out")
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:300] if e.response.text else str(e.response.status_code)
            raise HTTPException(502, f"Gemini API error {e.response.status_code}: {detail}")
        except httpx.RequestError as e:
            raise HTTPException(502, f"Cannot reach Gemini API: {e}")
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


async def _call_ollama(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3},
    }
    async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
        try:
            r = await client.post(OLLAMA_URL, json=payload)
            r.raise_for_status()
        except httpx.TimeoutException:
            raise HTTPException(504, "Ollama timed out — model may still be loading, try again")
        except httpx.RequestError:
            raise HTTPException(502, "Cannot reach Ollama at localhost:11434 — is it running?")
    return r.json().get("response", "")


async def generate_questions(code: str) -> dict:
    prompt = (
        f"{SYSTEM_PROMPT}\n\nCode to analyze:\n\n{code}\n\n"
        "Return JSON with this exact structure:\n"
        '{"questions": [{"q": "...", "options": ["A", "B", "C", "D"], "answer": 0, "explanation": "..."}]}'
    )

    if AI_BACKEND == "gemini":
        raw = await _call_gemini(prompt)
    else:
        raw = await _call_ollama(prompt)

    return _parse_ai_response(raw, AI_BACKEND)


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html = Path("index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    owner, repo = parse_repo(req.repo_url)
    code = await fetch_code_files(owner, repo)
    return await generate_questions(code)
