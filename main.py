import json
import re
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5-coder:7b"
OLLAMA_TIMEOUT = 120.0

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


async def generate_questions(code: str) -> dict:
    prompt = (
        f"{SYSTEM_PROMPT}\n\nCode to analyze:\n\n{code}\n\n"
        "Return JSON with this exact structure:\n"
        '{"questions": [{"q": "...", "options": ["A", "B", "C", "D"], "answer": 0, "explanation": "..."}]}'
    )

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

    raw = r.json().get("response", "")

    json_match = re.search(r"\{[\s\S]*\}", raw)
    if not json_match:
        raise HTTPException(502, "Ollama returned non-JSON response")

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        raise HTTPException(502, "Ollama returned malformed JSON")

    questions = data.get("questions", [])
    if not questions:
        raise HTTPException(502, "No questions in Ollama response")

    return {"questions": questions}


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html = Path("index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    owner, repo = parse_repo(req.repo_url)
    code = await fetch_code_files(owner, repo)
    return await generate_questions(code)
