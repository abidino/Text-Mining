"""
Demo Server — Side-by-side comparison of Baseline vs Pipeline RAG answers.

Starts a local web server with:
- GET /           → Demo UI (HTML)
- POST /api/ask   → Queries both collections and returns answers

Usage:
    python scripts/DemoServer.py

Environment variables (optional):
    EVAL_PROVIDER  — "ollama" or "openai" (default: ollama)
    EVAL_BASE_URL  — LLM base URL (default: http://localhost:11434)
    EVAL_MODEL     — Model name (default: gemma3:270m)
    DEMO_PORT      — Server port (default: 8888)
"""

import json
import os
import sys
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

# Add project root to path
projectRoot = Path(__file__).parent.parent
sys.path.insert(0, str(projectRoot))

from src.infrastructure.config import PipelineConfig
from src.infrastructure.connector import LlmConnector
from src.infrastructure.repository.VectorStoreRepositoryImpl import VectorStoreRepositoryImpl

CHROMA_DIR = projectRoot / "data" / "evaluation" / "chromadb"


class DemoApplication:
    """Application context holding shared resources."""

    def __init__(self):
        self.config = PipelineConfig()
        self.vectorStore = VectorStoreRepositoryImpl(
            persistDirectory=CHROMA_DIR
        )
        self.availableModels = [
            model.strip()
            for model in os.getenv("EVAL_MODELS", "gemma3:270m,llama3.2").split(",")
            if model.strip()
        ]
        # Pre-build connectors for each model
        self.llmConnectors = {
            modelName: LlmConnector(
                baseUrl=self.config.evalBaseUrl,
                modelName=modelName,
                provider=self.config.evalProvider,
                timeout=self.config.evalTimeout,
                maxRetries=2,
            )
            for modelName in self.availableModels
        }
        print(f"[DemoServer] Models: {', '.join(self.availableModels)}")
        print(f"[DemoServer] Provider: {self.config.evalProvider} @ {self.config.evalBaseUrl}")
        print(f"[DemoServer] ChromaDB: {CHROMA_DIR}")

    def retrieveContext(self, collectionName: str, question: str, topK: int = 3) -> dict:
        """Retrieve documents and return context + metadata."""
        results = self.vectorStore.query(collectionName, [question], numberOfResults=topK)

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        contextParts = []
        sources = []
        for i, (document, metadata) in enumerate(zip(documents, metadatas)):
            if "answer" in metadata:
                contextParts.append(f"Q: {document}\nA: {metadata['answer']}")
            else:
                contextParts.append(document)

            sources.append({
                "rank": i + 1,
                "source": metadata.get("source_file", metadata.get("source", "unknown")),
                "distance": round(distances[i], 4) if i < len(distances) else None,
                "preview": document[:150] + "..." if len(document) > 150 else document,
            })

        context = "\n\n---\n\n".join(contextParts)
        return {"context": context, "sources": sources}

    def generateAnswer(self, question: str, context: str, modelName: str) -> str:
        """Generate answer using selected LLM with retrieved context."""
        prompt = (
            "You are a helpful assistant for Spring Framework questions. "
            "Answer the question based ONLY on the provided context. "
            "If the context doesn't contain enough information, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        connector = self.llmConnectors.get(modelName) or self.llmConnectors[self.availableModels[0]]
        result = connector.generate(prompt, temperature=0.3)
        if result:
            return result
        return "[ERROR: LLM call failed]"

    def askBoth(self, question: str, modelName: str) -> dict:
        """Query both baseline and pipeline with selected model, return side-by-side results."""
        startTime = time.time()

        # Baseline (E1 — raw chunks)
        baselineRetrieval = self.retrieveContext("e1_raw_chunks", question)
        baselineAnswer = self.generateAnswer(question, baselineRetrieval["context"], modelName)

        # Pipeline (E4 — QA pairs)
        pipelineRetrieval = self.retrieveContext("e4_qa_pipeline", question)
        pipelineAnswer = self.generateAnswer(question, pipelineRetrieval["context"], modelName)

        elapsedTime = time.time() - startTime

        return {
            "question": question,
            "baseline": {
                "answer": baselineAnswer,
                "sources": baselineRetrieval["sources"],
            },
            "pipeline": {
                "answer": pipelineAnswer,
                "sources": pipelineRetrieval["sources"],
            },
            "metadata": {
                "model": modelName,
                "provider": self.config.evalProvider,
                "elapsedSeconds": round(elapsedTime, 2),
                "availableModels": self.availableModels,
            },
        }


# Global application instance (initialized on startup)
app: DemoApplication = None


class DemoRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the demo server."""

    def do_GET(self):
        parsedPath = urlparse(self.path)
        if parsedPath.path == "/" or parsedPath.path == "/index.html":
            self.serveHtml()
        elif parsedPath.path == "/api/models":
            self.sendJson({"models": app.availableModels})
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsedPath = urlparse(self.path)
        if parsedPath.path == "/api/ask":
            self.handleAsk()
        else:
            self.send_error(404, "Not Found")

    def handleAsk(self):
        """Handle POST /api/ask — query both collections with selected model."""
        contentLength = int(self.headers.get("Content-Length", 0))
        requestBody = self.rfile.read(contentLength).decode("utf-8")

        try:
            requestData = json.loads(requestBody)
            question = requestData.get("question", "").strip()
            modelName = requestData.get("model", app.availableModels[0]).strip()

            if not question:
                self.sendJson({"error": "Question is required"}, statusCode=400)
                return

            if modelName not in app.availableModels:
                modelName = app.availableModels[0]

            print(f"[DemoServer] Question: {question} | Model: {modelName}")
            result = app.askBoth(question, modelName)
            print(f"[DemoServer] Answered in {result['metadata']['elapsedSeconds']}s")
            self.sendJson(result)

        except json.JSONDecodeError:
            self.sendJson({"error": "Invalid JSON"}, statusCode=400)
        except Exception as e:
            print(f"[DemoServer] Error: {e}")
            self.sendJson({"error": str(e)}, statusCode=500)

    def sendJson(self, data: dict, statusCode: int = 200):
        """Send JSON response."""
        responseBody = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(statusCode)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(responseBody)))
        self.end_headers()
        self.wfile.write(responseBody)

    def serveHtml(self):
        """Serve the demo HTML page."""
        htmlContent = DEMO_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(htmlContent)))
        self.end_headers()
        self.wfile.write(htmlContent)

    def log_message(self, format, *args):
        """Suppress default access logs."""
        pass


DEMO_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG Demo — Baseline vs Pipeline</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #fff;
            color: #1a1a1a;
            line-height: 1.6;
            padding: 2rem;
            max-width: 1400px;
            margin: 0 auto;
        }
        h1 { font-size: 1.8rem; font-weight: 700; margin-bottom: 0.5rem; }
        .subtitle { color: #666; font-size: 0.95rem; margin-bottom: 2rem; }

        .search-container {
            display: flex;
            gap: 0.75rem;
            margin-bottom: 2rem;
            align-items: center;
        }
        .search-input {
            flex: 1;
            padding: 0.85rem 1.2rem;
            font-size: 1rem;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            outline: none;
            transition: border-color 0.2s;
        }
        .search-input:focus { border-color: #2563eb; }
        .search-input::placeholder { color: #999; }

        .model-select {
            padding: 0.85rem 1rem;
            font-size: 0.95rem;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            outline: none;
            background: #fff;
            cursor: pointer;
            color: #1a1a1a;
            transition: border-color 0.2s;
            min-width: 160px;
        }
        .model-select:focus { border-color: #2563eb; }

        .search-button {
            padding: 0.85rem 1.8rem;
            font-size: 1rem;
            font-weight: 600;
            background: #2563eb;
            color: #fff;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: background 0.2s;
            white-space: nowrap;
        }
        .search-button:hover { background: #1d4ed8; }
        .search-button:disabled { background: #93c5fd; cursor: not-allowed; }

        .results-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
            margin-bottom: 2rem;
        }
        .result-card {
            border: 1px solid #e5e7eb;
            border-radius: 12px;
            padding: 1.5rem;
            transition: box-shadow 0.2s;
        }
        .result-card:hover { box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
        .result-card.baseline { border-top: 4px solid #f59e0b; }
        .result-card.pipeline { border-top: 4px solid #10b981; }

        .card-header { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1rem; }
        .card-badge {
            padding: 0.25rem 0.6rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .card-badge.baseline { background: #fef3c7; color: #92400e; }
        .card-badge.pipeline { background: #d1fae5; color: #065f46; }
        .card-title { font-size: 1.1rem; font-weight: 600; }

        .answer-text {
            font-size: 0.95rem;
            line-height: 1.7;
            color: #333;
            white-space: pre-wrap;
            word-wrap: break-word;
            min-height: 80px;
        }
        .sources-section { margin-top: 1.2rem; padding-top: 1rem; border-top: 1px solid #f3f4f6; }
        .sources-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: #666;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.5rem;
        }
        .source-item {
            font-size: 0.82rem;
            color: #555;
            padding: 0.4rem 0;
            border-bottom: 1px solid #f9fafb;
        }
        .source-item:last-child { border-bottom: none; }
        .source-rank {
            display: inline-block;
            width: 20px; height: 20px; line-height: 20px;
            text-align: center;
            background: #f3f4f6;
            border-radius: 50%;
            font-size: 0.7rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .source-distance { float: right; color: #999; font-size: 0.75rem; }

        .metadata-bar {
            display: flex;
            gap: 1.5rem;
            padding: 0.8rem 1.2rem;
            background: #f9fafb;
            border-radius: 8px;
            font-size: 0.85rem;
            color: #666;
        }
        .metadata-bar span { display: flex; align-items: center; gap: 0.3rem; }

        .loading { display: none; text-align: center; padding: 3rem; color: #666; }
        .loading.active { display: block; }
        .spinner {
            width: 36px; height: 36px;
            border: 3px solid #e5e7eb;
            border-top-color: #2563eb;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin: 0 auto 1rem;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        .empty-state { text-align: center; padding: 4rem 2rem; color: #999; }
        .empty-state p { font-size: 1.1rem; }

        .error-message {
            background: #fef2f2;
            border: 1px solid #fecaca;
            color: #991b1b;
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            display: none;
        }

        @media (max-width: 768px) {
            body { padding: 1rem; }
            h1 { font-size: 1.4rem; }
            .results-grid { grid-template-columns: 1fr; }
            .search-container { flex-direction: column; }
            .search-button, .model-select { width: 100%; }
            .metadata-bar { flex-direction: column; gap: 0.5rem; }
        }
    </style>
</head>
<body>
    <h1>🔍 RAG Demo — Baseline vs Pipeline</h1>
    <p class="subtitle">Spring Framework hakkında bir soru sorun, hem raw-chunk baseline hem de QA pipeline cevabını yan yana görün.</p>

    <div class="search-container">
        <input type="text" class="search-input" id="questionInput"
               placeholder="Örn: How does Spring Boot auto-configuration work?"
               autofocus>
        <select class="model-select" id="modelSelect">
            <option value="">Yükleniyor...</option>
        </select>
        <button class="search-button" id="askButton" onclick="askQuestion()">Sor</button>
    </div>

    <div class="error-message" id="errorMessage"></div>

    <div class="loading" id="loading">
        <div class="spinner"></div>
        <p id="loadingText">LLM cevap üretiyor... (iki koleksiyon sorgulanıyor)</p>
    </div>

    <div id="resultsArea">
        <div class="empty-state" id="emptyState">
            <p>Bir soru sorarak başlayın ↑</p>
        </div>
    </div>

    <script>
        const questionInput = document.getElementById('questionInput');
        const modelSelect = document.getElementById('modelSelect');
        const askButton = document.getElementById('askButton');
        const loading = document.getElementById('loading');
        const loadingText = document.getElementById('loadingText');
        const resultsArea = document.getElementById('resultsArea');
        const errorMessage = document.getElementById('errorMessage');
        const emptyState = document.getElementById('emptyState');

        // Load available models on startup
        async function loadModels() {
            try {
                const response = await fetch('/api/models');
                const data = await response.json();
                modelSelect.innerHTML = '';
                data.models.forEach(model => {
                    const option = document.createElement('option');
                    option.value = model;
                    option.textContent = model;
                    modelSelect.appendChild(option);
                });
            } catch (e) {
                modelSelect.innerHTML = '<option value="gemma3:270m">gemma3:270m</option>';
            }
        }
        loadModels();

        questionInput.addEventListener('keydown', function(event) {
            if (event.key === 'Enter' && !askButton.disabled) askQuestion();
        });

        async function askQuestion() {
            const question = questionInput.value.trim();
            const model = modelSelect.value;
            if (!question) return;

            askButton.disabled = true;
            loading.classList.add('active');
            loadingText.textContent = `${model} ile cevap üretiliyor... (iki koleksiyon sorgulanıyor)`;
            errorMessage.style.display = 'none';
            emptyState.style.display = 'none';

            try {
                const response = await fetch('/api/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: question, model: model }),
                });

                const data = await response.json();
                if (!response.ok) throw new Error(data.error || 'Server error');
                renderResults(data);
            } catch (error) {
                errorMessage.textContent = '❌ Hata: ' + error.message;
                errorMessage.style.display = 'block';
            } finally {
                askButton.disabled = false;
                loading.classList.remove('active');
            }
        }

        function renderResults(data) {
            const html = `
                <div class="results-grid">
                    ${renderCard('baseline', 'E1 — Baseline (Raw Chunks)', data.baseline)}
                    ${renderCard('pipeline', 'E4 — Pipeline (QA Pairs)', data.pipeline)}
                </div>
                <div class="metadata-bar">
                    <span>🤖 Model: <strong>${data.metadata.model}</strong></span>
                    <span>🔌 Provider: <strong>${data.metadata.provider}</strong></span>
                    <span>⏱️ Süre: <strong>${data.metadata.elapsedSeconds}s</strong></span>
                </div>
            `;
            resultsArea.innerHTML = html;
        }

        function renderCard(type, title, result) {
            const sourcesHtml = result.sources.map(s => `
                <div class="source-item">
                    <span class="source-rank">${s.rank}</span>
                    ${s.source}
                    ${s.distance !== null ? `<span class="source-distance">${s.distance}</span>` : ''}
                </div>
            `).join('');

            return `
                <div class="result-card ${type}">
                    <div class="card-header">
                        <span class="card-badge ${type}">${type}</span>
                        <span class="card-title">${title}</span>
                    </div>
                    <div class="answer-text">${escapeHtml(result.answer)}</div>
                    <div class="sources-section">
                        <div class="sources-title">Kaynaklar (Top-3)</div>
                        ${sourcesHtml}
                    </div>
                </div>
            `;
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>"""


def main():
    global app

    port = int(os.getenv("DEMO_PORT", "8888"))

    print("=" * 60)
    print("  RAG DEMO SERVER — Baseline vs Pipeline")
    print("=" * 60)
    print()

    app = DemoApplication()

    print()
    print(f"[DemoServer] Starting on http://localhost:{port}")
    print(f"[DemoServer] Press Ctrl+C to stop")
    print()

    server = HTTPServer(("0.0.0.0", port), DemoRequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DemoServer] Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
