# 📚 Product Requirements Document (PRD)
## Academic Research Assistant Agent — Agentic AI System
**CA-Activity 1 | Group Activity | 15 Marks**

---

## 📋 Document Info

| Field | Detail |
|---|---|
| Project Name | Academic Research Assistant Agent |
| Type | Advanced Agentic AI System (LangGraph-based) |
| Framework | LangGraph + LangChain |
| LLM Provider | NVIDIA NIM → `mistralai/mistral-large-3-675b-instruct-2512` |
| Architecture | Stateful Multi-Node Graph Agent |
| Memory | Windowed Conversational Memory (last 5 exchanges) |
| Interface | FastAPI Backend + HTML/JS Frontend |
| Assignment | CA Lab Activity 1 — Agentic AI |
| Marks | 15 |
| Team Size | 3 Students |

---

## 1. Project Overview

### 1.1 Problem Statement
> Build an **Academic Research Assistant Agent** using LangGraph and an NVIDIA NIM-powered LLM. The agent accepts natural language research queries, autonomously searches multiple free academic databases, reads and summarizes PDF papers, identifies research gaps, compares papers, generates citations, and suggests follow-up questions — all within a multi-turn conversational interface backed by a FastAPI server.

### 1.2 Why This Is Advanced

| Standard Agent | This Agent |
|---|---|
| Linear tool calls | **LangGraph stateful graph** — nodes branch conditionally |
| Single data source | **4 academic APIs** — arXiv, Semantic Scholar, Unpaywall, CrossRef |
| Answer and forget | **Windowed memory** — remembers last 5 exchanges |
| One interaction mode | **3 modes** — Q&A, multi-turn chat, PDF upload + query |

### 1.3 Scope
- ✅ Academic paper search across 4 free APIs
- ✅ PDF ingestion and RAG-based Q&A
- ✅ Citation generation (APA + MLA)
- ✅ Research gap identification
- ✅ Side-by-side paper comparison
- ✅ Follow-up question suggestions
- ✅ Windowed conversational memory (last 5 exchanges)
- ✅ FastAPI backend + HTML frontend
- ❌ No paywalled sources, no user accounts, no persistent storage

---

## 2. Learning Objectives Mapping

| Objective | How This Project Covers It |
|---|---|
| Agentic AI beyond classical agents | LangGraph graph routes between specialized nodes dynamically |
| LLMs as reasoning agents | Agent decides which API to call, in what order, based on query type |
| Tool-using, planning, memory agents | 7 tools; windowed memory; multi-step ReAct planning |
| Classical vs Modern comparison | Part C explicitly contrasts both with concrete examples |

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│              FastAPI Backend + HTML/JS Frontend                 │
│    [ Text Query ]  [ PDF Upload ]  [ Follow-up Chat ]           │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                   LANGGRAPH STATE MACHINE                       │
│                                                                 │
│   ┌─────────────┐     ┌──────────────┐     ┌───────────────┐   │
│   │  ROUTER     │────▶│  RESEARCHER  │────▶│  SYNTHESIZER  │   │
│   │  NODE       │     │  NODE        │     │  NODE         │   │
│   │             │     │              │     │               │   │
│   │ Classifies  │     │ Calls tools  │     │ Merges tool   │   │
│   │ query type  │     │ in parallel  │     │ outputs into  │   │
│   │             │     │              │     │ final answer  │   │
│   └─────────────┘     └──────┬───────┘     └───────┬───────┘   │
│                              │                     │           │
│                    ┌─────────▼─────────┐           │           │
│                    │  ADVANCED NODE    │           │           │
│                    │                   │           │           │
│                    │ Citation / Gap /  │           │           │
│                    │ Compare / Suggest │           │           │
│                    └───────────────────┘           │           │
│                                                    │           │
│   ┌─────────────────────────────────────────────── ▼ ───────┐  │
│   │              WINDOWED MEMORY (last 5 exchanges)         │  │
│   └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
   ┌─────────────┐ ┌────────────┐ ┌─────────────┐
   │   arXiv     │ │ Semantic   │ │  Unpaywall  │
   │   API       │ │ Scholar API│ │  + CrossRef │
   └─────────────┘ └────────────┘ └─────────────┘
```

### 3.1 LangGraph Node Descriptions

| Node | Role | Triggers When |
|---|---|---|
| **Router Node** | Classifies query intent | Every new user message |
| **Researcher Node** | Calls academic search tools | Query needs paper retrieval |
| **PDF Node** | Ingests + chunks + queries PDF | User uploads a paper |
| **Advanced Node** | Runs citation/gap/compare/suggest tools | After papers are retrieved |
| **Synthesizer Node** | Merges all outputs into final response | Always — last node before output |

---

## 4. Agent Design (Part A)

### 4.1 Agent Role
> An autonomous academic research assistant that understands research queries, searches multiple scholarly databases in parallel, reads uploaded PDFs, identifies knowledge gaps, generates properly formatted citations, compares papers, and suggests intelligent follow-up questions — all within a persistent multi-turn conversation.

### 4.2 Tools Used (7 Tools)

| # | Tool | Type | Purpose | API / Library |
|---|---|---|---|---|
| 1 | `ArxivSearchTool` | External API | Search papers on arXiv by keyword/topic | `arxiv` Python lib (free) |
| 2 | `SemanticScholarTool` | External API | Search + fetch paper metadata, abstracts, citations | Semantic Scholar API (free) |
| 3 | `UnpaywallTool` | External API | Fetch free full-text PDF URLs for papers by DOI | Unpaywall API (free) |
| 4 | `CrossRefTool` | External API | Fetch citation metadata, DOIs, author info | CrossRef API (free) |
| 5 | `PDFReaderTool` | Local RAG tool | Chunk + embed uploaded PDF, answer questions via RAG | `PyMuPDF` + `FAISS` |
| 6 | `CitationGeneratorTool` | Python function | Format paper metadata into APA or MLA citation | Pure Python |
| 7 | `ResearchAnalysisTool` | LLM-powered tool | Identify gaps, compare papers, suggest follow-ups | NVIDIA NIM call with structured prompt |

### 4.3 Memory Design

```
ConversationBufferWindowMemory(k=5)
```

- Keeps the last **5 human + AI exchange pairs**
- Injected into every LangGraph node's system prompt as context
- Enables follow-up questions like "compare the second paper to this one"
- Resets on new session (no persistence between browser refreshes)

### 4.4 Planning Strategy — LangGraph ReAct

```
START
  │
  ▼
[Router Node] ──── classifies intent ────▶ [Researcher Node]
                                                    │
                          ┌─────────────────────────┤
                          ▼                         ▼
                  [PDF Node]              [Advanced Node]
                  (if PDF uploaded)       (citation/gap/compare)
                          │                         │
                          └──────────┬──────────────┘
                                     ▼
                             [Synthesizer Node]
                                     │
                                     ▼
                                   END
```

### 4.5 Query Classification (Router Node)

| Intent | Example Query | Route |
|---|---|---|
| `search` | "Find papers on transformer attention mechanisms" | → Researcher Node |
| `pdf_qa` | "What methodology did this paper use?" (with PDF) | → PDF Node |
| `analysis` | "What are the research gaps in these papers?" | → Advanced Node |
| `followup` | "Tell me more about the second paper" | → Researcher + Synthesizer |

---

## 5. NVIDIA NIM Integration

### 5.1 LLM Provider Details

| Field | Value |
|---|---|
| Provider | NVIDIA NIM |
| Model | `mistralai/mistral-large-3-675b-instruct-2512` |
| Endpoint | `https://integrate.api.nvidia.com/v1/chat/completions` |
| Auth | Bearer token via `NVIDIA_API_KEY` env variable |
| Streaming | Supported (`text/event-stream`) |
| Cost | Free tier available for new accounts at [build.nvidia.com](https://build.nvidia.com) |

### 5.2 Environment Variables

All secrets and configuration must be stored in a `.env` file and loaded via `python-dotenv`. **Never hardcode keys in source code.**

```
# .env
NVIDIA_API_KEY=your_nvidia_nim_api_key_here
UNPAYWALL_EMAIL=your_email@example.com
APP_HOST=0.0.0.0
APP_PORT=8000
```

Load in Python:
```python
from dotenv import load_dotenv
import os

load_dotenv()

NVIDIA_API_KEY  = os.getenv("NVIDIA_API_KEY")
UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL")
APP_HOST        = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT        = int(os.getenv("APP_PORT", 8000))
```

### 5.3 NVIDIA NIM API Usage Example

The following is the canonical pattern for calling the NVIDIA NIM endpoint used throughout this project. Streaming is enabled by default for real-time token output.

```python
import requests
import os
from dotenv import load_dotenv

load_dotenv()

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

stream = True

headers = {
    "Authorization": f"Bearer {NVIDIA_API_KEY}",
    "Accept": "text/event-stream" if stream else "application/json"
}

payload = {
    "model": "mistralai/mistral-large-3-675b-instruct-2512",
    "messages": [{"role": "user", "content": "Your prompt here"}],
    "max_tokens": 2048,
    "temperature": 0.15,
    "top_p": 1.00,
    "frequency_penalty": 0.00,
    "presence_penalty": 0.00,
    "stream": stream
}

response = requests.post(INVOKE_URL, headers=headers, json=payload)

if stream:
    for line in response.iter_lines():
        if line:
            print(line.decode("utf-8"))
else:
    print(response.json())
```

> **Note:** `NVIDIA_API_KEY` is loaded from the environment via `os.getenv()`. Never pass the key as a string literal in code.

### 5.4 LangChain Integration

To wire the NVIDIA NIM endpoint into LangChain (used by LangGraph nodes):

```python
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="mistralai/mistral-large-3-675b-instruct-2512",
    openai_api_base="https://integrate.api.nvidia.com/v1",
    openai_api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0.15,
    max_tokens=2048,
    streaming=True
)
```

---

## 6. Tools Specification

### Tool 1 — ArxivSearchTool

```python
import arxiv
from langchain.tools import tool

@tool
def arxiv_search_tool(query: str) -> str:
    """Search arXiv for academic papers on a given topic. Returns top 3 results."""
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=3,
                          sort_by=arxiv.SortCriterion.Relevance)
    results = []
    for paper in client.results(search):
        results.append({
            "title": paper.title,
            "authors": [a.name for a in paper.authors],
            "published": paper.published.strftime("%Y-%m-%d"),
            "abstract": paper.summary[:300] + "...",
            "pdf_url": paper.pdf_url,
            "arxiv_id": paper.entry_id
        })
    return str(results)
```

---

### Tool 2 — SemanticScholarTool

```python
import requests
from langchain.tools import tool

@tool
def semantic_scholar_tool(query: str) -> str:
    """Search Semantic Scholar for academic papers with citation metadata."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": 3,
        "fields": "title,authors,year,citationCount,abstract,externalIds"
    }
    response = requests.get(url, params=params)
    data = response.json()
    return str(data.get("data", []))
```

---

### Tool 3 — UnpaywallTool

```python
import os
import requests
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

@tool
def unpaywall_tool(doi: str) -> str:
    """Find a free legal PDF download URL for a paper given its DOI via Unpaywall."""
    email = os.getenv("UNPAYWALL_EMAIL")
    url = f"https://api.unpaywall.org/v2/{doi}?email={email}"
    response = requests.get(url)
    data = response.json()
    oa_url = data.get("best_oa_location", {})
    pdf_url = oa_url.get("url_for_pdf", "No free PDF available")
    return f"Title: {data.get('title')}\nFree PDF: {pdf_url}"
```

---

### Tool 4 — CrossRefTool

```python
@tool
def crossref_tool(title: str) -> str:
    """Fetch citation metadata from CrossRef for a given paper title."""
    url = "https://api.crossref.org/works"
    params = {"query.title": title, "rows": 1}
    response = requests.get(url, params=params)
    item = response.json()["message"]["items"][0]
    return str({
        "title": item.get("title", [""])[0],
        "doi": item.get("DOI"),
        "journal": item.get("container-title", [""])[0],
        "year": item.get("published", {}).get("date-parts", [[""]])[0][0],
        "authors": [f"{a.get('given','')} {a.get('family','')}"
                    for a in item.get("author", [])]
    })
```

---

### Tool 5 — PDFReaderTool (RAG)

```python
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def ingest_pdf(pdf_path: str):
    doc = fitz.open(pdf_path)
    text = "".join([page.get_text() for page in doc])
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.create_documents([text])
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

@tool
def pdf_reader_tool(query: str) -> str:
    """Answer a question based on the uploaded PDF paper using RAG."""
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n".join([d.page_content for d in docs])
    return context
```

---

### Tool 6 — CitationGeneratorTool

```python
@tool
def citation_generator_tool(paper_json: str, style: str = "APA") -> str:
    """Generate APA or MLA formatted citation from paper metadata JSON."""
    import json
    paper = json.loads(paper_json)
    authors = paper.get("authors", [])
    year    = paper.get("year", "n.d.")
    title   = paper.get("title", "Untitled")
    journal = paper.get("journal", "")
    doi     = paper.get("doi", "")

    if style.upper() == "APA":
        author_str = ", ".join(
            f"{a.split()[-1]}, {'. '.join([n[0] for n in a.split()[:-1]])+'.'}"
            for a in authors[:6]
        )
        return f"{author_str} ({year}). {title}. {journal}. https://doi.org/{doi}"
    elif style.upper() == "MLA":
        author_str = f"{authors[0].split()[-1]}, {authors[0].split()[0]}"
        return f'{author_str}. "{title}." {journal}, {year}. DOI: {doi}.'
    return "Unsupported citation style."
```

---

### Tool 7 — ResearchAnalysisTool

```python
@tool
def research_analysis_tool(papers_json: str, mode: str) -> str:
    """
    Analyze papers in one of 3 modes:
    - 'gaps':    Identify research gaps across the provided papers
    - 'compare': Compare methodologies, findings, and limitations
    - 'suggest': Generate 5 intelligent follow-up research questions
    """
    prompts = {
        "gaps":    f"Given these papers:\n{papers_json}\n\nIdentify 3-5 specific research gaps...",
        "compare": f"Given these papers:\n{papers_json}\n\nCompare them across: methodology, dataset, findings, limitations...",
        "suggest": f"Given these papers:\n{papers_json}\n\nSuggest 5 specific follow-up research questions..."
    }
    return llm.invoke(prompts[mode]).content
```

---

## 7. LangGraph State Definition

```python
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

class ResearchState(TypedDict):
    query:               str
    intent:              str
    search_results:      List[dict]
    pdf_context:         str
    analysis_output:     str
    citations:           List[str]
    memory:              List[dict]
    final_answer:        str
    suggested_questions: List[str]
```

---

## 8. FastAPI Backend Design

### Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/query` | Send a text research question |
| `POST` | `/upload-pdf` | Upload a PDF paper |
| `POST` | `/pdf-query` | Ask question about uploaded PDF |
| `GET` | `/history` | Get last 5 exchanges |
| `DELETE` | `/reset` | Clear memory and start new session |

### Example Request
```json
POST /query
{
  "query": "Find recent papers on RAG-based question answering",
  "mode": "search",
  "citation_style": "APA"
}
```

### Example Response
```json
{
  "answer": "Here are 3 relevant papers on RAG-based QA...",
  "citations": [
    "Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS."
  ],
  "research_gaps": ["Limited evaluation on non-English corpora..."],
  "suggested_questions": [
    "How does RAG perform on multi-hop reasoning tasks?"
  ],
  "sources": ["arxiv", "semantic_scholar"]
}
```

### FastAPI main.py Structure

```python
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from agent.graph import app as agent_app

load_dotenv()

api = FastAPI(title="Research Assistant Agent")
api.add_middleware(CORSMiddleware, allow_origins=["*"])

@api.post("/query")
async def query(request: QueryRequest):
    result = agent_app.invoke({
        "query": request.query,
        "memory": get_memory(),
    })
    return QueryResponse(
        answer=result["final_answer"],
        citations=result["citations"],
        research_gaps=result["analysis_output"],
        suggested_questions=result["suggested_questions"]
    )
```

### Frontend Layout

```
┌──────────────────────────────────────────────┐
│  🎓 Academic Research Assistant              │
├──────────────────────────────────────────────┤
│  [ Upload PDF ]  [ New Session ]             │
├──────────────────────────────────────────────┤
│                                              │
│  Chat history appears here...               │
│  Agent: Here are 3 papers on your topic...  │
│  Citations: [APA] [MLA]                      │
│  Research Gaps: [Show]                       │
│  Follow-up Questions: [Show]                 │
│                                              │
├──────────────────────────────────────────────┤
│  [ Type your research question...  ] [Send]  │
└──────────────────────────────────────────────┘
```

---

## 9. Tech Stack

| Component | Technology | Cost |
|---|---|---|
| Agent Framework | LangGraph + LangChain | Free |
| LLM | `mistralai/mistral-large-3-675b-instruct-2512` via NVIDIA NIM | Free tier |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Free |
| Vector Store | FAISS (local, in-memory) | Free |
| PDF Parsing | PyMuPDF (`fitz`) | Free |
| Academic Search | arXiv Python lib | Free |
| Academic Search | Semantic Scholar REST API | Free |
| Free PDF Finder | Unpaywall REST API | Free |
| Citation Metadata | CrossRef REST API | Free |
| Backend | FastAPI + Uvicorn | Free |
| Frontend | HTML + Vanilla JS | Free |
| Env Management | `python-dotenv` | Free |

### Installation

```bash
pip install langchain langgraph langchain-openai langchain-community \
            fastapi uvicorn arxiv requests pymupdf faiss-cpu \
            sentence-transformers pandas python-multipart python-dotenv
```

---

## 10. API Keys & Environment Configuration

| Service | Env Variable | Where to Get | Cost |
|---|---|---|---|
| NVIDIA NIM | `NVIDIA_API_KEY` | [build.nvidia.com](https://build.nvidia.com) | Free tier ✅ |
| Unpaywall | `UNPAYWALL_EMAIL` | Just your email address | Free ✅ |
| Semantic Scholar | *(none needed)* | — | Free ✅ |
| arXiv | *(none needed)* | — | Free ✅ |
| CrossRef | *(none needed)* | — | Free ✅ |

> **Total API keys needed: Just 1 (`NVIDIA_API_KEY`)**
> NVIDIA NIM provides free credits for new accounts at [build.nvidia.com](https://build.nvidia.com). No credit card required for the free tier.

### .env Template

```bash
# Copy this to a file named .env — never commit .env to git
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxx
UNPAYWALL_EMAIL=your_email@example.com
APP_HOST=0.0.0.0
APP_PORT=8000
```

Add `.env` to your `.gitignore`:

```bash
echo ".env" >> .gitignore
```

---

## 11. Classical vs Modern Agent Comparison (Part C)

| Dimension | Classical Agent | This Modern Agent |
|---|---|---|
| Decision Logic | Rule-based if-else tree | LangGraph node routing via LLM classification |
| Planning | Static hardcoded pipeline | Dynamic graph — nodes activate conditionally |
| Memory | No memory whatsoever | Windowed memory — last 5 exchanges persist |
| Tool Use | Fixed function calls in fixed order | Agent chooses which of 7 tools to call and when |
| Knowledge Source | Only what's hard-coded | 4 live academic APIs + uploaded PDF |
| Multi-turn Support | None — stateless | Full multi-turn with context carryover |
| Output Richness | Single answer | Answer + citations + gaps + follow-up questions |
| Observability | Black box | Full node-by-node trace via LangGraph Studio |
| Adaptability | Breaks on unexpected input | Handles varied query types via intent classification |

### Written Reflection Prompts

> *"Unlike a classical agent that follows a fixed decision tree, our LangGraph agent dynamically routes queries through specialized nodes based on classified intent, enabling it to handle search, PDF analysis, and comparison tasks within the same conversation."*

> *"The windowed memory component fundamentally changes the interaction model — a classical agent treats every query independently, while our agent maintains research context across 5 exchanges, enabling natural follow-up questions like 'compare the last two papers you found.'"*

---

## 12. Deliverables Checklist

| Deliverable | Owner | Phase |
|---|---|---|
| PDF Report (5–10 pages) | Student 3 | Phase 5 |
| LangGraph Architecture Diagram | Student 1 | Phase 2 |
| Tool Flow Diagram (all 7 tools) | Student 2 | Phase 2 |
| FastAPI backend code | Student 1 | Phase 3 |
| LangGraph agent + tools code | Student 1 & 2 | Phase 3 |
| HTML/JS frontend | Student 2 | Phase 4 |
| Agent interaction logs (5 scenarios) | Student 3 | Phase 4 |
| Prompts & output screenshots | Student 3 | Phase 5 |

---

## 13. Evaluation Rubric Mapping

| Component | Marks | How We Score Full Marks |
|---|---|---|
| Use of modern tools & frameworks | 4 | LangGraph + 7 tools + 4 APIs + FastAPI + RAG |
| Agent reasoning & tool orchestration | 4 | Graph routing visible in traces; parallel tool calls; multi-step reasoning |
| Architecture & design clarity | 4 | LangGraph diagram + tool flow + FastAPI endpoint docs |
| Analysis & reflection | 3 | Deep classical vs modern table + written reflection paragraphs |

---

# 🗓️ Phase Document

## Phase Overview

| Phase | Name | Duration | Owner |
|---|---|---|---|
| Phase 0 | Setup & Environment | Day 1 | All 3 |
| Phase 1 | Data & API Validation | Day 1–2 | Student 2 |
| Phase 2 | LangGraph Architecture Design | Day 2–3 | Student 1 |
| Phase 3 | Core Agent Implementation | Day 3–5 | Student 1 & 2 |
| Phase 4 | FastAPI + Frontend | Day 5–6 | Student 2 |
| Phase 5 | Testing, Logs & Report | Day 6–7 | Student 3 |
| Phase 6 | Final Review & Submission | Day 7 | All 3 |

---

## Phase 0 — Setup & Environment
**Duration:** Day 1 | **Owner:** All 3

### Tasks
- [ ] Sign up at [build.nvidia.com](https://build.nvidia.com) → get free `NVIDIA_API_KEY`
- [ ] Create `.env` file from template in Section 10
- [ ] Add `.env` to `.gitignore`
- [ ] Create shared GitHub repo with structure:

```
research-agent/
├── agent/
│   ├── graph.py          # LangGraph state machine
│   ├── nodes.py          # Router, Researcher, PDF, Advanced, Synthesizer nodes
│   ├── tools.py          # All 7 tool definitions
│   └── memory.py         # Windowed memory setup
├── api/
│   ├── main.py           # FastAPI app
│   └── schemas.py        # Pydantic request/response models
├── frontend/
│   └── index.html        # Simple HTML/JS UI
├── data/
│   └── sample_papers/    # Test PDFs
├── tests/
│   └── test_tools.py     # Unit tests for each tool
├── .env                  # ← never commit this
├── .env.example          # ← commit this (no real keys)
├── requirements.txt
└── README.md
```

- [ ] Install all dependencies
- [ ] Test NVIDIA NIM API with the example snippet from Section 5.3
- [ ] Verify all 4 academic APIs return data

### Milestone
✅ NVIDIA NIM call returning tokens, all APIs returning data

---

## Phase 1 — Data & API Validation
**Duration:** Day 1–2 | **Owner:** Student 2

### Tasks
- [ ] Write and test `ArxivSearchTool`
- [ ] Write and test `SemanticScholarTool`
- [ ] Write and test `UnpaywallTool` — confirm `UNPAYWALL_EMAIL` loaded from `.env`
- [ ] Write and test `CrossRefTool`
- [ ] Write `CitationGeneratorTool` — test APA and MLA output
- [ ] Document API rate limits:

| API | Rate Limit | Mitigation |
|---|---|---|
| arXiv | 3 req/sec | Add `time.sleep(0.4)` between calls |
| Semantic Scholar | 100 req/min (unauthed) | Cache results in dict |
| Unpaywall | 100,000/day | No issue for demo |
| CrossRef | Polite pool | Add `User-Agent` header |
| NVIDIA NIM | Free tier limits | Add exponential backoff retry |

### Milestone
✅ All 4 APIs validated, returning clean structured data

---

## Phase 2 — LangGraph Architecture Design
**Duration:** Day 2–3 | **Owner:** Student 1

### Tasks
- [ ] Define `ResearchState` TypedDict
- [ ] Implement all 5 nodes (Router, Researcher, PDF, Advanced, Synthesizer)
- [ ] Wire nodes into LangGraph:

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(ResearchState)
graph.add_node("router", router_node)
graph.add_node("researcher", researcher_node)
graph.add_node("pdf_node", pdf_node)
graph.add_node("advanced", advanced_node)
graph.add_node("synthesizer", synthesizer_node)

graph.set_entry_point("router")
graph.add_conditional_edges("router", route_intent, {
    "search":   "researcher",
    "pdf_qa":   "pdf_node",
    "analysis": "advanced",
    "followup": "researcher"
})
graph.add_edge("researcher", "advanced")
graph.add_edge("pdf_node", "synthesizer")
graph.add_edge("advanced", "synthesizer")
graph.add_edge("synthesizer", END)

app = graph.compile()
```

- [ ] Draw LangGraph architecture diagram
- [ ] Draw 7-tool flow diagram

### Milestone
✅ LangGraph compiles, router correctly classifies 5 test queries

---

## Phase 3 — Core Agent Implementation
**Duration:** Day 3–5 | **Owner:** Student 1 & 2

### Student 1
- [ ] Implement windowed memory (`ConversationBufferWindowMemory(k=5)`)
- [ ] Inject memory into each node's prompt context
- [ ] Implement `PDFReaderTool` full RAG pipeline
- [ ] Enable LangGraph verbose tracing

### Student 2
- [ ] Implement `ResearchAnalysisTool` for all 3 modes
- [ ] Implement `CitationGeneratorTool` for APA + MLA
- [ ] Integrate `UnpaywallTool` + `CrossRefTool` into Researcher Node
- [ ] Unit test every tool in `tests/test_tools.py`

### 5 Test Scenarios
1. `"Find papers on large language model hallucination"` → search mode
2. `"What are the research gaps in transformer attention?"` → search + analysis
3. Upload `attention_is_all_you_need.pdf` → `"What dataset did they use?"` → pdf_qa
4. `"Compare the first two papers you found"` → analysis (compare mode)
5. `"Give me APA citations for both papers"` → citation mode

### Milestone
✅ All 5 test scenarios run end-to-end with visible LangGraph traces

---

## Phase 4 — FastAPI Backend + Frontend
**Duration:** Day 5–6 | **Owner:** Student 2

### FastAPI Tasks
- [ ] Implement all 5 endpoints
- [ ] Load all secrets from `.env` via `python-dotenv`
- [ ] Add Pydantic schemas, CORS middleware, error handling
- [ ] Test all endpoints with Postman or curl

### Frontend Tasks
- [ ] Build `index.html` with chat window, PDF upload, citation toggle, research gaps section, follow-up chips, new session button
- [ ] Connect frontend to FastAPI with `fetch()` calls

### Milestone
✅ Frontend sends query, gets full response with citations + gaps + suggestions

---

## Phase 5 — Testing, Logs & Report
**Duration:** Day 6–7 | **Owner:** Student 3

### Report Structure (5–10 pages)

```
1. Title Page
2. Introduction (0.5 page)
3. Agent Design — Part A (1.5 pages)
   - Goal, 7 tools, memory, LangGraph planning, intent classification
4. System Architecture (1 page)
   - LangGraph diagram, 7-tool flow, FastAPI endpoint table
5. Implementation — Part B (2 pages)
   - NVIDIA NIM integration + env setup
   - LangGraph code, PDFReaderTool RAG pipeline
   - Memory injection, FastAPI + frontend overview
6. Results & Interaction Logs (1.5 pages)
   - 3 full interaction screenshots
   - 2 LangGraph trace logs
   - Multi-turn memory example
7. Analysis & Comparison — Part C (1 page)
   - Classical vs Modern table + 2 reflection paragraphs
8. Conclusion (0.5 page)
9. References
```

### Milestone
✅ Complete PDF report (7–10 pages) with all diagrams, logs, and screenshots

---

## Phase 6 — Final Review & Submission
**Duration:** Day 7 | **Owner:** All 3

### Tasks
- [ ] Code review — add docstrings, remove debug prints
- [ ] Confirm `.env` is in `.gitignore` and not pushed to GitHub
- [ ] Write `README.md` with setup instructions including env config
- [ ] Push final code to GitHub
- [ ] Export report as PDF
- [ ] Final deliverables check:
  - [ ] PDF Report ✅
  - [ ] LangGraph Architecture Diagram ✅
  - [ ] 7-Tool Flow Diagram ✅
  - [ ] GitHub Repository (clean, documented) ✅
  - [ ] Agent Interaction Logs ✅
  - [ ] Prompts & Screenshots (5 scenarios) ✅

### Milestone
✅ Submitted on time with all 6 deliverables

---

## Team Responsibility Matrix

| Task | Student 1 | Student 2 | Student 3 |
|---|---|---|---|
| NVIDIA NIM LLM setup | ✅ Lead | — | — |
| `.env` / secrets config | ✅ Lead | Support | — |
| LangGraph graph wiring | ✅ Lead | Support | — |
| Router + Synthesizer nodes | ✅ Lead | — | — |
| PDFReaderTool (RAG) | ✅ Lead | Support | — |
| Windowed memory | ✅ Lead | — | — |
| ArxivSearchTool | — | ✅ Lead | — |
| SemanticScholarTool | — | ✅ Lead | — |
| UnpaywallTool + CrossRefTool | — | ✅ Lead | — |
| CitationGeneratorTool | — | ✅ Lead | — |
| ResearchAnalysisTool | Support | ✅ Lead | — |
| FastAPI backend | Support | ✅ Lead | — |
| HTML/JS Frontend | — | ✅ Lead | — |
| Architecture diagrams | ✅ Lead | Support | — |
| Unit tests | Support | Support | ✅ Lead |
| Interaction logs & screenshots | — | — | ✅ Lead |
| PDF Report writing | — | — | ✅ Lead |

---

## Risk Register

| Risk | Likelihood | Mitigation |
|---|---|---|
| `NVIDIA_API_KEY` not set in env | Low | Add startup check: `assert os.getenv("NVIDIA_API_KEY"), "NVIDIA_API_KEY not set"` |
| NVIDIA NIM free tier rate limit | Low | Add exponential backoff retry wrapper |
| arXiv returns irrelevant results | Medium | Use `ti:` or `abs:` prefix in queries |
| Unpaywall returns no free PDF | Medium | Fall back to abstract-only from arXiv |
| FAISS out-of-memory on large PDF | Low | Limit chunk count to 100 |
| LangGraph recursion limit hit | Low | Set `recursion_limit=15` |
| Semantic Scholar 429 error | Medium | Cache results; add `time.sleep(1)` |
| Frontend CORS errors | Low | Add `allow_origins=["*"]` in FastAPI |
| `.env` accidentally committed | Low | Add to `.gitignore` before first commit |

---

## What Makes This Submission Stand Out

| Factor | Why It Scores Full Marks |
|---|---|
| **LangGraph over AgentExecutor** | Demonstrates stateful graph agents, not just flat loops |
| **NVIDIA NIM integration** | Production-grade LLM provider with streaming support |
| **Secure env-based config** | All keys in `.env` — no hardcoded secrets |
| **7 tools across 4 real APIs** | Real-world API integration, not mocked tools |
| **RAG pipeline** | PDF ingestion + FAISS + embeddings |
| **FastAPI + Frontend** | Production-style deliverable, not just a notebook |
| **All 4 advanced features** | Citations, gaps, comparison, follow-ups |
| **Windowed memory** | Multi-turn context carryover |

---

*PRD Version 2.0 | Academic Research Assistant Agent | CA-Activity 1*
*LLM updated to NVIDIA NIM — `mistralai/mistral-large-3-675b-instruct-2512`*