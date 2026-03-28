<p align="center">
  <img src="assets/logo.svg" alt="PaperTrace Logo" width="120">
</p>

<h1 align="center">PaperTrace</h1>

<p align="center">
  <em>AI-powered academic research assistant that searches, summarizes, and connects scholarly papers so you can focus on ideas, not hunting for sources.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.31+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangGraph-0.x-00A67E?style=flat-square&logo=langchain&logoColor=white" alt="LangGraph">
  <img src="https://img.shields.io/badge/NVIDIA%20NIM-Mistral%20Large-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA NIM">
  <img src="https://img.shields.io/badge/License-Academic-blue?style=flat-square" alt="License">
</p>

---

## Architecture

```
User (Streamlit UI)
        |
        v
+-----------------------------------+
|       LANGGRAPH STATE MACHINE     |
|                                   |
|  Router --> Researcher --> Advanced --> Synthesizer
|    |                                       ^
|    +---> PDF Node -------------------------+
|                                   |
|       Windowed Memory (k=5)       |
+-----------------------------------+
        |
        v
  4 Academic APIs: arXiv, Semantic Scholar, Unpaywall, CrossRef
```

## Features

| Feature | Description |
|---------|-------------|
| Multi-Source Search | arXiv + Semantic Scholar + CrossRef + Unpaywall |
| PDF Upload and RAG | Upload a paper and ask questions (PyMuPDF + FAISS) |
| Auto Citations | APA and MLA citation generation |
| Gap Analysis | AI-powered research gap identification across papers |
| Follow-up Suggestions | Smart follow-up research questions |
| Conversational Memory | Remembers last 5 exchanges for context |

## Implemented Tools

The LangGraph agent is equipped with the following 7 powerful tools (`agent/tools.py`):

1. **`arxiv_search_tool`**: Searches the arXiv database for open-access preprints in physics, mathematics, CS, etc.
2. **`semantic_scholar_tool`**: Queries the Semantic Scholar Graph API for papers, gathering robust citation counts and authors.
3. **`unpaywall_tool`**: Uses the Unpaywall API to locate legal, free PDF download links for paywalled DOIs.
4. **`crossref_tool`**: Retrieves precise academic publication metadata (Journal, Year, DOI) from the CrossRef database.
5. **`pdf_reader_tool`**: Uses Retrieval-Augmented Generation (RAG) with FAISS to answer specific questions based on an uploaded PDF's content.
6. **`citation_generator_tool`**: Automatically formats academic sources into standard APA or MLA scholarly citations.
7. **`research_analysis_tool`**: An LLM-powered macro-tool that operates in 3 modes to synthesize literature:
    - `gaps`: Identifies missing areas of study across multiple papers.
    - `compare`: Compares methodology, datasets, and limitations side-by-side.
    - `suggest`: Formulates intelligent follow-up research questions.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Framework | LangGraph + LangChain |
| LLM | Mistral Large via NVIDIA NIM |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector Store | FAISS (in-memory) |
| PDF Parsing | PyMuPDF (`fitz`) |
| Frontend | Streamlit |
| APIs | arXiv, Semantic Scholar, Unpaywall, CrossRef |

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/Siddhantshukla1657/papertrace.git
cd papertrace
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Copy the example env file and add your keys:

```bash
cp .env.example .env
```

Edit `.env`:
```
NVIDIA_API_KEY=nvapi-your_key_here
UNPAYWALL_EMAIL=your_email@example.com
```

> Get your NVIDIA API key for free at [build.nvidia.com](https://build.nvidia.com)

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Project Structure

```
research_agent/
├── agent/
│   ├── __init__.py          # Package init
│   ├── graph.py             # LangGraph state machine definition
│   ├── nodes.py             # Router, Researcher, PDF, Advanced, Synthesizer nodes
│   ├── tools.py             # All 7 tool definitions (arXiv, S2, Unpaywall, etc.)
│   └── memory.py            # Windowed memory (k=5)
├── assets/
│   └── logo.svg             # PaperTrace logo
├── tests/
│   └── test_tools.py        # Unit tests for tools
├── .streamlit/
│   └── config.toml          # Streamlit dark theme configuration
├── app.py                   # Main Streamlit application
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .gitignore
└── README.md
```

## Example Queries

| Query | What Happens |
|-------|-------------|
| "Find recent papers on transformer attention mechanisms" | Searches arXiv + Semantic Scholar, enriches with CrossRef/Unpaywall, generates citations |
| "What methodology did this paper use?" (with PDF uploaded) | RAG pipeline extracts relevant chunks from the uploaded PDF |
| "What are the research gaps in these papers?" | Advanced node analyzes gaps across retrieved papers |
| "Compare the last two papers you found" | Uses windowed memory to reference prior context |
