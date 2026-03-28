import os
import time
import json
import logging
import requests
import arxiv
import fitz  # PyMuPDF
from functools import wraps
from typing import List, Optional
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def with_retry(max_retries=3, delay=1.5, backoff=2):
    """Decorator to automatically retry API calls with exponential backoff to handle rate limits."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            curr_delay = delay
            while retries < max_retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    retries += 1
                    if retries == max_retries:
                        logger.error(f"[{func.__name__}] Failed after {max_retries} retries. Error: {str(e)}")
                        raise e
                    logger.warning(f"[{func.__name__}] Rate limit or error detected. Retrying in {curr_delay}s... (Attempt {retries}/{max_retries}) | Error: {str(e)}")
                    time.sleep(curr_delay)
                    curr_delay *= backoff
        return wrapper
    return decorator

# Lazy LLM initialization — created on first use, not at import time
_llm = None

def get_llm():
    """Get or create the LLM instance. Lazy initialization allows imports without API key."""
    global _llm
    if _llm is None:
        api_key = os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY not found. Please set it in your .env file.\n"
                "Get a free key at: https://build.nvidia.com"
            )
        _llm = ChatOpenAI(
            model="mistralai/mistral-large-3-675b-instruct-2512",
            openai_api_base="https://integrate.api.nvidia.com/v1",
            openai_api_key=api_key,
            temperature=0.15,
            max_tokens=2048,
            streaming=True
        )
    return _llm

# Property-like access for backward compatibility
class _LLMProxy:
    """Proxy that lazily initializes the LLM on first attribute access."""
    def __getattr__(self, name):
        return getattr(get_llm(), name)

llm = _LLMProxy()

# Global variables for PDF RAG
vectorstore = None
_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return _embeddings

@tool
@with_retry(max_retries=3)
def arxiv_search_tool(query: str) -> str:
    """Search arXiv for academic papers on a given topic. Returns top 3 results as JSON string."""
    logger.info(f"Searching arXiv for query: {query}")
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=3,
                          sort_by=arxiv.SortCriterion.Relevance)
    results = []
    for paper in client.results(search):
        # Mitigation for arXiv rate limits
        time.sleep(0.4) 
        results.append({
            "title": paper.title,
            "authors": [a.name for a in paper.authors],
            "published": paper.published.strftime("%Y-%m-%d"),
            "abstract": paper.summary[:300] + "...",
            "pdf_url": paper.pdf_url,
            "arxiv_id": paper.entry_id
        })
    return json.dumps(results)

@tool
@with_retry(max_retries=3, delay=2.0)
def semantic_scholar_tool(query: str) -> str:
    """Search Semantic Scholar for academic papers with citation metadata. Returns results as JSON string."""
    logger.info(f"Searching Semantic Scholar for query: {query}")
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": 3,
        "fields": "title,authors,year,citationCount,abstract,externalIds"
    }
    response = requests.get(url, params=params)
    if response.status_code == 200:
        data = response.json()
        logger.info(f"Semantic Scholar returned {len(data.get('data', []))} results.")
        return json.dumps(data.get("data", []))
    
    # If we get a 429 Too Many Requests, raise exception to trigger the retry decorator
    if response.status_code == 429:
        raise Exception("Semantic Scholar API rate limit exceeded (429).")
        
    logger.error(f"Semantic Scholar API returned status {response.status_code}")
    return json.dumps({"error": f"Semantic Scholar API returned status {response.status_code}"})

@tool
@with_retry(max_retries=2)
def unpaywall_tool(doi: str) -> str:
    """Find a free legal PDF download URL for a paper given its DOI via Unpaywall. Returns JSON string."""
    logger.info(f"Querying Unpaywall for DOI: {doi}")
    email = os.getenv("UNPAYWALL_EMAIL")
    if not email:
        return json.dumps({"error": "UNPAYWALL_EMAIL not found in environment."})
    url = f"https://api.unpaywall.org/v2/{doi}?email={email}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        oa_url = data.get("best_oa_location", {})
        pdf_url = oa_url.get("url_for_pdf", "No free PDF available")
        return json.dumps({
            "title": data.get("title"),
            "pdf_url": pdf_url
        })
        
    if response.status_code == 429:
        raise Exception("Unpaywall API rate limit exceeded (429).")
        
    logger.warning(f"Unpaywall returned status {response.status_code}. Usually means no record found.")
    return json.dumps({"error": f"Unpaywall API returned status {response.status_code}"})

@tool
@with_retry(max_retries=2)
def crossref_tool(title: str) -> str:
    """Fetch citation metadata from CrossRef for a given paper title. Returns result as JSON string."""
    logger.info(f"Querying CrossRef metadata for title: {title}")
    url = "https://api.crossref.org/works"
    params = {"query.title": title, "rows": 1}
    # CrossRef suggests adding a User-Agent for the "polite pool"
    headers = {"User-Agent": f"AcademicResearchAssistantAgent/1.0 (mailto:{os.getenv('UNPAYWALL_EMAIL')})"}
    response = requests.get(url, params=params, headers=headers)
    if response.status_code == 200:
        items = response.json()["message"]["items"]
        if not items:
            return json.dumps({"error": "No results found for that title."})
        item = items[0]
        return json.dumps({
            "title": item.get("title", [""])[0],
            "doi": item.get("DOI"),
            "journal": item.get("container-title", [""])[0],
            "year": item.get("published", {}).get("date-parts", [[""]])[0][0],
            "authors": [f"{a.get('given','')} {a.get('family','')}"
                        for a in item.get("author", [])]
        })
        
    if response.status_code in [429, 503, 504]:
        raise Exception(f"CrossRef API rate limit or timeout ({response.status_code}).")
        
    logger.warning(f"CrossRef API returned status {response.status_code}")
    return json.dumps({"error": f"CrossRef API returned status {response.status_code}"})

def ingest_pdf(pdf_path: str):
    """Chunk and embed an uploaded PDF. Stores results in the global vectorstore."""
    global vectorstore
    doc = fitz.open(pdf_path)
    text = "".join([page.get_text() for page in doc])
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.create_documents([text])
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return f"PDF {os.path.basename(pdf_path)} successfully indexed."

@tool
def pdf_reader_tool(query: str) -> str:
    """Answer a question based on the uploaded PDF paper using RAG."""
    global vectorstore
    if vectorstore is None:
        return "No PDF has been uploaded yet."
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n".join([d.page_content for d in docs])
    return context

@tool
def citation_generator_tool(paper_json: str, style: str = "APA") -> str:
    """Generate APA or MLA formatted citation from paper metadata JSON."""
    try:
        if isinstance(paper_json, str):
            paper = json.loads(paper_json)
        else:
            paper = paper_json
            
        authors = paper.get("authors", [])
        year    = paper.get("year", "n.d.")
        title   = paper.get("title", "Untitled")
        journal = paper.get("journal", "")
        doi     = paper.get("doi", "")

        if style.upper() == "APA":
            # Extract names and format as 'Last Name, Initials'
            formatted_authors = []
            for a in authors[:6]:
                if not a: continue
                parts = a.split()
                if not parts: continue
                last = parts[-1]
                initials = ". ".join([n[0] for n in parts[:-1]]) + "." if len(parts) > 1 else ""
                formatted_authors.append(f"{last}, {initials}")
            
            author_str = ", ".join(formatted_authors)
            return f"{author_str} ({year}). {title}. {journal}. https://doi.org/{doi}"
        
        elif style.upper() == "MLA":
            if authors:
                parts = authors[0].split()
                last = parts[-1]
                first = parts[0]
                author_str = f"{last}, {first}"
            else:
                author_str = "Unknown Author"
            return f'{author_str}. "{title}." {journal}, {year}. DOI: {doi}.'
        
        return "Unsupported citation style."
    except Exception as e:
        return f"Error generating citation: {str(e)}"

@tool
def research_analysis_tool(papers_json: str, mode: str) -> str:
    """
    Analyze papers in one of 3 modes:
    - 'gaps':    Identify research gaps across the provided papers
    - 'compare': Compare methodologies, findings, and limitations
    - 'suggest': Generate 5 intelligent follow-up research questions
    """
    prompts = {
        "gaps":    f"Given these papers:\n{papers_json}\n\nIdentify 3-5 specific research gaps that remain in this area of study. Format as a bulleted list.",
        "compare": f"Given these papers:\n{papers_json}\n\nCompare them across: methodology, dataset, findings, and limitations. Provide a concise summary for each.",
        "suggest": f"Given these papers:\n{papers_json}\n\nSuggest 5 specific follow-up research questions that would further this research. Format as a numbered list."
    }
    
    if mode not in prompts:
        return f"Error: Invalid mode '{mode}'. Use 'gaps', 'compare', or 'suggest'."
        
    response = llm.invoke(prompts[mode])
    return response.content
