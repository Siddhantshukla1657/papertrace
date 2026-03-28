import streamlit as st
import os
import json
import base64
import tempfile
from dotenv import load_dotenv

# Load env variables first
load_dotenv()

# Import the LangGraph agent and tools
from agent.graph import app as agent_app
from agent.tools import ingest_pdf

# --- Page Config ---
st.set_page_config(
    page_title="PaperTrace — AI Research Assistant",
    page_icon="assets/logo.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Load Logo ---
def get_logo_base64():
    """Read the SVG logo and return as base64 for embedding."""
    logo_path = os.path.join(os.path.dirname(__file__), "assets", "logo.svg")
    try:
        with open(logo_path, "r", encoding="utf-8") as f:
            svg_content = f.read()
        encoded = base64.b64encode(svg_content.encode("utf-8")).decode("utf-8")
        return encoded
    except FileNotFoundError:
        return None

logo_b64 = get_logo_base64()

# --- Inline SVG Icons (Lucide-style) ---
ICONS = {
    "search": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "file-text": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/></svg>',
    "quote": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.756-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V21z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v3z"/></svg>',
    "book-open": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>',
    "target": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "lightbulb": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>',
    "paperclip": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>',
    "settings": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>',
    "trash": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/></svg>',
    "refresh": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>',
    "download": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/></svg>',
    "user": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
    "calendar": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 2v4"/><path d="M16 2v4"/><rect width="18" height="18" x="3" y="4" rx="2"/><path d="M3 10h18"/></svg>',
    "message": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/></svg>',
    "loader": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v4"/><path d="m16.2 7.8 2.9-2.9"/><path d="M18 12h4"/><path d="m16.2 16.2 2.9 2.9"/><path d="M12 18v4"/><path d="m4.9 19.1 2.9-2.9"/><path d="M2 12h4"/><path d="m4.9 4.9 2.9 2.9"/></svg>',
    "flask": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/></svg>',
    "check": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>',
    "x-circle": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/></svg>',
}

def icon(name, size=18):
    """Return an inline SVG icon string."""
    return ICONS.get(name, "")


# --- Custom CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Outfit:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        font-family: 'Outfit', sans-serif;
    }

    .stChatMessage {
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,0.06) !important;
        backdrop-filter: blur(8px);
    }

    .citation-box {
        background-color: rgba(120, 80, 255, 0.08);
        border-left: 3px solid #7850ff;
        padding: 12px 14px;
        margin-bottom: 8px;
        border-radius: 6px;
        font-family: 'Inter', monospace;
        font-size: 0.88em;
        line-height: 1.5;
        color: #c8c8d0;
    }

    .gap-box {
        background-color: rgba(255, 100, 100, 0.06);
        border-left: 3px solid #ff6464;
        padding: 12px 14px;
        margin-top: 8px;
        border-radius: 6px;
        line-height: 1.6;
        color: #c8c8d0;
    }

    .suggested-q {
        background-color: rgba(100, 200, 150, 0.08);
        border: 1px solid rgba(100, 200, 150, 0.25);
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85em;
        display: inline-block;
        margin: 4px 4px;
        color: #a0d8b8;
        transition: background-color 0.2s ease;
    }
    .suggested-q:hover {
        background-color: rgba(100, 200, 150, 0.15);
    }

    .paper-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .paper-card h5 {
        margin: 0 0 6px 0;
        font-size: 0.95em;
        color: #e0e0e8;
    }
    .paper-card p {
        margin: 2px 0;
        font-size: 0.82em;
        color: #a0a0b0;
    }
    .paper-card .meta-row {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
    }
    .paper-card .meta-row svg {
        vertical-align: middle;
        opacity: 0.6;
    }
    .paper-card a {
        color: #7850ff;
        text-decoration: none;
    }
    .paper-card a:hover {
        text-decoration: underline;
    }

    .sidebar-logo-container {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 6px;
    }
    .sidebar-logo-container img {
        width: 42px;
        height: 42px;
    }
    .sidebar-brand {
        font-family: 'Outfit', sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #9033D3, #E94851);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sidebar-subtitle {
        font-size: 0.82em;
        color: #8888a0;
        margin-bottom: 1rem;
        line-height: 1.4;
    }

    .section-header {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 4px;
    }
    .section-header svg {
        opacity: 0.7;
    }
    .section-header h5 {
        margin: 0;
        font-size: 0.95em;
    }

    .status-pill {
        display: inline-block;
        font-size: 0.7em;
        padding: 2px 10px;
        border-radius: 20px;
        background: rgba(10,200,100,0.1);
        color: #32c878;
        border: 1px solid rgba(10,200,100,0.2);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        vertical-align: middle;
    }

    .feature-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 18px;
    }
    .feature-card svg {
        opacity: 0.7;
        margin-bottom: 8px;
    }
    .feature-card h4 {
        margin: 6px 0 4px 0;
        font-size: 1em;
    }
    .feature-card p {
        margin: 0;
        font-size: 0.85em;
        color: #8888a0;
        line-height: 1.4;
    }
</style>
""", unsafe_allow_html=True)


# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = []
if "pdf_uploaded" not in st.session_state:
    st.session_state.pdf_uploaded = False
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""


# --- Sidebar ---
with st.sidebar:
    if logo_b64:
        st.markdown(f'''
        <div class="sidebar-logo-container">
            <img src="data:image/svg+xml;base64,{logo_b64}" alt="PaperTrace Logo">
            <span class="sidebar-brand">PaperTrace</span>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sidebar-brand">PaperTrace</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">AI-powered research assistant that searches, summarizes, and connects scholarly papers.</div>', unsafe_allow_html=True)

    st.divider()

    # PDF Upload
    st.markdown(f'<div class="section-header">{icon("file-text")} <h5>Document Context</h5></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a PDF to analyze its content using RAG.",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner(f"Indexing {uploaded_file.name}..."):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    result_msg = ingest_pdf(tmp_path)
                    st.session_state.pdf_uploaded = True
                    st.session_state.pdf_name = uploaded_file.name
                    st.success(f"{result_msg}")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")

    if st.session_state.pdf_uploaded:
        st.info(f"Active PDF: {st.session_state.pdf_name}")

    st.divider()

    # Settings
    st.markdown(f'<div class="section-header">{icon("settings")} <h5>Settings</h5></div>', unsafe_allow_html=True)
    citation_style = st.selectbox("Citation Style", ["APA", "MLA"], index=0)

    st.divider()

    # Session controls
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.memory = []
            st.rerun()
    with col2:
        if st.button("New Session", use_container_width=True):
            st.session_state.messages = []
            st.session_state.memory = []
            st.session_state.pdf_uploaded = False
            st.session_state.pdf_name = ""
            st.rerun()

    st.divider()
    st.caption("PaperTrace | Built with LangGraph, NVIDIA NIM, Streamlit")


# --- Helper Functions ---

def render_paper_cards(results):
    """Render search results as styled paper cards."""
    if not results:
        return
    st.markdown(f'<div class="section-header">{icon("book-open")} <h5>Papers Found</h5></div>', unsafe_allow_html=True)
    for i, paper in enumerate(results):
        title = paper.get("title", "Untitled")
        authors_list = paper.get("authors", [])
        if isinstance(authors_list, list):
            if authors_list and isinstance(authors_list[0], dict):
                authors = ", ".join([a.get("name", "") for a in authors_list[:3]])
            else:
                authors = ", ".join(str(a) for a in authors_list[:3])
        else:
            authors = str(authors_list)
        year = paper.get("year", paper.get("published", "N/A"))
        pdf_url = paper.get("pdf_url", "")
        doi = paper.get("doi", "")

        pdf_link = f' <a href="{pdf_url}" target="_blank">{icon("download")} PDF</a>' if pdf_url else ""
        doi_text = f' | DOI: {doi}' if doi else ""

        st.markdown(f"""
        <div class="paper-card">
            <h5>{i+1}. {title}</h5>
            <div class="meta-row">
                {icon("user")} {authors if authors else 'Unknown'}
                &nbsp;|&nbsp; {icon("calendar")} {year}{doi_text}{pdf_link}
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_citations(citations):
    """Render formatted citations."""
    if not citations:
        return
    st.markdown(f'<div class="section-header">{icon("quote")} <h5>Citations</h5></div>', unsafe_allow_html=True)
    for c in citations:
        if c and len(c) > 5:
            st.markdown(f'<div class="citation-box">{c}</div>', unsafe_allow_html=True)


def render_gaps(gaps):
    """Render research gaps analysis."""
    if not gaps or len(str(gaps)) < 10:
        return
    st.markdown(f'<div class="section-header">{icon("target")} <h5>Research Gaps / Analysis</h5></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="gap-box">{gaps}</div>', unsafe_allow_html=True)


def render_suggestions(suggestions):
    """Render follow-up question suggestions."""
    if not suggestions:
        return

    qs = suggestions
    if isinstance(qs, str):
        qs = [q.strip() for q in qs.split('\n') if len(q.strip()) > 5]

    clean_qs = []
    for q in qs:
        if isinstance(q, str):
            clean_q = q.lstrip('1234567890.-*) ').strip()
            if clean_q and len(clean_q) > 5:
                clean_qs.append(clean_q)

    if not clean_qs:
        return

    st.markdown(f'<div class="section-header">{icon("lightbulb")} <h5>Suggested Follow-ups</h5></div>', unsafe_allow_html=True)
    q_html = ""
    for q in clean_qs:
        q_html += f'<span class="suggested-q">{q}</span> '
    st.markdown(q_html, unsafe_allow_html=True)


# --- Welcome Screen ---
if not st.session_state.messages:
    welcome_cols = st.columns([1, 6])
    with welcome_cols[0]:
        if logo_b64:
            st.markdown(f'<img src="data:image/svg+xml;base64,{logo_b64}" width="80">', unsafe_allow_html=True)
    with welcome_cols[1]:
        st.markdown("## PaperTrace")
        st.markdown('*AI-powered academic research assistant that searches, summarizes, and connects scholarly papers so you can focus on ideas, not hunting for sources.*')

    st.markdown('<span class="status-pill">Online</span>', unsafe_allow_html=True)
    st.markdown("")

    col1, col2, col3 = st.columns(3)
    with col1:
        search_icon_lg = '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#9033D3" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>'
        st.markdown(f'<div class="feature-card">{search_icon_lg}<h4>Search Papers</h4><p>Search arXiv, Semantic Scholar, CrossRef, and Unpaywall simultaneously.</p></div>', unsafe_allow_html=True)
    with col2:
        file_icon_lg = '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#E94851" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/></svg>'
        st.markdown(f'<div class="feature-card">{file_icon_lg}<h4>Analyze PDFs</h4><p>Upload a paper and ask questions about its methodology, findings, or conclusions.</p></div>', unsafe_allow_html=True)
    with col3:
        cite_icon_lg = '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#F39335" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.756-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V21z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v3z"/></svg>'
        st.markdown(f'<div class="feature-card">{cite_icon_lg}<h4>Smart Citations</h4><p>Auto-generate APA or MLA citations for any paper found.</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Try asking:**")
    example_queries = [
        "Find recent papers on transformer attention mechanisms",
        "What are the research gaps in RAG-based question answering?",
        "Compare recent papers on large language model fine-tuning",
    ]

    cols = st.columns(len(example_queries))
    for i, eq in enumerate(example_queries):
        with cols[i]:
            if st.button(eq, key=f"example_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": eq})
                st.rerun()


# --- Display Chat History ---
for msg in st.session_state.messages:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"], unsafe_allow_html=True)

        if msg.get("extra_data"):
            extra = msg["extra_data"]
            render_paper_cards(extra.get("results"))
            render_citations(extra.get("citations"))
            render_gaps(extra.get("research_gaps"))
            render_suggestions(extra.get("suggested_questions"))


# --- Chat Input & Agent Invocation ---
if prompt := st.chat_input("Ask a research question or analyze your uploaded PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()

        try:
            status_placeholder.info("Classifying your query intent...")

            inputs = {
                "query": prompt,
                "memory": st.session_state.memory,
                "intent": "search",
            }

            status_placeholder.info("Searching databases, analyzing, and synthesizing...")

            result = agent_app.invoke(inputs)

            status_placeholder.empty()

            ans = result.get("final_answer", "I couldn't generate a response.")
            st.markdown(ans, unsafe_allow_html=True)

            extra_data = {}

            search_results = result.get("search_results", [])
            if search_results:
                render_paper_cards(search_results)
                extra_data["results"] = search_results

            citations = result.get("citations", [])
            if citations:
                render_citations(citations)
                extra_data["citations"] = citations

            gaps = result.get("analysis_output", "")
            if gaps and len(str(gaps)) > 10:
                render_gaps(gaps)
                extra_data["research_gaps"] = gaps

            suggestions = result.get("suggested_questions", [])
            if suggestions:
                render_suggestions(suggestions)
                extra_data["suggested_questions"] = suggestions

            st.session_state.messages.append({
                "role": "assistant",
                "content": ans,
                "extra_data": extra_data
            })

            st.session_state.memory = result.get("memory", st.session_state.memory)

        except Exception as e:
            status_placeholder.empty()
            error_msg = f"Error: {str(e)}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
