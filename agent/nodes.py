from typing import TypedDict, List, Optional, Dict, Any
import json
import logging
from langchain_core.messages import HumanMessage, SystemMessage
from agent.tools import (
    llm, 
    arxiv_search_tool, 
    semantic_scholar_tool, 
    unpaywall_tool, 
    crossref_tool, 
    pdf_reader_tool, 
    citation_generator_tool, 
    research_analysis_tool
)
from agent.memory import get_windowed_memory, format_memory_as_string

logger = logging.getLogger(__name__)

class ResearchState(TypedDict):
    """
    State representing the research context in the LangGraph agent.
    """
    query:               str
    intent:              str
    search_results:      List[dict]
    pdf_context:         str
    analysis_output:     str
    citations:           List[str]
    memory:              List[dict]
    final_answer:        str
    suggested_questions: List[str]

# --- NODE DEFINITIONS ---

def router_node(state: ResearchState) -> Dict[str, Any]:
    """
    Classifies the user's research query intent into:
    'search', 'pdf_qa', 'analysis', or 'followup'.
    """
    logger.info("--- ROUTER NODE ---")
    query = state.get("query", "")
    
    # Use windowed memory for context
    memory = get_windowed_memory(state.get("memory", []))
    memory_str = format_memory_as_string(memory)
    
    # Simple classification prompt
    system_prompt = (
        "You are an academic intent classifier for a research assistant agent. "
        "Your job is to categorize the user's query into one of four intents:\n"
        "1. 'search': For general topic searches or finding new papers.\n"
        "2. 'pdf_qa': For questions related specifically to an uploaded PDF's content.\n"
        "3. 'analysis': For analyzing, comparing, or identifying gaps in existing papers.\n"
        "4. 'followup': For conversational follow-ups based on the previous context.\n\n"
        f"Conversation History:\n{memory_str}\n\n"
        "Respond ONLY with the category name (e.g., 'search', 'pdf_qa', 'analysis', 'followup')."
    )
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User Query: {query}")
    ]
    
    try:
        response = llm.invoke(messages)
        intent = response.content.strip().lower().replace("'", "").replace('"', '')
    except Exception as e:
        logger.error(f"Router LLM call failed: {e}")
        intent = "search"
    
    valid_intents = ['search', 'pdf_qa', 'analysis', 'followup']
    if intent not in valid_intents:
        for possible in valid_intents:
            if possible in intent:
                intent = possible
                break
        else:
            intent = 'search'
            
    logger.info(f"Detected intent: {intent}")
    return {"intent": intent}

def researcher_node(state: ResearchState) -> Dict[str, Any]:
    """
    Searches for academic papers on arXiv and Semantic Scholar.
    Integrates CrossRef for better metadata and Unpaywall for free PDF detection.
    For 'followup' intent, it uses memory to refine the search query.
    """
    logger.info("--- RESEARCHER NODE ---")
    query = state.get("query", "")
    intent = state.get("intent", "search")
    
    # If it's a follow-up, we need a refined standalone query
    if intent == "followup":
        logger.info("Processing follow-up query with memory...")
        memory = get_windowed_memory(state.get("memory", []))
        memory_str = format_memory_as_string(memory)
        
        refine_prompt = (
            "You are a research assistant. Given the conversation history and a follow-up query, "
            "generate a standalone, optimized academic search query.\n\n"
            f"History:\n{memory_str}\n\n"
            f"Follow-up: {query}\n\n"
            "Standalone Query:"
        )
        try:
            response = llm.invoke([HumanMessage(content=refine_prompt)])
            query = response.content.strip()
            logger.info(f"Refined search query: {query}")
        except Exception as e:
            logger.error(f"Query refinement failed: {e}")

    # 1. Search ArXiv
    logger.info(f"Searching arXiv for: {query}")
    arxiv_results = []
    try:
        arxiv_results_raw = arxiv_search_tool.invoke(query)
        arxiv_results = json.loads(arxiv_results_raw) if isinstance(arxiv_results_raw, str) else arxiv_results_raw
        if isinstance(arxiv_results, dict):
            arxiv_results = []  # Error response
    except Exception as e:
        logger.error(f"arXiv search failed: {e}")
    
    # 2. Search Semantic Scholar
    logger.info(f"Searching Semantic Scholar for: {query}")
    ss_results = []
    try:
        ss_results_raw = semantic_scholar_tool.invoke(query)
        ss_results = json.loads(ss_results_raw) if isinstance(ss_results_raw, str) else ss_results_raw
        if isinstance(ss_results, dict):
            ss_results = []  # Error response
    except Exception as e:
        logger.error(f"Semantic Scholar search failed: {e}")
    
    # Merge and deduplicate by title
    all_results = []
    if isinstance(arxiv_results, list):
        all_results.extend(arxiv_results)
    if isinstance(ss_results, list):
        all_results.extend(ss_results)
        
    unique_results = []
    titles = set()
    for r in all_results:
        if not isinstance(r, dict):
            continue
        title = r.get("title", "").strip().lower()
        if title and title not in titles:
            titles.add(title)
            unique_results.append(r)
    
    # Process top 3 to enrich metadata
    final_results = unique_results[:3]
    logger.info(f"Enriching top {len(final_results)} papers with CrossRef and Unpaywall...")
    
    for paper in final_results:
        # CrossRef metadata retrieval
        if not paper.get("doi"):
            try:
                cr_meta_raw = crossref_tool.invoke(paper.get("title", ""))
                cr_meta = json.loads(cr_meta_raw) if isinstance(cr_meta_raw, str) else cr_meta_raw
                if isinstance(cr_meta, dict) and "error" not in cr_meta:
                    paper.update(cr_meta)
            except Exception as e:
                logger.warning(f"CrossRef enrichment failed for '{paper.get('title', '')}': {e}")
                
        # Unpaywall PDF check
        if paper.get("doi") and not paper.get("pdf_url"):
            try:
                upw_raw = unpaywall_tool.invoke(paper["doi"])
                upw_data = json.loads(upw_raw) if isinstance(upw_raw, str) else upw_raw
                if isinstance(upw_data, dict) and "error" not in upw_data:
                    pdf_url = upw_data.get("pdf_url", "")
                    if pdf_url and pdf_url != "No free PDF available":
                        paper["pdf_url"] = pdf_url
            except Exception as e:
                logger.warning(f"Unpaywall check failed for DOI {paper['doi']}: {e}")
    
    return {"search_results": final_results, "query": query}

def pdf_node(state: ResearchState) -> Dict[str, Any]:
    """
    Answers questions about an uploaded PDF using the local RAG tool.
    """
    logger.info("--- PDF NODE ---")
    query = state.get("query", "")
    
    try:
        context = pdf_reader_tool.invoke(query)
    except Exception as e:
        context = f"Error reading PDF: {e}"
    logger.info("Fetched PDF context for RAG.")
    
    return {"pdf_context": context}

def advanced_node(state: ResearchState) -> Dict[str, Any]:
    """
    Runs advanced analysis (gaps, comparison, suggestions) and generates citations.
    """
    logger.info("--- ADVANCED NODE ---")
    results = state.get("search_results", [])
    if not results:
        return {"analysis_output": "No papers found to analyze.", "citations": [], "suggested_questions": []}
        
    papers_json = json.dumps(results, default=str)
    
    # 1. Generate Gaps Analysis
    logger.info("Analyzing research gaps...")
    gaps = ""
    try:
        gaps = research_analysis_tool.invoke({"papers_json": papers_json, "mode": "gaps"})
    except Exception as e:
        logger.error(f"Gap analysis failed: {e}")
        gaps = f"Gap analysis unavailable: {e}"
    
    # 2. Generate Follow-up Suggestions
    logger.info("Generating suggested follow-up questions...")
    suggestions_raw = ""
    try:
        suggestions_raw = research_analysis_tool.invoke({"papers_json": papers_json, "mode": "suggest"})
    except Exception as e:
        logger.error(f"Suggestions failed: {e}")
    
    # Parse suggestions into a list
    suggestions = []
    if suggestions_raw:
        suggestions = [s.strip() for s in suggestions_raw.split('\n') if s.strip() and len(s.strip()) > 5]
    
    # 3. Generate Citations for top papers
    logger.info("Generating citations...")
    citations = []
    for paper in results:
        # CrossRef might not have been called yet if the paper's doi is missing
        if not paper.get("doi"):
            try:
                cr_meta_raw = crossref_tool.invoke(paper.get("title", ""))
                cr_meta = json.loads(cr_meta_raw) if isinstance(cr_meta_raw, str) else cr_meta_raw
                if isinstance(cr_meta, dict) and "error" not in cr_meta:
                    paper.update(cr_meta)
            except Exception:
                pass
                
        try:
            cite = citation_generator_tool.invoke({"paper_json": json.dumps(paper, default=str), "style": "APA"})
            citations.append(cite)
        except Exception as e:
            citations.append(f"Citation generation failed: {e}")
        
    return {
        "analysis_output": gaps, 
        "suggested_questions": suggestions,
        "citations": citations
    }

def synthesizer_node(state: ResearchState) -> Dict[str, Any]:
    """
    Merges all information from previous nodes into a final coherent answer.
    """
    logger.info("--- SYNTHESIZER NODE ---")
    query = state.get("query", "")
    results = state.get("search_results", [])
    pdf_context = state.get("pdf_context", "")
    gaps = state.get("analysis_output", "")
    citations = state.get("citations", [])
    
    # Use windowed memory for conversational context
    memory = get_windowed_memory(state.get("memory", []))
    memory_str = format_memory_as_string(memory)
    
    system_prompt = (
        "You are an Academic Research Assistant. Your goal is to provide a detailed, "
        "accurate, and helpful response to the user's research query.\n\n"
        "Always cite your sources, be formal where required, and informative.\n\n"
        f"Conversation History:\n{memory_str}\n\n"
        "Guidelines:\n"
        "1. Start with a direct answer to the query.\n"
        "2. Detail the papers found explicitly (titles, authors, years).\n"
        "3. Highlight key findings and relevance to the user's query.\n"
        "4. Include the full citations (APA) at the end."
    )
    
    human_prompt = f"Query: {query}\n\n"
    if results:
        human_prompt += f"Recent Papers Meta:\n{json.dumps(results, indent=2, default=str)}\n\n"
    if pdf_context:
        human_prompt += f"Uploaded PDF Key Information:\n{pdf_context}\n\n"
    if gaps:
        human_prompt += f"Identified Research Gaps:\n{gaps}\n\n"
    if citations:
        human_prompt += f"Full Citations (APA Formatted):\n" + "\n".join(citations) + "\n\n"
        
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ]
    
    try:
        response = llm.invoke(messages)
        answer = response.content
    except Exception as e:
        answer = f"I encountered an error generating the final response: {e}"
    
    # Prepare update for the conversation memory
    current_exchange = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer}
    ]
    new_memory = state.get("memory", []) + current_exchange
    
    return {
        "final_answer": answer,
        "memory": new_memory
    }

# --- CONDITIONAL ROUTING FUNCTION ---

def route_intent(state: ResearchState) -> str:
    """
    Determines the next node in the graph based on the classified intent.
    """
    intent = state.get("intent", "search")
    if intent == "search":
        return "researcher"
    elif intent == "pdf_qa":
        return "pdf_node"
    elif intent == "analysis":
        return "advanced"
    elif intent == "followup":
        return "researcher"  # Follow-ups often need context from researcher
    return "researcher"
