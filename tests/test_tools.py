import sys
import os
import json

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_imports():
    """Test that all agent modules import without error."""
    print("=" * 50)
    print("TEST: Imports")
    print("=" * 50)
    try:
        from agent.tools import (
            arxiv_search_tool,
            semantic_scholar_tool,
            unpaywall_tool,
            crossref_tool,
            citation_generator_tool,
            research_analysis_tool,
            pdf_reader_tool,
            ingest_pdf,
        )
        print("✅ All tools imported successfully.")
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

    try:
        from agent.memory import get_windowed_memory, format_memory_as_string
        print("✅ Memory module imported successfully.")
    except Exception as e:
        print(f"❌ Memory import failed: {e}")
        return False

    try:
        from agent.graph import app as agent_app
        print("✅ LangGraph compiled successfully.")
    except Exception as e:
        print(f"❌ Graph compilation failed: {e}")
        return False

    return True


def test_citation_generator():
    """Test citation generation for APA and MLA formats."""
    print("\n" + "=" * 50)
    print("TEST: Citation Generator")
    print("=" * 50)
    from agent.tools import citation_generator_tool

    paper_metadata = {
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
        "year": 2017,
        "journal": "NeurIPS",
        "doi": "10.48550/arXiv.1706.03762"
    }

    apa = citation_generator_tool.invoke({"paper_json": json.dumps(paper_metadata), "style": "APA"})
    mla = citation_generator_tool.invoke({"paper_json": json.dumps(paper_metadata), "style": "MLA"})

    print(f"APA: {apa}")
    print(f"MLA: {mla}")

    assert "Vaswani" in apa, "APA citation missing author"
    assert "2017" in apa, "APA citation missing year"
    assert "Vaswani" in mla, "MLA citation missing author"
    print("✅ Citation generator working correctly.")


def test_windowed_memory():
    """Test that windowed memory returns the correct window."""
    print("\n" + "=" * 50)
    print("TEST: Windowed Memory")
    print("=" * 50)
    from agent.memory import get_windowed_memory, format_memory_as_string

    # Create 8 exchanges (16 messages)
    memory = []
    for i in range(8):
        memory.append({"role": "user", "content": f"Question {i+1}"})
        memory.append({"role": "assistant", "content": f"Answer {i+1}"})

    windowed = get_windowed_memory(memory, k=5)
    assert len(windowed) == 10, f"Expected 10 messages (5 exchanges), got {len(windowed)}"
    assert windowed[0]["content"] == "Question 4", f"Expected 'Question 4', got '{windowed[0]['content']}'"
    print(f"✅ Windowed memory correct: {len(windowed)} messages (5 exchanges)")

    formatted = format_memory_as_string(windowed)
    assert "Human: Question 4" in formatted
    assert "Assistant: Answer 8" in formatted
    print("✅ Memory formatting working correctly.")


def test_state_definition():
    """Test that ResearchState TypedDict is valid."""
    print("\n" + "=" * 50)
    print("TEST: ResearchState Definition")
    print("=" * 50)
    from agent.nodes import ResearchState

    expected_keys = ["query", "intent", "search_results", "pdf_context",
                     "analysis_output", "citations", "memory", "final_answer",
                     "suggested_questions"]

    for key in expected_keys:
        assert key in ResearchState.__annotations__, f"Missing key: {key}"

    print(f"✅ ResearchState has all {len(expected_keys)} required fields.")


def test_route_intent():
    """Test the routing function returns correct node names."""
    print("\n" + "=" * 50)
    print("TEST: Route Intent")
    print("=" * 50)
    from agent.nodes import route_intent

    test_cases = [
        ({"intent": "search"}, "researcher"),
        ({"intent": "pdf_qa"}, "pdf_node"),
        ({"intent": "analysis"}, "advanced"),
        ({"intent": "followup"}, "researcher"),
        ({"intent": "unknown"}, "researcher"),  # default
        ({}, "researcher"),  # missing intent
    ]

    for state, expected in test_cases:
        result = route_intent(state)
        assert result == expected, f"For intent '{state.get('intent', 'missing')}': expected '{expected}', got '{result}'"
        print(f"  ✅ intent='{state.get('intent', 'missing')}' → '{result}'")

    print("✅ All routing tests passed.")


if __name__ == "__main__":
    print("🧪 Running Academic Research Assistant Tests\n")

    passed = True

    passed = test_imports() and passed
    test_citation_generator()
    test_windowed_memory()
    test_state_definition()
    test_route_intent()

    print("\n" + "=" * 50)
    if passed:
        print("🎉 ALL OFFLINE TESTS PASSED")
    else:
        print("⚠️ SOME TESTS FAILED — check output above")
    print("=" * 50)

    print("\n💡 To test live API calls (arXiv, Semantic Scholar, NVIDIA NIM),")
    print("   ensure NVIDIA_API_KEY and UNPAYWALL_EMAIL are set in your .env file,")
    print("   then run: streamlit run app.py")
