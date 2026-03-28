from typing import List, Dict, Any

def get_windowed_memory(memory: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    """
    Returns the last k human + assistant exchanges from memory.
    1 exchange = (user msg, assistant msg) or just user msg if last move.
    Actually, the PRD says 5 exchanges. If we store as a flat list of dicts,
    we want the last 10 messages (5 user + 5 assistant).
    """
    if not memory:
        return []
    
    # We want the last 2*k messages to cover k exchanges
    return memory[-(2*k):]

def format_memory_as_string(memory: List[Dict[str, Any]]) -> str:
    """Formats the conversation history for inclusion in a system prompt."""
    formatted = []
    for msg in memory:
        role = "Human" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "")
        formatted.append(f"{role}: {content}")
    return "\n".join(formatted)
