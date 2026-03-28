from langgraph.graph import StateGraph, END
from agent.nodes import (
    ResearchState, 
    router_node, 
    researcher_node, 
    pdf_node, 
    advanced_node, 
    synthesizer_node,
    route_intent
)

# 1. Initialize the StateGraph with our ResearchState
graph = StateGraph(ResearchState)

# 2. Add all defined nodes to the graph
graph.add_node("router", router_node)
graph.add_node("researcher", researcher_node)
graph.add_node("pdf_node", pdf_node)
graph.add_node("advanced", advanced_node)
graph.add_node("synthesizer", synthesizer_node)

# 3. Configure the edges and routing logic
graph.set_entry_point("router")

# Router determines which specialized node to go to next
graph.add_conditional_edges("router", route_intent, {
    "researcher": "researcher",
    "pdf_node":   "pdf_node",
    "advanced":   "advanced"
})

# Researcher node flows into Advanced analysis naturally
graph.add_edge("researcher", "advanced")

# PDF node results flow into Synthesizer for the final response
graph.add_edge("pdf_node", "synthesizer")

# Advanced analysis results flow into Synthesizer for final response
graph.add_edge("advanced", "synthesizer")

# Synthesizer is the final output node
graph.add_edge("synthesizer", END)

# 4. Compile the state machine into an executable app
app = graph.compile()

# This 'app' is what the FastAPI server will invoke.
