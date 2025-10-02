# Load environment variables and set up auto-reload
from dotenv import load_dotenv
load_dotenv()

from typing import Annotated

from typing_extensions import TypedDict
from IPython.display import Image, display
import uuid
from datetime import datetime

from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

class State(TypedDict):
    messages: Annotated[list, add_messages]

class SearchAgent:
    def __init__(self):
        """Initialize the search agent and tools, and build the state graph."""
        llm = init_chat_model("openai:gpt-4.1-mini", temperature=0)
        tools = [TavilySearch(max_results=2)]

        llm_with_tools = llm.bind_tools(tools)

        def chatbot(state):
            response = llm_with_tools.invoke(state["messages"])
            return {"messages": [response]}
        
        memory = InMemorySaver()
        graph_builder = StateGraph(State)
        tool_node = ToolNode(tools, name="Search_Tool")

        graph_builder.add_node("search_agent", chatbot)
        graph_builder.add_node("tool_node", tool_node)

        graph_builder.add_edge(START, "search_agent")
        graph_builder.add_conditional_edges(
            "search_agent",
            tools_condition,
            {"tools": "tool_node", "__end__":"__end__"}
        )
        graph_builder.add_edge("tool_node", "search_agent")
        self.graph = graph_builder.compile(checkpointer=memory)

    def display(self):
        """Display the graph using IPython display. This is for debugging purposes."""
        try:
            display(Image(self.graph.get_graph().draw_mermaid_png()))
        except Exception:
            # This requires some extra dependencies and is optional
            pass

    def query(self, message: str, thread_id: str = None) -> tuple[str, str, list]:
        """Query the agent and return response, thread_id, and conversation history."""
        if thread_id is None:
            thread_id = str(uuid.uuid4())
        
        config = {"configurable": {"thread_id": thread_id}}
        
        # Collect all responses
        responses = []
        for event in self.graph.stream(
            {"messages": [{"role": "user", "content": message}]}, 
            config=config
        ):
            for value in event.values():
                if "messages" in value and value["messages"]:
                    last_message = value["messages"][-1]
                    if hasattr(last_message, 'content'):
                        responses.append(last_message.content)
        
        # Get the final response (usually the last one)
        final_response = responses[-1] if responses else "No response generated."
        
        # Get conversation history from the graph's memory
        conversation_history = self._get_conversation_history(thread_id)
        
        return final_response, thread_id, conversation_history

    def _get_conversation_history(self, thread_id: str) -> list:
        """Retrieve conversation history for a given thread."""
        try:
            config = {"configurable": {"thread_id": thread_id}}
            # Get the current state to access message history
            current_state = self.graph.get_state(config)
            messages = current_state.values.get("messages", [])
            
            history = []
            for msg in messages:
                if hasattr(msg, 'type'):
                    role = "user" if msg.type == "human" else "assistant"
                elif hasattr(msg, 'role'):
                    role = msg.role
                else:
                    role = "assistant"  # Default fallback
                
                content = getattr(msg, 'content', str(msg))
                history.append({
                    "role": role,
                    "content": content,
                    "timestamp": datetime.now()
                })
            
            return history
        except Exception as e:
            print(f"Error getting conversation history: {e}")
            return []


