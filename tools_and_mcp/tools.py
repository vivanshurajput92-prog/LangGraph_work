from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import StateGraph,START,END, add_messages
from dotenv import load_dotenv
from langchain_core.tools import tool
from typing import TypedDict,Annotated
import requests,json,os
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.messages import AnyMessage,HumanMessage
from langgraph.graph.message import add_messages

load_dotenv()

class ChatState(TypedDict):
    messages : Annotated[list[AnyMessage],add_messages]

model = ChatNVIDIA(model='nvidia/nemotron-3.5-super-vl-120b-a12b')

@tool
def google_search(query: str) -> str:
    """Search Google via Serper for factual or recent web info and return top results as JSON."""
    serper_api_key = os.getenv("serper_api_key")
    if not serper_api_key:
        return "Error: serper_api_key environment variable is not set."

    try:
        response = requests.post(
            "https://google.serper.dev/search",
            headers={
                "X-API-KEY": serper_api_key,
                "Content-Type": "application/json",
            },
            json={"q": query, "num": 5},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        return f"Search request failed: {exc}"

    results = [
        {"title": item.get("title"), "link": item.get("link"), "snippet": item.get("snippet")}
        for item in data.get("organic", [])
    ]
    return json.dumps(results, indent=2)

@tool
def calculator(first_num : float,second_num : float,operation : str) -> dict:
    """Perform a basic arithmetic operation ('add', 'sub', 'mul', or 'div')."""
    if operation == 'add':
        result = first_num + second_num
    elif operation == 'sub':
        result = first_num - second_num
    elif operation == 'mul':
        result = first_num * second_num
    elif operation == 'div':
        if second_num == 0:
            return {"error":"division by zero is not allowed."}
        result = first_num / second_num
    else:
        return {"error":f"Unsupported Operation {operation}"}

    return {"first_num":first_num,"second_num":second_num,"result":result}
        
tools = [google_search,calculator]
model_with_tools = model.bind_tools(tools)

def chat_llm(state : ChatState):
    "LLM node that may answer or request a tool"
    prompt = state['messages']
    response = model_with_tools.invoke(prompt)
    return {'messages':[response]}


tool_node = ToolNode(tools)

graph = StateGraph(ChatState)

graph.add_node('chat_llm',chat_llm)
graph.add_node('tools',tool_node)

graph.add_edge(START,'chat_llm')
graph.add_conditional_edges('chat_llm',tools_condition)
graph.add_edge('tools', 'chat_llm')

chatbot = graph.compile()