import json
import os
import sqlite3
from typing import Annotated, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage
from langchain_core.tools import tool
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
checkpointer.setup()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    max_completion_tokens=8192,
)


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
def calculator(
    first_num: float,
    second_num: float,
    operation: Literal["add", "sub", "mul", "div"],
) -> dict:
    """Perform a basic arithmetic operation ('add', 'sub', 'mul', or 'div')."""
    if operation == "add":
        result = first_num + second_num
    elif operation == "sub":
        result = first_num - second_num
    elif operation == "mul":
        result = first_num * second_num
    elif operation == "div":
        if second_num == 0:
            return {"error": "division by zero is not allowed."}
        result = first_num / second_num
    else:
        return {"error": f"Unsupported Operation {operation}"}

    return {"first_num": first_num, "second_num": second_num, "result": result}


tools = [google_search, calculator]
model_with_tools = model.bind_tools(tools)


def chat_llm(state: ChatState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node("chat_llm", chat_llm)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_llm")
graph.add_conditional_edges("chat_llm", tools_condition)
graph.add_edge("tools", "chat_llm")

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
