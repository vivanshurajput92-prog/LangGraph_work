import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from chatbot_backend_tools import chatbot, retrieve_all_threads


def generate_thread_id():
    return str(uuid.uuid4())


def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return ""


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])


st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id), key=f"thread_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                temp_messages.append({"role": "user", "content": extract_text(msg.content)})
            elif isinstance(msg, AIMessage):
                text = extract_text(msg.content)
                if text:
                    temp_messages.append({"role": "assistant", "content": text})

        st.session_state["message_history"] = temp_messages


for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=False)
        response_placeholder = st.empty()
        ai_message = ""

        for message_chunk, _ in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode="messages",
        ):
            if isinstance(message_chunk, ToolMessage):
                tool_name = getattr(message_chunk, "name", "tool")
                status.update(label=f"Finished `{tool_name}`", state="running")
            elif isinstance(message_chunk, AIMessage):
                tool_calls = getattr(message_chunk, "tool_call_chunks", None) or getattr(
                    message_chunk, "tool_calls", None
                )
                if tool_calls:
                    name = tool_calls[0].get("name")
                    if name:
                        status.update(label=f"Calling `{name}`...", state="running")

                text = extract_text(message_chunk.content)
                if text:
                    ai_message += text
                    response_placeholder.markdown(ai_message + "▌")

        if ai_message:
            response_placeholder.markdown(ai_message)
            status.update(label="Done", state="complete", expanded=False)
        else:
            status.update(label="Model returned empty content", state="error", expanded=True)
            last_msg = chatbot.get_state(
                config={"configurable": {"thread_id": st.session_state["thread_id"]}}
            ).values["messages"][-1]
            status.write(last_msg)

    if ai_message:
        st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
