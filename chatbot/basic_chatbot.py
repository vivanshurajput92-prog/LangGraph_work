from langgraph.graph import StateGraph,START,END
from langchain_core.messages import BaseMessage,HumanMessage
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages

load_dotenv()

model = ChatNVIDIA(model='nvidia/nemotron-3.5-super-vl-120b-a12b')

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]

def chat_llm(state : ChatState):
    response = model.invoke(state['messages'])
    return {'messages':response}

graph = StateGraph(ChatState)

graph.add_node('chat_llm',chat_llm)


graph.add_edge(START,'chat_llm')
graph.add_edge('chat_llm',END)

workflow = graph.compile()

initial_state = {'messages':[]}
while True:
    user_message = input('Type Here : ')
    if user_message.strip().lower() in ['exit', 'quit', 'bye']:
       break
    print('User : ',user_message)

    initial_state['messages'].append(HumanMessage(content=user_message))
    final_state = workflow.invoke(initial_state)
    print('AI Message : ',final_state['messages'][-1].content)
    initial_state = final_state