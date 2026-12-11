from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from dotenv import load_dotenv

load_dotenv()

# deprecated.
# session_store: dict[str, InMemoryChatMessageHistory] = {}
# def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
#     if session_id not in session_store:
#         session_store[session_id] = InMemoryChatMessageHistory()
#     return session_store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assinstant."),
    ("human", "{input}")
])

llm = create_agent(model="google_genai:gemini-3.5-flash-lite", tools=[], checkpointer=InMemorySaver())
chain = prompt | llm

# deprecated.
# conversational_chain = RunnableWithMessageHistory(
#     chain,
#     get_session_history,
#     input_messages_key="input",
#     history_messages_key="history"
# )

# deprecated.
# config = { "configurable": {"session_id": "demo-session"}}
config = {"configurable": {"thread_id": "demo-session"}}

# Interactions

response1 = chain.invoke(
    {"input": "Hellow, my name is André, how are you?"}, 
    config
)

print(response1["messages"][-1].content[-1])
print(response1["messages"][-1].content[-1]["text"])
print("*" * 25)

response2 = chain.invoke(
    {"input": "Can you repeat my name?"}, 
    config
)

print(response2["messages"][-1].content[-1])
print(response2["messages"][-1].content[-1]["text"])
print("*" * 25)

response3 = chain.invoke(
    {"input": "Can you repeat my name in a motivation phrase?"}, 
    config
)

print(response3["messages"])
print(response3["messages"][-1].content[-1]["text"])
print("*" * 25)