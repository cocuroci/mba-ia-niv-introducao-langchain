from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.messages import trim_messages
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You're a helpful assistant that answers with a short joke when possible."),
    ("human", "{input}")
])

llm = create_agent(
    model="google_genai:gemini-3.5-flash-lite", 
    tools=[], 
    checkpointer=InMemorySaver()
)

def prepare_input(payload: dict) -> dict:
    raw_history = payload.get("history", [])
    trimmed = trim_messages(
        raw_history,
        token_counter=len,
        max_tokens=2,
        strategy="last",
        start_on="human",
        include_system=True,
        allow_partial=False,
    )

    return {"input": payload.get("input", ""), "history": trim_messages}

prepare = RunnableLambda(prepare_input)
chain = prepare | prompt | llm

config = {"configurable": {"thread_id": "demo-session"}}

resp1 = chain.invoke({"input": "My name is Wesley. Reply only with 'OK' and do not mention my name."}, config=config)
print("Assistant:", resp1["messages"][-1].content)

resp2 = chain.invoke({"input": "Tell me a one-sentence fun fact. Do not mention my name."}, config=config)
print("Assistant:", resp2["messages"][-1].content)

resp3 = chain.invoke({"input": "What is my name?"}, config=config)
print("*" * 30)
print(resp3["messages"])
print("*" * 30)
print("Assistant:", resp3["messages"][-1].content)