from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_classic.agents import AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain_core.messages.human import HumanMessage
from langchain_core.messages.ai import AIMessage
from langchain_core.messages.tool import ToolMessage
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

@tool("calculator", return_direct=True)
def calculator(expression: str) -> str:
    """Evaluate a simple mathematical expression and returns the result"""
    try:
        result = eval(expression) # be careful wiith this because it's a security risk
    except Exception as e:
        return f"Error: {e}"
    return str(result)

@tool("web_search_mock")
def web_search_mock(query: str) -> str:
    """Mock web search tool. Returns a hardcoded result."""

    data = {
        "Brazil": "Brasília",
        "France": "Paris",
        "Germany": "Berlin",
        "Italy": "Rome",
        "Spain": "Madrid",
        "United States": "Washington, D.C."
        
    }

    for country, capital in data.items():
        if country.lower() in query.lower():
            return f"The capital of {country} is {capital}"

    return f"I dont't know the capital of that {query}"

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", disable_streaming=True)
tools = [calculator, web_search_mock]

#old method
prompt = PromptTemplate.from_template(
"""
Answer the following questions as best you can. You have access to the following tools.
Only use the information you get from the tools, even if you know the answer.
If the information is not provided by the tools, say you don't know.

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action

... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Rules:
- If you choose an Action, do NOT include Final Answer in the same step.
- After Action and Action Input, stop and wait for Observation.
- Never search the internet. Only use the tools provided.

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
)

system_prompt = """Answer the following questions as best you can. You have access to tools to help you.

Rules:
- Only use the information you get from the tools, even if you already know the answer.
- If the information is not provided by the tools, say you don't know.
- Never search the internet unless a specific tool allows it. Only use the tools provided."""

agent_chain = create_agent(
    model=llm, 
    tools=tools, 
    system_prompt=system_prompt,
    debug=True
)

#old method
agent_executor = AgentExecutor.from_agent_and_tools(
    agent=agent_chain,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_interations=3
)

results = agent_chain.invoke({
    "messages": [
        {"role": "user", "content": "What is the capital of Iran?"},
        {"role": "user", "content": "How much is 10 + 10?"},
    ]
})

def debug_message(value: any):
    if isinstance(item, HumanMessage):
        print(f'{item.type=}')
        print(f'{item.content=}')
    if isinstance(item, AIMessage):
        print(f'{item.type=}')
        print(f'{item.content=}')
        print(f'{item.tool_calls=}')
    if isinstance(item, ToolMessage):
        print(f'{item.type=}')
        print(f'{item.status=}')
        print(f'{item.response_metadata=}')
        print(f'{item.artifact=}')
        print(f'{item.content=}')
        print(f'{item.name=}')
    print("#" * 10)

for values in results.values():
    for item in values:
        debug_message(item)
