from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

system = ("system", "you are an assistant that answers questions in a {style} style")
user = ("user", "{question}")
chat_prompt = ChatPromptTemplate([system, user])

messages = chat_prompt.format_messages(
    style="funny",
    question="Who is Alan Turing?"
)

for message in messages:
    print(f'{message.type}: {message.content}')

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.5
)

result = model.invoke(messages)

print(result)