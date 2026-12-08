from langchain_openai import ChatOpenAI, chat_models
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(
    model='gpt-6-luna',
    temperature=0.5
)

try:
    message = model.invoke("Hello World")
    print(message.content)
except chat_models.base.OpenAIRateLimitError as e:
    print(e)