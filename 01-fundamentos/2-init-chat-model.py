# langchain.chat_models abstração para usar varios modelos e providers

from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

gemini = init_chat_model(
    model="gemini-3.5-flash-lite", 
    model_provider="google_genai"
)

message = gemini.invoke('Hello World, again')
print(message.content[0])