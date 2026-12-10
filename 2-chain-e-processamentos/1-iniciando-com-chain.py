from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

question_template = PromptTemplate(
    input_variables=["name"],
    template="Hi, I'm {name}! Teall me a joke with my name!"
)

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chain = question_template | model
result = chain.invoke({'name': 'Marci'})
print(result.content[-1]['text'])