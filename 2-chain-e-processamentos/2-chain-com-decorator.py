from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import chain
from dotenv import load_dotenv

load_dotenv()

@chain
def square(input: dict) -> dict:
    x = input['x']
    return {'square_result': x * x}

question_template = PromptTemplate(
    input_variables=["name"],
    template="Hi, I'm {name}! Teall me a joke with my name!"
)

question_template_2 = PromptTemplate(
    input_variables=["square_result"],
    template="Tell me about the number {square_result}"
)

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# chainn = question_template | model
chain_square = square | question_template_2 | model

#result = chainn.invoke({'name': 'Marci'})
result = chain_square.invoke({'x': 20})
print(result.content[-1]["text"])