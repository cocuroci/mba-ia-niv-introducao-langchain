from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    input_variables=["name"],
    template="Hi, I'm {name}! Teall me a joke with my name!"
)

text = template.format(name='André')
print(text)