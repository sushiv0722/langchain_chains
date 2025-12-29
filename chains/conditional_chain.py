from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
import os 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser , StrOutputParser
from pydantic import BaseModel,Field
from typing import Literal

load_dotenv()

print("env loaded successfully",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)

model=ChatHuggingFace(llm=llm)

# getting parsser which only return the sentiment as positive or negative 
class FeedBack(BaseModel):
    sentiment:Literal['positive','negative']=Field(description='get the sentiment fo the feedback as positive or negative only')

parser=PydanticOutputParser(pydantic_object=FeedBack)
parser2=StrOutputParser()

# when we need to enforce model to provide the structure output they try to add some extra content of explain it , they are not advanced like gpt model 
# thats why it is import to provide them enforce instruction to get , or follow the instruction .
template1=PromptTemplate(
    template="""
You are a strict JSON output bot.
Return ONLY valid JSON that matches the schema.

{format_instruction}

DO NOT explain.
DO NOT add code.
DO NOT add any text before or after the JSON.

Feedback: "{feedback}"
""",
input_variables=['feedback'],
partial_variables={'format_instruction':parser.get_format_instructions()}
)

template2=PromptTemplate(
    template='write an appropraite response fo for the positive feedback  {feedback}',
    input_variables=['feedback']
)

template3=PromptTemplate(
    template='write an appropriate response for the negative feedback {feedback}',
    input_variables=['feedback']
)



sentiment_chain=template1 | model | parser



# conditional chain :

branch_chain=RunnableBranch(
    (lambda x:x.sentiment=='positive',template2 | model |parser2),
    (lambda x:x.sentiment=='negative',template3 | model | parser2),
    RunnableLambda(lambda x:"could not find sentiment")
)

chain=sentiment_chain | branch_chain 

res=chain.invoke({'feedback':"phone betrry backup is very less"})

print(res)

chain.get_graph().print_ascii