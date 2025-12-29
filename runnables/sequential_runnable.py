from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import os 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

load_dotenv()
print("env loaded successfully:",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)

model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(
    template='create an joke in the topic : {topic}',
    input_variables=['topic']
)

parser=StrOutputParser()

seq_chain=RunnableSequence(template1,model,parser)

res=seq_chain.invoke({'topic':"unemployement in india"})

print(res)




