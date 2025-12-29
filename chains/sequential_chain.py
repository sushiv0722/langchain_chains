from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
import os 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence


load_dotenv()

print("env loaded successfully",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)

model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(
    template='''
write an brief report on the topic {topic}
''',
input_variables=['topic']
)

template2=PromptTemplate(
    template='''
yop have to write an efficient summary for the text {text} \n
''',
input_variables=['text']
)

parser=StrOutputParser()

# this is an one way to create an sequential chians 
chain=template1 | model | parser | model | parser

res=chain.invoke({'topic':"unemployement in india"})

print(parser.parse(res))


# always use | to create sequential chians inlanchians 