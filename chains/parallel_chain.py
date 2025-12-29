from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
from dotenv import load_dotenv
import os 
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

print("env loaded successfully",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational"
)
model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(
    template='''
    please write an note for the given text {text} \n
''',
input_variables=['text']
)

template2=PromptTemplate(
    template='''
    please generate the quiz for the given text {text}\n
''',
input_variables=['text']
)

template3=PromptTemplate(
    template='''
   merge these tow content together {notes} and {quiz} \n
''',
input_variables=['notes','quiz']
)

parser=StrOutputParser()

parallel_chain=RunnableParallel({
    'notes':template1 | model | parser ,
    'quiz':template2 | model | parser
})

merge_chain = template3 | model | parser

final_chain=parallel_chain | merge_chain

text='''
    Unemployment in India is one of the most persistent socio-economic challenges affecting the country’s development. It refers to a condition in which people who are capable of working and are actively seeking employment are unable to find jobs. As one of the world’s largest and fastest-growing populations, India faces a complex unemployment situation influenced by economic, social, and structural factors.

One of the major causes of unemployment in India is the rapid population growth. Every year, millions of young people enter the job market, but the availability of employment opportunities does not increase at the same pace. The education system further worsens the situation, as it often focuses more on theoretical knowledge rather than practical, job-oriented skills. As a result, a large number of graduates and postgraduates remain unemployed or are forced to accept low-paying jobs that do not match their qualifications, leading to educated unemployment.

Another challenge is the declining dependence on agriculture, which traditionally employed a majority of India’s workforce. Due to modernization, mechanization, and shrinking land holdings, fewer workers are needed in agriculture today. However, sufficient job opportunities have not been created in the industrial and service sectors to absorb this excess labour. This mismatch leads to disguised unemployment, where more people are working on farms than actually required. Seasonal unemployment is also common, as agricultural activities fluctuate with weather and crop cycles.

Structural unemployment is another concern. India’s industries are rapidly adopting modern technologies and automation. While this boosts productivity, it also reduces the demand for low-skilled labour. At the same time, many individuals lack the technical skills needed for new-age jobs in sectors like IT, electronics, artificial intelligence, and advanced manufacturing. This skill gap widens unemployment and limits economic growth.

Urban areas also face challenges with migration. Millions migrate from rural to urban regions in search of better opportunities, but cities often fail to provide enough employment. This results in informal, unstable, and low-income jobs, especially in construction, small shops, transport, and household services. Underemployment—where people work fewer hours than they desire or take jobs below their skill level—is also a common issue.

The government has implemented various schemes to tackle unemployment. Programs like MGNREGA provide guaranteed employment in rural areas, while initiatives like Skill India, PMKVY, and SAMARTH aim to improve youth employability by offering skill training. Schemes such as Make in India, Startup India, and Digital India encourage entrepreneurship and promote job creation across sectors. Although these schemes have made progress, effective implementation, industry collaboration, and continuous updates in training methods are essential for significant long-term impact.

To reduce unemployment, India must focus on improving the quality of education, investing in skill development, promoting labour-intensive industries, and supporting small and medium enterprises, which are key job creators. Encouraging innovation and entrepreneurship can also open new avenues for employment. Strengthening rural development, improving agricultural productivity, and ensuring equal job opportunities for women are also crucial.

In conclusion, unemployment in India is a multidimensional issue that requires coordinated efforts from the government, industry, and society. By creating a skilled workforce, supporting economic growth, and ensuring inclusive development, India can move toward a future where more citizens have access to stable and meaningful employment.
'''

res=final_chain.invoke({'text':text})

print(parser.parse(res))

