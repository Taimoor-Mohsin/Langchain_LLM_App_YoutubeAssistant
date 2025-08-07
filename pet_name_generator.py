from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

# Loading Groq key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
assert GROQ_API_KEY, "You must set GROQ_API_KEY in your .env"

# Initialize Groq LLM
llm = ChatGroq(model="llama3-8b-8192", api_key=GROQ_API_KEY, temperature=0.7)

# Define prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a creative pet name generator."),
        ("user", "Suggest five names for a {color} {animal}."),
    ]
)

# Create the chain
chain = prompt | llm

# Example input
animal = "cat"
color = "black"
response = chain.invoke({"animal": animal, "color": color})

print(response.content)
