import os
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL_NAME")


app = FastAPI(title="LCEL Text Translation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the LLM
llm_gemini = ChatGoogleGenerativeAI(
    model=model_name,
    api_key=api_key    
    )

# Create the prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
     MessagesPlaceholder("history"),   # past turns go here
    ("human", "{input}"),
])

# Create output parser
parser = StrOutputParser()

# Build the LCEL chain
chat_chain = prompt | llm_gemini | parser 

history = []
# http://localhost:8000/chat     [POST]
@app.post("/chat")
def chat(text:str):
    reply = chat_chain.invoke({"history": history, "input": text})
    print("Bot:", reply)
    history.extend([HumanMessage(text), AIMessage(reply)])
    return {"you" : text, "AI" : reply}