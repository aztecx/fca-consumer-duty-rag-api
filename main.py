from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os


# Initialize the FastAPI app
app = FastAPI(
    title = "UK FCA COmpliance RAG API",
    description="A local zero-cost RAG system built with LangChain, FAISS, and Ollama.",
    version = "1.0"
)

print("Initializing RAG pipeline for FastAPI startup...")

# Load the Vector DB and Local Model once when the server boots up
db_path = r"vector_db" 
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
retriever = vector_db.as_retriever(search_kwargs={"k":3})

# Get Ollama URL from environment variable (defaults to localhost if running python locally)
ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Initialize Ollama with the dynamic base URL
llm = ChatOllama(model="qwen2.5:3b", temperature=0.1, base_url=ollama_url)

prompt = ChatPromptTemplate.from_template(
    """
You are an expert UK financial regulatory compliance assistant. 
Answer the following question based *only* on the provided context extracted from FCA guidelines. 
If you do not know or if it's not in the context, state clearly that the document does not contain this information.

<context>
{context}
</context>

Question: {input}

"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Define Request Body Structure 
class QueryRequest(BaseModel):
    question: str

# DEfining the API Endpoints
@app.get("/")
def home():
    return {"status": "Online", "message": "FCA Compliance RAG API is running!"}

@app.post("/ask")
def ask_compliance_question(request: QueryRequest):
    try:
        response_text = rag_chain.invoke(request.question)
        return {
            "question": request.question,
            "answer": response_text
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

