from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# Load the locally saved FAISS vector database
db_path = r"C:\Users\ASSEM\Desktop\my_rag_project\vector_db"
print("loading local vector database...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)

# Setup the local Retriever (Grabs top 3 matching chunks from the PDF)
retriever = vector_db.as_retriever(search_kwargs={"k":3})

# Initializing the Local Ollama Model (qwen2.5:3b)
print("Connecting to local Ollama (qwen2.5:3b) ...")
llm = ChatOllama(model="qwen2.5:3b", temperature=0.1)

# Compliance Prompt Template
prompt = ChatPromptTemplate.from_template("""
You are an expert UK financial regulatory compliance assistant. 
Answer the following question based *only* on the provided context extracted from FCA guidelines. 
If you do not know or if it's not in the context, state clearly that the document does not contain this information.

<context>
{context}
</context>

Question: {input}
""")

# Helper Function o format retrieved documents into text
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Build the Modern LCEL (LangChain Expression Language) Chain
rag_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Ask a specific question about the FCA Consumer Duty Document!
user_query = "What are the requirements for firms regarding consumer understanding under the Consumer Duty?"
print(f"\nQuerying local RAG with: '{user_query}'\n")

response = rag_chain.invoke(user_query)

print("=== RAG ANSWER ===")
print(response)