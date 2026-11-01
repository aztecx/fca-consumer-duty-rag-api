from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# load and chunk the PDF again
pdf_path = r"C:\Users\ASSEM\Desktop\my_rag_project\dataset\fg22-5.pdf"
print("Loading and chunking the PDF for vectorization . . .")
loader = PyPDFLoader(pdf_path)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap = 100
)
chunks = splitter.split_documents(docs)


# Initializing the Local Embedding Model
print("Initializing local Embedding Model (HuggingFace)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create the FAISS Vector Database
print("Embedding chunks and building FAISS vector database (this might take a minute) ...")
vector_db = FAISS.from_documents(chunks, embeddings)

# Save the database locally
db_path = r"C:\Users\ASSEM\Desktop\my_rag_project\vector_db"
vector_db.save_local(db_path)

print(f"Success! Vector database saved locally at: {db_path}")