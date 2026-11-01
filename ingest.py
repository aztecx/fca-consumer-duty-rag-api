from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Defining the path to the local dataset
pdf_path = r"C:\Users\ASSEM\Desktop\my_rag_project\dataset\fg22-5.pdf"

print("LOADING the FCA Consumer Duty PDF ...")

# USE the PyPDFLoader to read the PDF page by page and extract the text and the metadata
loader = PyPDFLoader(pdf_path)
docs = loader.load()

print(f"Total pages extracted : {len(docs)}")

# Configure the Chunk Splitter
# Use chunk_size 600 and the chunk_overlap 100 to make sure the regulatory rules stay intact
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 600,
    chunk_overlap = 100
)

# Split the document into chunks
chunks = splitter.split_documents(docs)

print(f"Total chunks created: {len(chunks)}")
print("\n--- Example Chunk Output ---")
print("Content: ", chunks[0].page_content[:200])
print("Metadata (Page Number): ", chunks[0].metadata)