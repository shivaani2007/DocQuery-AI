from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

print("Loading PDF...")

loader = PyPDFLoader("data/notes.pdf")
documents = loader.load()

print("PDF Loaded!")
st.write("Documents Loaded:", len(documents))
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)
st.write("Chunks Created:", len(chunks))

print("Chunks Created:", len(chunks))

print("Loading Embedding Model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings Ready!")

vector_db = FAISS.from_documents(
    chunks,
    embeddings
)

print("FAISS Created!")

vector_db.save_local("vectorstore")

print("DocQuery Vector Database Created Successfully!")