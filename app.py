from dotenv import load_dotenv
import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from PIL import Image

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(
    page_title="DocQuery",
    page_icon="🤖",
    layout="wide"
)
logo = Image.open("logo.png")
st.markdown("""
<style>

/* Main page spacing */
.block-container{
    padding-top:2rem;
}

/* Sidebar */
[data-testid="stSidebar"]{
    background-color:#111827;
}

/* Upload Area */
[data-testid="stFileUploader"] section{
    border:2px dashed #2563EB;
    border-radius:15px;
    transition:all 0.3s ease;
}

[data-testid="stFileUploader"] section:hover{
    border-color:#60A5FA;
    box-shadow:0px 0px 20px rgba(37,99,235,0.5);
    transform:scale(1.02);
}

/* Buttons */
.stButton button{
    border-radius:12px;
    transition:all 0.3s ease;
}

.stButton button:hover{
    background-color:#2563EB;
    color:white;
    box-shadow:0px 0px 15px rgba(37,99,235,0.5);
    transform:translateY(-2px);
}
/* Download Button */

.stDownloadButton button{
    border-radius:12px;
    transition:all 0.3s ease;
}

.stDownloadButton button:hover{
    background-color:#2563EB;
    color:white;
    box-shadow:0px 0px 15px rgba(37,99,235,0.5);
    transform:translateY(-2px);
}
/* Chat Input */
[data-testid="stChatInput"]{
    border-radius:20px;
}
            [data-testid="stFileUploader"]{
    padding:15px;
}
[data-testid="stChatMessage"]{
    border-radius:15px;
    padding:10px;
}
</style>
""", unsafe_allow_html=True)
# --------------------------------
# Session State
# --------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "db" not in st.session_state:
    st.session_state.db = None

# --------------------------------
# Load Environment Variables
# --------------------------------
load_dotenv()

# --------------------------------
# Load Embedding Model
# --------------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = load_embeddings()

# --------------------------------
# Load Groq Model
# --------------------------------
@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )

llm = load_llm()

# --------------------------------
# Create Vector DB
# --------------------------------
def create_vector_db(uploaded_files):

    all_documents = []

    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.read())
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        all_documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(all_documents)

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_db, len(chunks)

# --------------------------------
# Sidebar
# --------------------------------
with st.sidebar:

    st.image(logo, width=220)

    st.markdown("## DocQuery AI")

    st.markdown("""
    <p style='font-size:20px;color:#9CA3AF'>
    Transforming Documents into Conversations
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div style="
    padding:20px;
    border-radius:20px;
    background:linear-gradient(
    135deg,
    #111827,
    #1F2937
    );
    border:1px solid #2563EB;
    text-align:center;
    margin-bottom:20px;
    ">

    <h3>📄 Upload Documents</h3>

    <p>
    Drag and drop one or more PDFs
    </p>

    <p>
    Ask questions across all uploaded documents
    </p>

    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.divider()

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    st.divider()

    chat_text = ""

    for msg in st.session_state.messages:

        role = msg["role"]

        content = msg["content"]

        chat_text += f"{role.upper()}:\n{content}\n\n"

    st.download_button(
        label="📜 Export Chat",
        data=chat_text,
        file_name="DocQuery_Chat.txt",
        mime="text/plain"
)
   
# --------------------------------
# Process PDFs
# --------------------------------
if uploaded_files:

    with st.spinner("Processing PDFs..."):

        db, chunk_count = create_vector_db(
            uploaded_files
        )

        st.session_state.db = db
        st.session_state.chunk_count = chunk_count

    with st.sidebar:

        st.divider()

        st.subheader("📚 Documents")

        for file in uploaded_files:

            st.markdown(
        f"""
        <div style="
        padding:10px;
        margin-bottom:10px;
        border-radius:10px;
        background:#1F2937;
        border-left:4px solid #2563EB;
        ">
        📄 {file.name}
        </div>
        """,
        unsafe_allow_html=True
        )

        st.divider()

        st.subheader("📊 Statistics")

        st.metric(
    "Documents",
    len(uploaded_files)
)

        #st.metric(
           #"Chunks",
            #st.session_state.chunk_count
#)
        # st.write(
        #     "Model: Llama 3.1"
        # )

# --------------------------------
# Main Header
# --------------------------------
col1, col2 = st.columns([1,4])

with col1:
    st.image(logo, width=220)

with col2:
    st.markdown("""
<h1 style="
background: linear-gradient(90deg,#60A5FA,#2563EB);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
font-size:60px;
font-weight:700;
">
DocQuery AI
</h1>
""", unsafe_allow_html=True)
    (
        "Transforming Documents into Conversations"
    )

st.caption(
    "Chat with multiple PDF documents using AI"
)

# --------------------------------
# Display Chat History
# --------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------
# Chat Input
# --------------------------------
if not uploaded_files:

    st.markdown("""
    <div style="
    text-align:center;
    margin-top:100px;
    ">
    <h2>📄 Upload Your Documents</h2>

    <p>
    Ask questions from multiple PDFs using AI.
    </p>

    </div>
    """,
    unsafe_allow_html=True)
question = st.chat_input(
    "Ask DocQuery..."
)

# --------------------------------
# Answer Questions
# --------------------------------
if question:

    if st.session_state.db is None:
        st.warning("Please upload and process a PDF first.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)
        # st.balloons()
        #st.snow()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    docs = st.session_state.db.similarity_search(
    question,
    k=5
)
    context = ""

    for doc in docs:
        context += doc.page_content + "\n"

        prompt = f"""
You are DocQuery.

Answer only using the provided context.

If the answer is not present in the context, say:

'I could not find that information in the uploaded documents.'

Context:
{context}

Question:
{question}
"""

        with st.spinner(
    "🔍 Searching documents..."
):
            placeholder = st.empty()

    placeholder.info(
        "🧠 DocQuery AI is thinking..."
)
    response = llm.invoke(prompt)
    placeholder.empty()
    answer = response.content
    st.code(
    answer,
    language=None
)
    st.download_button(
    label="📥 Download Answer",
    data=answer,
    file_name="DocQuery_Answer.txt",
    mime="text/plain"
)
    retrieved_chunks = len(docs)

    with st.chat_message("assistant"):
            st.markdown(answer)
         
            with st.expander("📚 Sources Used", expanded=False):

                for doc in docs:

                    page = doc.metadata.get("page", "Unknown")

                    st.markdown(
                    f"**📄 Page {page+1}**"
        )

                    st.caption(
                    doc.page_content[:250]
        )

                    st.divider()
            st.caption(
        f"Retrieved {retrieved_chunks} document chunks"
)

            with st.expander(
                "📚 Source Chunks"
            ):
                for i, doc in enumerate(docs):

                    page = doc.metadata.get("page", "Unknown")

                    st.write(
                    f"📄 Page {page + 1}"
    )

                    st.write(
                    doc.page_content[:500]
    )

    st.divider()
                    

    st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        #st.snow()
   