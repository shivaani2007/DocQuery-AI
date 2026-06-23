from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq


load_dotenv()


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

print("\nWelcome to DocQuery!")
print("Type 'exit' to quit.\n")

while True:

    query = input("Ask a question: ")

    if query.lower() == "exit":
        print("\nThank you for using DocQuery!")
        break

    docs = db.similarity_search(query, k=3)

    context = ""

    for doc in docs:
        context += doc.page_content + "\n"

   
    llm = ChatGroq(
        model="llama-3.1-8b-instant"
    )

    prompt = f"""
Answer only from the given context.

Context:
{context}

Question:
{query}
"""
    response = llm.invoke(prompt)

    print("\nDocQuery Answer:\n")
    print(response.content)
    print("\n" + "-" * 50 + "\n")