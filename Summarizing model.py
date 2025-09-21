import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 🔑 Gemini API Key
os.environ["GOOGLE_API_KEY"] = input("API KEY:- ")

# 1. Load all text files from datatxt folder (including subfolders)
def load_all_texts(folder_path="datatxt"):
    docs = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".txt"):
                file_path = os.path.join(root, file)
                loader = TextLoader(file_path, encoding="utf-8")
                docs.extend(loader.load())
    return docs

docs = load_all_texts("datatxt")

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs_chunked = text_splitter.split_documents(docs)

# 3. Create Legal-BERT embeddings
model_name = "law-ai/InLegalBERT"
embeddings = HuggingFaceEmbeddings(model_name=model_name)

# 4. Store embeddings in FAISS
vectorstore = FAISS.from_documents(docs_chunked, embeddings)

# 5. Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.2)

# 6. Build RAG (RetrievalQA)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 10}),
    chain_type="stuff"
)

# 7. Infinite chatbot loop
print("📜 Legal Chatbot Ready! Type 'exit' to quit.\n")
while True:
    query = input("Ask your question: ")
    if query.lower() in ["exit", "quit", "bye"]:
        print("👋 Exiting chatbot. Goodbye!")
        break
    answer = qa_chain.run(query+" ELI5")
    print("Answer:", answer, "\n")
