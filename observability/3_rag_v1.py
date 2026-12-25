# pip install -U langchain langchain-nvidia-ai-endpoints langchain-community langchain-text-splitters faiss-cpu pymupdf fastembed python-dotenv

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding

load_dotenv()  # expects NVIDIA_API_KEY in .env

PDF_PATH = "islr.pdf"
INDEX_DIR = "faiss_islr_index"

# Direct wrapper around fastembed to avoid langchain-community's version check bug
# ("0.10.0" < "0.2.0" evaluates True as a string comparison).
class FastEmbedWrapper(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [e.tolist() for e in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.query_embed(text)).tolist()

# 1) Embeddings
emb = FastEmbedWrapper(model_name="BAAI/bge-small-en-v1.5")

# 2) Load existing FAISS index, or build and save it once
if os.path.exists(INDEX_DIR):
    vs = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
else:
    loader = PyMuPDFLoader(PDF_PATH)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = splitter.split_documents(docs)

    vs = FAISS.from_documents(splits, emb)
    vs.save_local(INDEX_DIR)

retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 3) Prompt & Chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

llm = ChatNVIDIA(model="nvidia/nemotron-3.5-super-vl-120b-a12b", temperature=0)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

# 4) Interactive Q&A loop
print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
while True:
    try:
        q = input("\nQ: ").strip()
        if not q:
            continue
        ans = chain.invoke(q)
        print("\nA:", ans)
    except KeyboardInterrupt:
        print("\nExiting.")
        break
