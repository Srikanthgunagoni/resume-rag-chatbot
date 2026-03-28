from langchain_community.document_loaders import TextLoader
loader=TextLoader("clean_data.txt")
documents=loader.load()
#print(documents)
# converting the loaded pdf into the chunks for better answer
from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50
)
chunks=text_splitter.split_documents(documents)
print(len(chunks))
#print(chunks[1])
#load embedding model
from langchain_huggingface import HuggingFaceEmbeddings
embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
#creating embeddings for chunks
vector=embeddings.embed_documents([chunk.page_content for chunk in chunks])
#print(vector)
from langchain_chroma import Chroma
# initializing the vector db
# creating c chroma database object
import shutil
shutil.rmtree("./chroma_db", ignore_errors=True)

vector_db = Chroma(
    collection_name="resume_collection",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

vector_db.add_documents(chunks)
#user query
from fastapi import FastAPI
from langchain_community.llms import Ollama
llm = Ollama(model="gemma3:4b")
app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/ask")
def ask(query:str):
    result=vector_db.similarity_search(query,k=5)
    context = "\n".join([doc.page_content for doc in result])
    print("------ QUALIFIED CHUNKS ------")
    for i, doc in enumerate(result):
        print(f"\nChunk {i+1}:")
        print(doc.page_content)
    print("-----------------------------")
    prompt = f"""
    Answer the question using ONLY the given context.

    Rules:
    1. Start with a short sentence including "Srikanth".
    2. Then give bullet points (if multiple items exist).
    3. Do NOT return only raw data.
    4. Do NOT add extra information outside context.

    Context:
    {context}

    Question:
    {query}
    """
    response=llm.invoke(prompt)
    return {"answer": response}



