from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings  # NOVO
from dotenv import load_dotenv

# esse arquivo é para criar o banco de dados, OBS: não conseguir usar a IA então estou usando outra alternativa que é o sentence-transformers

load_dotenv()

PASTA_BASE = "base"

def criar_db():
    documentos = carregar_documento()
    chunks = dividir_chunks(documentos)
    vetorizar_chunks(chunks)

def carregar_documento():
    carregador = PyPDFDirectoryLoader(PASTA_BASE, glob="**/*.pdf")
    documentos = carregador.load()
    return documentos

def dividir_chunks(documentos):
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=500,
        length_function=len, add_start_index=True
    )
    chunks = separador_documentos.split_documents(documentos)
    print(len(chunks))
    return chunks

def vetorizar_chunks(chunks):
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")  # NOVO
    db = Chroma.from_documents(chunks, embeddings, persist_directory="db")
    print("banco de dados criados")

criar_db()