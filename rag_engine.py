import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

# Baza adı
COLLECTION_NAME = "socar_archive_data"
DB_PATH = "./chroma_db"

def initialize_vector_db(text_data):
    """
    Çıxarılmış mətni kiçik hissələrə bölür və vektora çevirib ChromaDB-də saxlayır.
    """
    
    # 1. Mətni kiçik hissələrə bölmək (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    docs = text_splitter.create_documents([text_data])

    # 2. Embeddings (Mənanı rəqəmsal vektora çevirən model)
    # Bu model lokal işləyir və internet bağlantısı tələb etmir
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # 3. ChromaDB-yə yükləmək
    # Hər dəfə yeni sənəd yüklənəndə yeni bir baza yaradırıq.
    db = Chroma.from_documents(
        docs, 
        embeddings, 
        collection_name=COLLECTION_NAME, 
        persist_directory=DB_PATH
    )
    db.persist() # Yaddaşa yazırıq
    return db

def retrieve_relevant_data(db, query, k=3):
    """
    Verilən suala ən uyğun mətn hissələrini (kontekst) bazadan tapır.
    """
    # Sualla ən çox əlaqəli 3 mətn hissəsini tapırıq
    docs = db.similarity_search(query, k=k)
    
    # Tapılan mətnləri LLM-ə kontekst kimi ötürmək üçün birləşdiririk
    context = "\n\n".join([doc.page_content for doc in docs])
    return context