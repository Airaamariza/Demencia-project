from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders.pdf import PyPDFDirectoryLoader
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import os
from langchain.schema import Document


load_dotenv()
api_key = os.environ.get("OPENAI_API_KEY")

path = "data/"


#try:
#        documents = PyPDFLoader(path).load()
#        print(f"Pdf cargado con éxito, longitud {len(documents)} páginas")
#    except Exception as e:
#        
#        print(f"Archivo no pudo cargarse {str(e)}")


#Función para partir documentos
def split_docs():
    

    try:
        documents = PyPDFDirectoryLoader(path).load()
        print(f"Pdf cargado con éxito")
    except Exception as e:
        print(f"Archivo no pudo cargarse {str(e)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    try:    
        chunks = splitter.split_documents(documents)
        print(f"Chunks conseguidos, total {len(chunks)} chunks")

    except Exception as e:
        
        print(f"Error partiendo el documento en chunks: {str(e)}")
        
    
    return chunks

#Construir vectorstore
def build_vectorstore():

    chunks = split_docs()
    if not chunks:

        print("NO HAY NINGÚN CHUNK DISPONIBLE")
        return None

    emb_model = OpenAIEmbeddings(model="text-embedding-3-small",
                                 openai_api_key = api_key)
    persist_dict = "/home/airamariza/Cosas/LangGraph"
    collection_name = "tnf_db"

    try:
        vs = Chroma.from_documents(
            documents=chunks,
            embedding=emb_model,
            persist_directory=persist_dict,
            collection_name=collection_name
        )
        print("Base de datos Chroma creada")
        return vs
    except Exception as e:
        print(f"Error creando la base de datos vectorial Chroma: {str(e)}")
        return None

#Construir retriever
def build_retriever(vs):

    return vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )


def main():

    build_vectorstore()

if __name__ == "__main__":
    main()