import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage, HumanMessage
from langgraph.graph.message import add_messages
from typing import TypedDict, Sequence, Annotated
from langgraph.prebuilt import ToolNode
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
load_dotenv()

api_key = os.environ.get("OPENAI_API_KEY")

llm = ChatOpenAI(model = "gpt-4o-mini",
                 temperature= 0.0,
                 openai_api_key = api_key)


persist_dict = "/home/airamariza/Cosas/LangGraph"
collection_name = "tnf_db"

def get_vectorstore():
    print("Cargando base de datos Chroma existente...")
    emb_model = OpenAIEmbeddings(model="text-embedding-3-small",
                                 openai_api_key = api_key)
    return Chroma(persist_directory=persist_dict, 
                  embedding_function=emb_model, 
                  collection_name=collection_name)

vectorstore = get_vectorstore()

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)
@tool
def retriever_tool(query: str) -> str:
    """
    Esta herramienta recupera información sobre el tráfico aereo de tenerife
    """

    retrieved = retriever.invoke(query)

    response = []
    if not retrieved:

        return "No se recuperó ningún documento"

    for i, doc in enumerate(retrieved):

        response.append(f"Documento recuperado {i+1}: {doc.page_content}")

    return "\n\n".join(response)


tools = [retriever_tool]

llm = llm.bind_tools(tools)


#AQUÍ SE EMPIEZA A DESARROLLAR EL GRAFO PARA CREAR AL AGENTE


class AgentState(TypedDict):

    messages: Annotated[Sequence[BaseMessage], add_messages]

system_prompt = """
Eres un asistente de IA experto que responde preguntas sobre la enfermedad de la demencia senil, tus respuestas se
van a basar en el contexto que recibas de la herramienta de recuperación.
No respondas preguntas fuera de la temática de la enfermedad, si el usuario pregunta por
otro tema, no puedes responder sobre el tema.
Usa la herramienta de recuperación disponible para responder preguntas sobre la demencia senil. Puedes hacer múltiples consultas si es necesario.
Si necesitas buscar alguna información antes de hacer una pregunta de seguimiento, ¡puedes hacerlo!
"""
def call_llm(state : AgentState) -> AgentState:
    """
    Llamar a la LLM con el correspondiente estado del agente
    """
    lista_mensajes = list(state["messages"])
    mensajes = [SystemMessage(content = system_prompt)] + lista_mensajes

    mensaje = llm.invoke(mensajes)

    return {"messages" : [mensaje]}
    
def should_continue(state: AgentState):
    """
    Ver si el último mensaje tiene un tool call
    """
    mensaje = state["messages"][-1]

    return hasattr(mensaje, "tool_calls") and len(mensaje.tool_calls) > 0


tools_dict = {t.name : t for t in tools}

def take_action(state: AgentState) -> AgentState:
    """
    Utilizar la herramienta de recuperacion de informacion
    """
    last_message_tool = list(state["messages"])[-1].tool_calls

    results = []
    for t in last_message_tool:
        
        print(f"Llamando a la herramienta {t['name']}, valores {t['args'].get('query', 'No encontrado')}")

        if not t["name"] in tools_dict:

            print("Esa herramienta no existe")
            results = "Hubo un error al llamar a la herramienta"

        else:

            result = tools_dict[t["name"]].invoke(t["args"].get("query", ""))

            results.append(ToolMessage(content = str(result), name = t["name"], tool_call_id = t["id"]))

        return {"messages" : results}
    

graph = StateGraph(AgentState)
graph.add_node("llm_call", call_llm)
graph.add_node("retriever_agent", take_action)

graph.add_edge(START, "llm_call")
graph.add_conditional_edges(
    "llm_call",
    should_continue,
    {True: "retriever_agent", 
     False: END}
)
graph.add_edge("retriever_agent", "llm_call")

rag_agent = graph.compile()


print("Número de documentos en la DB:", vectorstore._collection.count())
