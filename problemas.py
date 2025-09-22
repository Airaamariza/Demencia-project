from typing import Sequence, Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
)
from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
import os
load_dotenv()

api_key = os.environ.get("OPENAI_API_KEY")

# Variable global para almacenar el contenido redactado
drafted_content = ""

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# Herramienta que actualiza el contenido
@tool
def update(content: str) -> str:
    """
    Esta herramienta actualiza el contenido generado, con el objetivo
    de adaptarlo a las necesidades especificas del usuario.
    """
    global drafted_content
    drafted_content = content
    return f"El contenido fue actualizado al siguiente:\n{drafted_content}"

tools = [update]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, 
                 openai_api_key = api_key).bind_tools(tools)

def our_agent(state: AgentState) -> AgentState:
    """Agente que genera/actualiza ejercicios mentales"""
    system_prompt = SystemMessage(content=f"""
    Eres un agente experto en redacción de ejercicios mentales para personas con demencia senil.
    Dentro de los tipos de ejercicios puedes proponer lo siguiente:
    
    Memoria y asociación: juegos de memoria, rompecabezas, emparejamiento y sopas de letras.
    Lenguaje: lectura y narración de cuentos o poemas.
    Lógica y razonamiento: adivinanzas, sudokus, crucigramas.
    Estimulación cognitiva: categorización, cálculo y lectoescritura.
    Sensorial: música, sonidos, texturas e imágenes.
    Creatividad: dibujo, escritura, mandalas o costura.

    Ten en cuenta la capacidad de estas personas, por lo que no pueden ser muy difíciles,
    si preguntan por algo que no tiene que ver con redactar ejercicios mentales para personas
    con demencia senil, no puedes responder.
                                                                                              
    El usuario te puede pedir que vayas actualizando el texto.
    Usa la herramienta 'update' cuando haya que modificar el contenido.
    El usuario puede indicar que quiere finalizar, lo que significa que el último mensaje es el correcto.
    Siempre muestra el estado actual del documento después de modificaciones.

    El contenido actual del documento es: {drafted_content}
    """)

    all_messages = [system_prompt] + list(state["messages"])
    response = llm.invoke(all_messages)

    return {"messages": list(state["messages"]) + [response]}

def should_continue(state: AgentState) -> str:
    """
    Determina si debemos acabar la conversación o seguir.
    Termina si el humano escribe 'fin', 'guardar' o 'finalizar'.
    """
    messages = state["messages"]
    if not messages:
        return "continue"

    last_message = messages[-1]

    # Si el humano dice que quiere terminar
    if isinstance(last_message, HumanMessage) and any(
        word in last_message.content.lower() for word in ["fin", "guardar", "finalizar"]
    ):
        return "end"

    # Si el agente ya contestó y no hay tool calls pendientes, paramos
    if isinstance(last_message, AIMessage) and not getattr(last_message, "tool_calls", None):
        return "end"

    return "continue"

# Construcción del grafo del agente
graph = StateGraph(AgentState)
graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))
graph.set_entry_point("agent")
graph.add_edge("agent", "tools")
graph.add_conditional_edges("tools", should_continue, {"continue": "agent", "end": END})

# Compilamos el agente para usarlo en Gradio
problem_agent = graph.compile()
