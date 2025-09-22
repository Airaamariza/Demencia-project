from RAG_agent import rag_agent
from problemas import problem_agent
import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage

# Historiales de chat separados
history_rag = []
history_problem = []


def chat_with_rag_agent(user_input):
    global history_rag
    history_rag.append(HumanMessage(content=user_input))
    response = rag_agent.invoke({"messages": history_rag})
    ai_message = response['messages'][-1]
    history_rag.append(ai_message)

    chat_history = []
    for msg in history_rag:
        if isinstance(msg, HumanMessage):
            chat_history.append([msg.content, None])
        elif isinstance(msg, AIMessage):
            chat_history.append([None, msg.content])
    return chat_history, ""


def chat_with_problem_agent(user_input):
    global history_problem
    history_problem.append(HumanMessage(content=user_input))
    response = problem_agent.invoke({"messages": history_problem})
    ai_message = response['messages'][-1]
    history_problem.append(ai_message)

    chat_history = []
    for msg in history_problem:
        if isinstance(msg, HumanMessage):
            chat_history.append([msg.content, None])
        elif isinstance(msg, AIMessage):
            chat_history.append([None, msg.content])
    return chat_history, ""


with gr.Blocks() as demo:
    gr.Markdown("# Elige uno de los agentes")

    with gr.Tab("CognitIA"):
        gr.Markdown("## Conoce en profundidad la enfermedad")
        chatbot_rag = gr.Chatbot()
        user_input_rag = gr.Textbox(label="Escribe tu mensaje aquí...", placeholder="Escribe algo...", lines=1)
        send_btn_rag = gr.Button("Enviar")

        send_btn_rag.click(chat_with_rag_agent, inputs=user_input_rag, outputs=[chatbot_rag, user_input_rag])
        user_input_rag.submit(chat_with_rag_agent, inputs=user_input_rag, outputs=[chatbot_rag, user_input_rag])

    with gr.Tab("DemenSolve"):
        gr.Markdown("## Redacta un ejercicio mental")
        chatbot_problem = gr.Chatbot()
        user_input_problem = gr.Textbox(label="Escribe tu mensaje aquí...", placeholder="Escribe algo...", lines=1)
        send_btn_problem = gr.Button("Enviar")

        send_btn_problem.click(chat_with_problem_agent, inputs=user_input_problem, outputs=[chatbot_problem, user_input_problem])
        user_input_problem.submit(chat_with_problem_agent, inputs=user_input_problem, outputs=[chatbot_problem, user_input_problem])

demo.launch()
