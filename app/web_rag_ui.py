import gradio as gr
from dotenv import load_dotenv

from data.ingest import ingest_website
from agent.web_rag_coordinator import WebRAGCoordinator


load_dotenv()

coordinator = WebRAGCoordinator()


def ingest_website_url(url: str):
    if not url or not url.strip():
        return "Please enter a website URL."

    return ingest_website(url.strip())


def ask_agent(question: str):
    if not question or not question.strip():
        return "Please enter a question."

    return coordinator.run(question.strip(), session_id="gradio-session")


with gr.Blocks(title="LangChain Web RAG Agent") as demo:
    gr.Markdown("# LangChain Web RAG Agent")
    gr.Markdown(
        "Ingest a website, then ask questions through a routed LangChain agent. "
        "The agent can answer directly, search the web, summarize web information, "
        "or answer from indexed website content using RAG."
    )

    with gr.Tab("Website Ingestion"):
        website_url = gr.Textbox(
            label="Website URL",
            placeholder="https://python.langchain.com/docs/introduction/"
        )
        website_button = gr.Button("Ingest Website")
        website_output = gr.Textbox(label="Website Ingestion Status")

        website_button.click(
            fn=ingest_website_url,
            inputs=website_url,
            outputs=website_output
        )

    with gr.Tab("Ask Agent"):
        question = gr.Textbox(
            label="Question",
            placeholder="According to the indexed website, what can you build with LangChain?"
        )
        ask_button = gr.Button("Ask")
        answer = gr.Textbox(label="Answer", lines=12)

        ask_button.click(
            fn=ask_agent,
            inputs=question,
            outputs=answer
        )

    with gr.Tab("Route Guide"):
        gr.Markdown(
            """
            ## Route Guide

            **Direct Answer**
            - Use for simple or stable questions that do not need retrieval or web search.

            **WebSearch**
            - Use for current, recent, live, or time-sensitive questions.

            **WebSummary**
            - Use for broad summaries of current web information.

            **Website Query**
            - Use when asking about an indexed website, loaded website, website documentation, or ingested website content.
            """
        )


if __name__ == "__main__":
    demo.launch()
