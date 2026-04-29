import gradio as gr
from dotenv import load_dotenv
from dewey import Dewey
from models import AzureSearchConfig, AzureOpenAIConfig
import os
import uuid
import json

# Arthur Observability SDK
from arthur_observability_sdk import Arthur
from opentelemetry import trace
from opentelemetry import context as otel_ctx
from opentelemetry.trace import set_span_in_context
from opentelemetry.context import set_value as otel_set_value
from openinference.semconv.trace import SpanAttributes, OpenInferenceSpanKindValues

load_dotenv()

# ── Arthur Observability ──────────────────────────────────────────────────────
task_id = os.environ.get("ARTHUR_TASK_ID", "55b5a963-92ae-4866-b031-22b5315d13c7")
arthur = Arthur(
    api_key=os.environ.get("ARTHUR_API_KEY"),
    base_url=os.environ.get("ARTHUR_BASE_URL", "https://ians-engine.sandbox.arthur.ai"),
    task_id=task_id,
    service_name="dewey",
    resource_attributes={"arthur.task": task_id},
)
arthur.instrument_openai()

tracer = trace.get_tracer(__name__)
# ─────────────────────────────────────────────────────────────────────────────


oai_config = AzureOpenAIConfig(
    endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    embedding_deployment=os.environ["EMBEDDING_DEPLOYMENT_NAME"],
    embedding_model=os.environ["EMBEDDING_MODEL_NAME"],
    chat_deployment=os.environ["CHATGPT_DEPLOYMENT_NAME"],
    chat_model=os.environ["CHATGPT_MODEL_NAME"]
)

search_config = AzureSearchConfig(
    service_endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
    index_name=os.environ["AZURE_SEARCH_INDEX_NAME"],
    key=os.environ["AZURE_SEARCH_API_KEY"]
)

dewey = Dewey(oai_config, search_config)


def chat_with_dewey(message, history, session_state):
    # Initialize session if needed
    if session_state["session_id"] is None:
        session_state["session_id"] = str(uuid.uuid4())
        session_state["user_data"]["message_count"] = 0

    # Track message count
    session_state["user_data"]["message_count"] += 1

    # Add user message to history and show it immediately
    history.append({"role": "user", "content": message})
    yield history, session_state  # yield BEFORE creating span (safe for OTel context)

    # ── Root CHAIN span — ties all sub-spans into one trace per user turn ─────
    session_id = session_state["session_id"]
    root_span = tracer.start_span("chat_with_dewey")
    root_span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND,
                            OpenInferenceSpanKindValues.CHAIN.value)
    root_span.set_attribute(SpanAttributes.INPUT_VALUE, message)

    # Embed both the active span and the session ID into the context so every
    # child span (auto-instrumented OpenAI calls, retrieval, tool spans) is
    # linked to this trace and session in Arthur Engine.
    span_ctx = set_span_in_context(
        root_span,
        otel_set_value(SpanAttributes.SESSION_ID, session_id),
    )
    token = otel_ctx.attach(span_ctx)

    final_response = ""
    try:
        # Stream the response from Dewey
        history_length = len(history)
        for response, steps in dewey.process(message, history[:-1]):
            history = history[:history_length]
            for step in steps:
                history.append({
                    "role": "assistant",
                    "content": f"{step.get('content', '')}",
                    "metadata": {
                        "title": step["title"],
                        "status": step["status"]
                    }
                })
            history.append({
                "role": "assistant",
                "content": response
            })
            final_response = response

            # Detach before yielding to Gradio — the framework may resume the
            # generator in a different async task / thread.  Re-attach right
            # after so that the next iteration's sub-spans stay under the root.
            otel_ctx.detach(token)
            yield history, session_state
            token = otel_ctx.attach(span_ctx)

        root_span.set_attribute(SpanAttributes.OUTPUT_VALUE, final_response)
    finally:
        root_span.end()
        otel_ctx.detach(token)
    # ─────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Dewey") as demo:
    gr.Markdown("# Dewey")
    gr.Markdown("A newsroom archive assistant.")
    
    # Session state
    session_state = gr.State({"session_id": None, "user_data": {}})
    
    chatbot = gr.Chatbot(type="messages", label="Dewey")
    msg = gr.Textbox(label="Message", placeholder="Ask your question here...")
    clear = gr.Button("Clear")
    
    msg.submit(chat_with_dewey, [msg, chatbot, session_state], [chatbot, session_state])
    msg.submit(lambda: "", None, [msg])
    clear.click(lambda: [], None, [chatbot])

demo.launch()
