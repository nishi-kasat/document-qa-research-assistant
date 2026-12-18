"""
AI Research Agent — a tool-calling agent built on top of the RAG pipeline.

Routes each message to one of: document_qa (the existing RAG chain), summarize,
calculator, or out_of_scope. Shows the routing decision (which tool was picked,
how, and with what confidence) so the agent's behavior is inspectable rather
than a black box.
"""
import streamlit as st

from src.agent.agent import ToolCallingAgent

st.set_page_config(page_title="AI Research Agent", layout="wide")

st.markdown("## 🤖 AI Research Agent")
st.caption(
    "A tool-calling agent built on top of the Document Q&A pipeline. It routes each message to the "
    "right tool — answer from your documents, summarize them, or do arithmetic — instead of always "
    "running the same fixed chain."
)

if "agent" not in st.session_state:
    st.session_state.agent = ToolCallingAgent(st.session_state.get("rag_chain"))
else:
    st.session_state.agent.set_rag_chain_manager(st.session_state.get("rag_chain"))

if "agent_chat_history" not in st.session_state:
    st.session_state.agent_chat_history = []

with st.sidebar:
    st.markdown("### Agent Routing")
    backend = st.session_state.agent.router.backend
    if backend == "ml_classifier":
        st.success("Routing with the fine-tuned intent classifier (PyTorch + Transformers).")
    else:
        st.warning(
            "No trained classifier found — routing with a keyword heuristic.\n\n"
            "Run `python scripts/train_intent_classifier.py` to train the ML router "
            "(takes well under a minute on CPU)."
        )

    st.markdown("---")
    st.markdown("### Optional: real LLM function calling")
    use_openai_fc = st.checkbox(
        "Use OpenAI native tool calling instead of the ML router",
        value=False,
        help="If enabled, the OpenAI model itself decides which tool to call, using the API's "
        "native `tools=` function-calling parameter, instead of the local intent classifier.",
    )
    openai_key_for_agent = ""
    if use_openai_fc:
        openai_key_for_agent = st.text_input("OpenAI API Key", type="password")

    st.markdown("---")
    if st.session_state.get("rag_chain") is None:
        st.info("No documents indexed yet. Go to the main app tab and process a document first — "
                 "document_qa and summarize will work once you do.")
    else:
        st.success("Documents are indexed — document_qa and summarize tools are live.")

    if st.button("Clear agent chat"):
        st.session_state.agent_chat_history = []

st.markdown("#### Try it")
col_a, col_b, col_c = st.columns(3)
with col_a:
    example_qa = st.button("📄 What does the document say about the main topic?", use_container_width=True)
with col_b:
    example_sum = st.button("📝 Summarize the document", use_container_width=True)
with col_c:
    example_calc = st.button("🧮 What is 128 times 37?", use_container_width=True)

user_message = None
if example_qa:
    user_message = "What does the document say about the main topic?"
elif example_sum:
    user_message = "Summarize the document"
elif example_calc:
    user_message = "What is 128 times 37?"

typed = st.chat_input("Ask a document question, request a summary, or give me some math...")
if typed:
    user_message = typed

for turn in st.session_state.agent_chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("trace"):
            with st.expander("Agent trace"):
                st.json(turn["trace"])

if user_message:
    with st.chat_message("user"):
        st.markdown(user_message)
    st.session_state.agent_chat_history.append({"role": "user", "content": user_message})

    provider = "OpenAI" if use_openai_fc and openai_key_for_agent else ""
    result = st.session_state.agent.run(
        user_message, provider=provider, api_key=openai_key_for_agent, model_name="gpt-4o-mini"
    )

    with st.chat_message("assistant"):
        st.markdown(result["final_answer"])
        badge_tool = result["selected_tool"]
        badge_method = result["routing_method"]
        confidence = result.get("confidence")
        conf_str = f" · confidence {confidence:.2f}" if isinstance(confidence, float) else ""
        st.caption(f"🔧 tool: `{badge_tool}` · routed by: `{badge_method}`{conf_str}")
        with st.expander("Agent trace"):
            st.json(result)

    st.session_state.agent_chat_history.append(
        {"role": "assistant", "content": result["final_answer"], "trace": result}
    )
