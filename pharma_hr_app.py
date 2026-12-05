"""
ArogyaLife Pharma HR Assistant - Streamlit Chatbot Application
Powered by LangGraph (AI Routing, Parallel Checks, Quality Loop, SQLite Checkpointing, Human-in-the-Loop)
Configured for both local (.env) and Streamlit Cloud (.streamlit/secrets.toml) deployment.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from pharma_hr_data import COMPANY_NAME, EMPLOYEE_PROFILES
from pharma_hr_graph import (
    available_providers,
    build_pharma_hr_graph,
    save_graph_image,
)

st.set_page_config(
    page_title="ArogyaLife Pharma — HR AI Agent",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_graph():
    return build_pharma_hr_graph()


@st.cache_resource
def get_graph_image_path() -> str | None:
    graph = get_graph()
    path = Path(__file__).resolve().parent / "pharma_hr_graph.png"
    if path.exists():
        return str(path)
    saved = save_graph_image(graph, path)
    return str(saved) if saved else None


def init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"hr-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None
    if "selected_emp_id" not in st.session_state:
        st.session_state.selected_emp_id = "EMP1042"


def start_new_thread() -> None:
    st.session_state.thread_id = f"hr-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.pending_interrupt = None


def run_hr_query(user_text: str, emp_id: str, provider: str) -> None:
    """Invoke the LangGraph workflow for a user message and handle normal or interrupted completion."""
    graph = get_graph()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    st.session_state.messages.append({"role": "user", "content": user_text})

    initial_input = {
        "user_query": user_text,
        "emp_id": emp_id,
        "provider": provider,
    }

    with st.spinner("Running LangGraph HR workflow (Routing -> Parallel Checks -> Quality Audit)..."):
        result = graph.invoke(initial_input, config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        st.session_state.pending_interrupt = payload
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    f"**Paused for HRBP / Manager Approval**\n\n"
                    f"**Reason:** {payload.get('escalation_reason', 'Policy threshold exceeded.')}\n\n"
                    f"**Draft Assessment:** {payload.get('draft_answer', '')}"
                ),
                "trace": result.get("trace", []),
                "score": result.get("review_score", 0),
                "rewrites": result.get("rewrite_count", 0),
                "category": result.get("category", ""),
            }
        )
    else:
        st.session_state.pending_interrupt = None
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.get("final_answer", "Done."),
                "trace": result.get("trace", []),
                "score": result.get("review_score", 0),
                "rewrites": result.get("rewrite_count", 0),
                "category": result.get("category", ""),
            }
        )


def resume_hr_approval(decision: str, remarks: str) -> None:
    """Resume a checkpointed LangGraph thread after HRBP/Manager decision."""
    graph = get_graph()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.spinner(f"Resuming checkpointed workflow with HR decision: {decision}..."):
        result = graph.invoke(
            Command(resume={"decision": decision, "remarks": remarks}),
            config,
        )

    st.session_state.pending_interrupt = None
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.get("final_answer", "Decision recorded."),
            "trace": result.get("trace", []),
            "score": result.get("review_score", 0),
            "rewrites": result.get("rewrite_count", 0),
            "category": result.get("category", ""),
        }
    )


def main() -> None:
    init_session_state()

    providers = available_providers()
    if not providers:
        st.error(
            "No LLM API key detected. Please configure `GROQ_API_KEY` or `DEEPSEEK_API_KEY` "
            "in Streamlit Cloud **App Settings -> Secrets** (`secrets.toml`) or in a local `.env` file."
        )
        st.code('GROQ_API_KEY = "gsk_..."\nDEEPSEEK_API_KEY = ""', language="toml")
        st.stop()

    # ------------------------------------------------------------------ Sidebar
    with st.sidebar:
        st.markdown(f"### 🧬 {COMPANY_NAME}")
        st.caption("India PeopleOps & Pharma Compliance AI")

        emp_options = list(EMPLOYEE_PROFILES.keys())
        emp_labels = {
            eid: f"{EMPLOYEE_PROFILES[eid]['name']} ({eid}) — {EMPLOYEE_PROFILES[eid]['department'].split('-')[0].strip()}"
            for eid in emp_options
        }
        selected_emp = st.selectbox(
            "Active Employee Persona (HRIS)",
            options=emp_options,
            format_func=lambda eid: emp_labels[eid],
            key="selected_emp_id",
        )
        emp = EMPLOYEE_PROFILES[selected_emp]

        with st.container(border=True):
            st.markdown(f"**{emp['name']}** · `{emp['grade']}`")
            st.caption(f"{emp['role']}\n\n📍 {emp['unit']}")
            c1, c2 = st.columns(2)
            c1.metric("PL Balance", f"{emp['leave_balance']['PL']} d")
            c2.metric("CL / SL", f"{emp['leave_balance']['CL']}d / {emp['leave_balance']['SL']}d")
            c3, c4 = st.columns(2)
            c3.metric("CTC", f"₹{emp['ctc_lpa']}L")
            c4.metric("Tenure", f"{emp['tenure_years']} yrs")
            if emp["critical_duty_flag"]:
                st.warning("Active USFDA / EU-GMP Audit Lock", icon="⚠️")

        st.divider()
        provider = st.selectbox("LLM Provider", options=providers, index=0)
        st.caption(f"Checkpoint Thread: `{st.session_state.thread_id}`")
        if st.button("🔄 Start New HR Thread", use_container_width=True):
            start_new_thread()
            st.rerun()

        st.divider()
        st.markdown("**LangGraph Features Active**")
        st.markdown(
            "- `AI Routing` (Pydantic structured intent)\n"
            "- `Parallel Fan-Out` (Policy + HRIS + Guardrails)\n"
            "- `Self-Review Loop` (Score audit + rewrite cap)\n"
            "- `SQLite Checkpointing` (Multi-turn memory)\n"
            "- `Human-in-the-Loop` (`interrupt` + `Command`)"
        )

    # ------------------------------------------------------------------ Header & Tabs
    st.title("ArogyaLife Pharma — HR Assistant AI Agent")
    st.caption(
        "Intelligent LangGraph automation for Indian Pharma Leaves, Compensation (CTC/PF/Gratuity/DA), "
        "GMP Plant Allowances, and UCPMP/POSH Compliance."
    )

    tab_chat, tab_arch = st.tabs(["💬 HR Agent Chat", "🗺️ LangGraph Architecture"])

    # ------------------------------------------------------------------ Tab 1: Chat
    with tab_chat:
        st.markdown("**Try a realistic Indian Pharma HR scenario:**")
        q_cols = st.columns(4)
        sample_prompts = [
            ("🗓️ Leave & Balance", "Check my leave balances and tell me if I can take 2 days of Casual Leave next week."),
            ("🏭 GMP Audit Leave (HITL)", "I need to apply for 5 days of Privilege Leave next week for a family wedding."),
            ("💰 CTC, PF & Gratuity", "Break down my monthly Basic, HRA, EPF deduction, and tell me if I am eligible for Gratuity."),
            ("🏥 ₹40k Advance (HITL)", "I need to apply for a Rs 40,000 medical emergency salary advance."),
        ]

        triggered_sample: str | None = None
        for idx, (label, prompt_text) in enumerate(sample_prompts):
            disabled = st.session_state.pending_interrupt is not None
            if q_cols[idx].button(label, use_container_width=True, disabled=disabled):
                triggered_sample = prompt_text

        st.divider()

        if not st.session_state.messages:
            st.info(
                f"Hello **{emp['name']}**! Ask me anything about your leaves, CTC/PF/Gratuity, "
                "GMP plant allowances, field sales DA, UCPMP 2024, POSH, or notice period buyouts."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("trace"):
                    meta_parts = []
                    if msg.get("category"):
                        meta_parts.append(f"Route: `{msg['category']}`")
                    if msg.get("score"):
                        meta_parts.append(f"Quality Audit: `{msg['score']}/10` (drafts: {msg.get('rewrites', 1)})")
                    label = "🔍 LangGraph Execution Trace" + (f" — {' | '.join(meta_parts)}" if meta_parts else "")
                    with st.expander(label, expanded=False):
                        for step in msg["trace"]:
                            st.markdown(f"- `{step}`")

        # Human-in-the-Loop Approval Card when graph is paused on interrupt()
        if st.session_state.pending_interrupt is not None:
            req = st.session_state.pending_interrupt
            with st.container(border=True):
                st.subheader("🛡️ HRBP / Manager Approval Required (Graph Paused)")
                col_a, col_b, col_c = st.columns(3)
                col_a.markdown(f"**Employee:** {req.get('employee_name')} (`{req.get('emp_id')}`)")
                col_b.markdown(f"**Manager:** {req.get('manager')}")
                col_c.markdown(f"**Category:** `{req.get('category')}`")

                st.warning(f"**Compliance Trigger:** {req.get('escalation_reason')}")
                remarks = st.text_input(
                    "HRBP / Manager Remarks (optional)",
                    placeholder="e.g., Approved with handover to Deputy QA Lead",
                    key="hr_remarks_input",
                )
                btn_approve, btn_reject = st.columns(2)
                if btn_approve.button("✅ Approve Request", type="primary", use_container_width=True):
                    resume_hr_approval("approve", remarks)
                    st.rerun()
                if btn_reject.button("❌ Decline Request", use_container_width=True):
                    resume_hr_approval("reject", remarks)
                    st.rerun()

        chat_prompt = st.chat_input(
            "Ask an HR question or submit a leave / advance / policy request...",
            disabled=st.session_state.pending_interrupt is not None,
        )

        active_prompt = triggered_sample or chat_prompt
        if active_prompt:
            run_hr_query(active_prompt, selected_emp, provider)
            st.rerun()

    # ------------------------------------------------------------------ Tab 2: Graph Diagram
    with tab_arch:
        st.subheader("Compiled LangGraph Agent Workflow")
        st.markdown(
            "Every user turn enters `intake_and_classify`, branches either to `quick_hr_chat` or fans out across "
            "three parallel checks (`check_policy_kb`, `check_employee_profile`, `check_compliance_guardrails`), "
            "loops through `draft_hr_response <-> review_response` until quality ≥ 7 (max 2 drafts), and pauses at "
            "`hr_human_approval` whenever Indian Pharma compliance thresholds require Manager/HRBP sign-off."
        )
        img_path = get_graph_image_path()
        if img_path:
            st.image(img_path, caption="ArogyaLife Pharma HR Agent — LangGraph StateGraph", use_container_width=False)
        else:
            st.info("PNG diagram could not be rendered online; showing Mermaid graph syntax:")
            st.code(get_graph().get_graph().draw_mermaid(), language="mermaid")


if __name__ == "__main__":
    main()
