"""
ArogyaLife Pharma HR Assistant - LangGraph Workflow Engine

Demonstrates all LangGraph capabilities in an Indian Pharma HR domain:
1. Nodes & Edges (StateGraph)
2. TypedDict State with reducers (multi-turn chat history + per-turn parallel merge)
3. AI Routing via Pydantic structured output (intake_and_classify)
4. Parallel Fan-Out / Fan-In (policy KB, HRIS employee profile, compliance guardrails)
5. Quality Self-Review Loop (draft_hr_response <-> review_response with retry cap)
6. Human-in-the-Loop Approval Gate (interrupt + Command(resume=...))
7. Persistent Checkpointing (SqliteSaver with thread_id)
8. Graph PNG visualization (draw_mermaid_png) & Streamlit Cloud secrets compatibility
"""

from __future__ import annotations

import operator
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from pharma_hr_data import (
    COMPANY_NAME,
    EMPLOYEE_PROFILES,
    format_employee_summary,
    get_policy_context,
)

# Load local .env if present (never overrides Streamlit Cloud secrets)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

PASS_SCORE = 7
MAX_REWRITES = 2
AUTO_ADVANCE_LIMIT_INR = 25000
AUTO_LEAVE_LIMIT_DAYS = 3

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


def get_secret(key: str, default: str = "") -> str:
    """Read config from Streamlit secrets first (Cloud), then environment/.env (local)."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip()


def available_providers() -> list[str]:
    """Return configured LLM providers in priority order."""
    providers: list[str] = []
    if get_secret("GROQ_API_KEY"):
        providers.append("Groq")
    if get_secret("DEEPSEEK_API_KEY"):
        providers.append("DeepSeek")
    return providers


def create_chat_model(provider: str | None = None, temperature: float = 0.1, max_tokens: int = 500):
    """Instantiate ChatGroq or ChatDeepSeek using st.secrets or .env."""
    providers = available_providers()
    if not providers:
        raise RuntimeError(
            "No API key found. Set GROQ_API_KEY or DEEPSEEK_API_KEY in .streamlit/secrets.toml or .env."
        )

    chosen = provider if provider in providers else providers[0]
    if chosen == "Groq":
        from langchain_groq import ChatGroq

        api_key = get_secret("GROQ_API_KEY")
        model_name = get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )

    from langchain_deepseek import ChatDeepSeek

    api_key = get_secret("DEEPSEEK_API_KEY")
    model_name = get_secret("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
    return ChatDeepSeek(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _merge_turn_list(old: list[str] | None, new: list[str] | None) -> list[str]:
    """Accumulate parallel node outputs within a turn, resetting on '__RESET__'."""
    existing = old or []
    incoming = new or []
    if incoming and incoming[0] == "__RESET__":
        return incoming[1:]
    return existing + incoming


# ------------------------------------------------------------------ Pydantic Schemas
class HRClassification(BaseModel):
    category: Literal["leave", "compensation", "policy", "approval_request", "general_hr"] = Field(
        description="Primary HR domain for the employee message."
    )
    requires_action: bool = Field(
        description="True if the employee wants to submit/apply for leave, advance, buyout, or exception; False if purely informational."
    )
    leave_days: int = Field(
        default=0,
        description="Number of leave days requested if mentioned, otherwise 0.",
    )
    amount_inr: int = Field(
        default=0,
        description="Monetary amount in INR if salary advance/loan/allowance amount is requested, otherwise 0.",
    )
    urgency: Literal["normal", "high"] = Field(
        default="normal",
        description="Urgency level of the HR request.",
    )
    reason: str = Field(
        description="Short one-sentence rationale for the routing decision."
    )


class ResponseAudit(BaseModel):
    score: int = Field(description="Quality & policy accuracy score from 1 to 10.")
    critique: str = Field(description="One concise sentence explaining what to improve, or 'Clear and policy-accurate.'")


# ------------------------------------------------------------------ Graph State
class HRState(TypedDict):
    user_query: str
    emp_id: str
    provider: str
    chat_history: Annotated[list[dict[str, str]], operator.add]

    category: str
    segment: str
    requires_action: bool
    leave_days: int
    amount_inr: int
    urgency: str
    routing_reason: str

    parallel_checks: Annotated[list[str], _merge_turn_list]
    trace: Annotated[list[str], _merge_turn_list]

    draft_answer: str
    review_score: int
    review_critique: str
    rewrite_count: int

    needs_human: bool
    escalation_reason: str
    hr_decision: str
    hr_remarks: str
    final_answer: str


# ------------------------------------------------------------------ Graph Nodes
def intake_and_classify(state: HRState) -> dict:
    """Node 1 (AI Routing): Classify intent, extract leave days/INR amount, reset per-turn fields."""
    emp = EMPLOYEE_PROFILES.get(state["emp_id"], next(iter(EMPLOYEE_PROFILES.values())))
    segment = emp["segment"]

    recent_history = state.get("chat_history", [])[-4:]
    history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent_history)

    model = create_chat_model(state.get("provider"), temperature=0.0, max_tokens=250)
    classifier = model.with_structured_output(HRClassification)

    prompt = (
        f"You are the HR intake router for {COMPANY_NAME} (an Indian pharmaceutical company).\n"
        f"Employee segment: {segment} ({emp['role']} at {emp['unit']}).\n"
        f"Recent conversation:\n{history_text or '(new conversation)'}\n\n"
        f"Current message: {state['user_query']}\n\n"
        "Classify the query accurately:\n"
        "- 'general_hr': simple greetings, thanks, or asking what this HR bot can do.\n"
        "- 'leave': PL/CL/SL/Maternity/Paternity/Comp-Off/Notice period leave questions or leave applications.\n"
        "- 'compensation': CTC, Basic, HRA, PF, Gratuity, Field DA/TA, Cleanroom/Night-Shift allowance, Salary Advance.\n"
        "- 'policy': UCPMP 2024, POSH, Notice period/Buyout, Bio-safety, Whistleblower, Attendance.\n"
        "- 'approval_request': explicit request for exception, notice buyout waiver, special advance >25k, or audit-window leave."
    )
    result = classifier.invoke(prompt)

    return {
        "category": result.category,
        "segment": segment,
        "requires_action": result.requires_action,
        "leave_days": max(0, result.leave_days),
        "amount_inr": max(0, result.amount_inr),
        "urgency": result.urgency,
        "routing_reason": result.reason,
        "rewrite_count": 0,
        "review_score": 0,
        "review_critique": "",
        "needs_human": False,
        "escalation_reason": "",
        "hr_decision": "",
        "hr_remarks": "",
        "parallel_checks": ["__RESET__"],
        "trace": [
            "__RESET__",
            f"intake_and_classify -> {result.category} (action={result.requires_action}, days={result.leave_days}, INR={result.amount_inr})",
        ],
    }


def quick_hr_chat(state: HRState) -> dict:
    """Fast-path node for greetings or general capabilities questions."""
    emp = EMPLOYEE_PROFILES.get(state["emp_id"], next(iter(EMPLOYEE_PROFILES.values())))
    model = create_chat_model(state.get("provider"), temperature=0.3, max_tokens=220)
    reply = model.invoke(
        f"You are ArogyaLife Pharma's friendly Indian HR Assistant speaking to {emp['name']} "
        f"({emp['role']}, {emp['unit']}). Respond warmly in 2-3 concise sentences and mention "
        f"you can help with Leaves (PL/CL/SL/Maternity/Comp-Off), Compensation (CTC, PF, Gratuity, "
        f"Field DA, GMP Allowances, Advances), and Policies (UCPMP, POSH, Notice Period).\n\n"
        f"Employee message: {state['user_query']}"
    )
    answer = reply.content.strip()
    return {
        "final_answer": answer,
        "chat_history": [
            {"role": "user", "content": state["user_query"]},
            {"role": "assistant", "content": answer},
        ],
        "trace": ["quick_hr_chat -> responded via fast path"],
    }


def dispatch_checks(state: HRState) -> dict:
    """Fan-out anchor node so the graph visually and logically branches into 3 parallel checks."""
    return {"trace": ["dispatch_checks -> fanning out to 3 parallel verification nodes"]}


def check_policy_kb(state: HRState) -> dict:
    """Parallel Node A: Retrieve relevant Indian Pharma HR policy & statutory clauses."""
    snippets = get_policy_context(state["category"], state["segment"])
    joined = "\n\n".join(snippets)
    return {
        "parallel_checks": [f"[POLICY KB]\n{joined}"],
        "trace": ["check_policy_kb -> retrieved Indian Pharma policy clauses"],
    }


def check_employee_profile(state: HRState) -> dict:
    """Parallel Node B: Fetch live HRIS employee profile, balances, and audit-window flags."""
    summary = format_employee_summary(state["emp_id"])
    return {
        "parallel_checks": [f"[HRIS EMPLOYEE PROFILE]\n{summary}"],
        "trace": [f"check_employee_profile -> loaded HRIS record for {state['emp_id']}"],
    }


def check_compliance_guardrails(state: HRState) -> dict:
    """Parallel Node C: Deterministic Indian Pharma & HRBP compliance rule check."""
    emp = EMPLOYEE_PROFILES.get(state["emp_id"], next(iter(EMPLOYEE_PROFILES.values())))
    reasons: list[str] = []
    q_lower = state["user_query"].lower()

    if state["requires_action"]:
        if state["leave_days"] > AUTO_LEAVE_LIMIT_DAYS:
            reasons.append(
                f"Leave request of {state['leave_days']} days exceeds the {AUTO_LEAVE_LIMIT_DAYS}-day auto-approval cap."
            )
        if state["leave_days"] > 0 and emp["critical_duty_flag"]:
            reasons.append(
                "Employee is under an active USFDA/EU-GMP sterile audit window lock; QA Manager + HRBP sign-off mandatory."
            )
        if state["amount_inr"] > AUTO_ADVANCE_LIMIT_INR:
            reasons.append(
                f"Requested amount Rs {state['amount_inr']:,} exceeds the Rs {AUTO_ADVANCE_LIMIT_INR:,} auto-approval limit."
            )
        if any(kw in q_lower for kw in ("buyout", "waive", "waiver", "exception", "early release")):
            reasons.append("Notice period buyout / policy exception requires HRBP + Manager approval.")
        if state["category"] == "approval_request" and not reasons:
            reasons.append("Explicit exception/approval request flagged by intake classifier.")

    needs_human = len(reasons) > 0
    escalation = " ".join(reasons) if reasons else "Within automated HR self-service policy limits."

    return {
        "needs_human": needs_human,
        "escalation_reason": escalation,
        "parallel_checks": [f"[COMPLIANCE GUARDRAILS]\nEscalation Required: {needs_human}\nDetails: {escalation}"],
        "trace": [f"check_compliance_guardrails -> needs_human={needs_human}"],
    }


def draft_hr_response(state: HRState) -> dict:
    """Fan-In Join Node: Synthesizes HRIS data, policy clauses, and chat history into a draft."""
    attempt = state.get("rewrite_count", 0) + 1
    model = create_chat_model(state.get("provider"), temperature=0.1, max_tokens=450)

    recent_history = state.get("chat_history", [])[-6:]
    history_block = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent_history)
    context_block = "\n\n".join(state.get("parallel_checks", []))

    critique_note = ""
    if state.get("review_critique") and attempt > 1:
        critique_note = (
            f"\n\nIMPORTANT - Your previous draft scored {state['review_score']}/10. "
            f"Reviewer feedback: {state['review_critique']}\nFix that exact issue."
        )

    prompt = (
        f"You are the Senior HR Specialist AI at {COMPANY_NAME} (India).\n"
        "Answer the employee's query accurately using ONLY the verified HRIS profile, "
        "Indian Pharma policy rules, and compliance guardrails below.\n"
        "Include exact numbers (leave balances, Rs amounts, statutory acts like Payment of Gratuity Act / "
        "Maternity Benefit Act / UCPMP 2024 / POSH) where relevant. Keep it structured, clear, and concise (under 180 words).\n"
        "If 'Escalation Required: True', clearly state that you are routing this request to their Manager & HRBP for approval.\n\n"
        f"--- CONVERSATION HISTORY ---\n{history_block or '(first turn)'}\n\n"
        f"--- VERIFIED CONTEXT ---\n{context_block}\n\n"
        f"--- EMPLOYEE QUERY ---\n{state['user_query']}"
        f"{critique_note}"
    )

    reply = model.invoke(prompt)
    return {
        "draft_answer": reply.content.strip(),
        "rewrite_count": attempt,
        "trace": [f"draft_hr_response -> generated draft (attempt {attempt})"],
    }


def review_response(state: HRState) -> dict:
    """Quality Audit Node: Scores the draft response and decides if a rewrite loop is needed."""
    model = create_chat_model(state.get("provider"), temperature=0.0, max_tokens=180)
    auditor = model.with_structured_output(ResponseAudit)

    context_block = "\n\n".join(state.get("parallel_checks", []))
    audit = auditor.invoke(
        "Audit this HR assistant draft against the verified HRIS & policy context.\n"
        "Check: (1) Are all numbers/balances/Rs amounts faithful to context? (2) Is the tone helpful & clear? "
        "(3) If escalation is required, does it avoid promising instant auto-approval?\n\n"
        f"VERIFIED CONTEXT:\n{context_block}\n\n"
        f"EMPLOYEE QUERY: {state['user_query']}\n\n"
        f"DRAFT ANSWER:\n{state['draft_answer']}"
    )

    return {
        "review_score": audit.score,
        "review_critique": audit.critique,
        "trace": [f"review_response -> score {audit.score}/10 ({audit.critique})"],
    }


def policy_gate(state: HRState) -> dict:
    """Deterministic checkpoint gate before auto-completion or human HRBP approval."""
    return {"trace": [f"policy_gate -> routing (needs_human={state['needs_human']})"]}


def hr_human_approval(state: HRState) -> dict:
    """Human-in-the-Loop Node: Pauses execution via interrupt() for Manager/HRBP decision."""
    emp = EMPLOYEE_PROFILES.get(state["emp_id"], next(iter(EMPLOYEE_PROFILES.values())))
    payload = {
        "employee_name": emp["name"],
        "emp_id": emp["emp_id"],
        "unit": emp["unit"],
        "manager": emp["manager"],
        "category": state["category"],
        "leave_days": state["leave_days"],
        "amount_inr": state["amount_inr"],
        "escalation_reason": state["escalation_reason"],
        "draft_answer": state["draft_answer"],
        "user_query": state["user_query"],
    }
    human_response = interrupt(payload)

    if isinstance(human_response, dict):
        decision = str(human_response.get("decision", "reject")).lower()
        remarks = str(human_response.get("remarks", "")).strip()
    else:
        decision = str(human_response).lower()
        remarks = ""

    return {
        "hr_decision": decision,
        "hr_remarks": remarks,
        "trace": [f"hr_human_approval -> HRBP/Manager chose '{decision}'"],
    }


def finalize_auto(state: HRState) -> dict:
    """Terminal node for auto-answered queries and auto-approved self-service requests."""
    answer = state["draft_answer"]
    return {
        "final_answer": answer,
        "chat_history": [
            {"role": "user", "content": state["user_query"]},
            {"role": "assistant", "content": answer},
        ],
        "trace": ["finalize_auto -> completed without human intervention"],
    }


def finalize_approved(state: HRState) -> dict:
    """Terminal node when Manager/HRBP approves the escalated request."""
    remarks_line = f"\n\n**HRBP/Manager Remarks:** {state['hr_remarks']}" if state["hr_remarks"] else ""
    answer = (
        f"**[APPROVED BY HRBP / MANAGER]**\n\n"
        f"{state['draft_answer']}\n\n"
        f"**Approval Status:** Request formally approved and logged in ArogyaLife HRIS.{remarks_line}"
    )
    return {
        "final_answer": answer,
        "chat_history": [
            {"role": "user", "content": state["user_query"]},
            {"role": "assistant", "content": answer},
        ],
        "trace": ["finalize_approved -> HR request approved & recorded"],
    }


def finalize_rejected(state: HRState) -> dict:
    """Terminal node when Manager/HRBP rejects the escalated request."""
    reason_text = state["hr_remarks"] or "Policy / business continuity constraints."
    answer = (
        f"**[DECLINED BY HRBP / MANAGER]**\n\n"
        f"Your request could not be approved at this time.\n"
        f"**Reason:** {reason_text}\n\n"
        f"**Original Assessment:** {state['draft_answer']}"
    )
    return {
        "final_answer": answer,
        "chat_history": [
            {"role": "user", "content": state["user_query"]},
            {"role": "assistant", "content": answer},
        ],
        "trace": ["finalize_rejected -> HR request declined"],
    }


# ------------------------------------------------------------------ Conditional Routers
def route_after_intake(state: HRState) -> str:
    if state["category"] == "general_hr":
        return "quick_hr"
    return "full_workflow"


def check_quality(state: HRState) -> str:
    if state["review_score"] >= PASS_SCORE or state["rewrite_count"] >= MAX_REWRITES:
        return "proceed"
    return "rewrite"


def route_approval(state: HRState) -> str:
    if state["needs_human"]:
        return "ask_hr_human"
    return "auto_finalize"


def route_after_human(state: HRState) -> str:
    if state["hr_decision"] == "approve":
        return "approved"
    return "rejected"


# ------------------------------------------------------------------ Graph Builder
def build_pharma_hr_graph(db_path: str | None = None):
    """Compile the full Indian Pharma HR LangGraph workflow with SqliteSaver checkpointing."""
    if db_path is None:
        db_path = os.path.join(tempfile.gettempdir(), "arogyalife_pharma_hr_checkpoints.sqlite")

    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(HRState)

    builder.add_node("intake_and_classify", intake_and_classify)
    builder.add_node("quick_hr_chat", quick_hr_chat)
    builder.add_node("dispatch_checks", dispatch_checks)
    builder.add_node("check_policy_kb", check_policy_kb)
    builder.add_node("check_employee_profile", check_employee_profile)
    builder.add_node("check_compliance_guardrails", check_compliance_guardrails)
    builder.add_node("draft_hr_response", draft_hr_response)
    builder.add_node("review_response", review_response)
    builder.add_node("policy_gate", policy_gate)
    builder.add_node("hr_human_approval", hr_human_approval)
    builder.add_node("finalize_auto", finalize_auto)
    builder.add_node("finalize_approved", finalize_approved)
    builder.add_node("finalize_rejected", finalize_rejected)

    builder.add_edge(START, "intake_and_classify")
    builder.add_conditional_edges(
        "intake_and_classify",
        route_after_intake,
        {"quick_hr": "quick_hr_chat", "full_workflow": "dispatch_checks"},
    )
    builder.add_edge("quick_hr_chat", END)

    # Parallel fan-out
    builder.add_edge("dispatch_checks", "check_policy_kb")
    builder.add_edge("dispatch_checks", "check_employee_profile")
    builder.add_edge("dispatch_checks", "check_compliance_guardrails")

    # Parallel fan-in
    builder.add_edge("check_policy_kb", "draft_hr_response")
    builder.add_edge("check_employee_profile", "draft_hr_response")
    builder.add_edge("check_compliance_guardrails", "draft_hr_response")

    # Self-review cycle
    builder.add_edge("draft_hr_response", "review_response")
    builder.add_conditional_edges(
        "review_response",
        check_quality,
        {"rewrite": "draft_hr_response", "proceed": "policy_gate"},
    )

    # Human-in-the-loop gate
    builder.add_conditional_edges(
        "policy_gate",
        route_approval,
        {"ask_hr_human": "hr_human_approval", "auto_finalize": "finalize_auto"},
    )
    builder.add_edge("finalize_auto", END)

    builder.add_conditional_edges(
        "hr_human_approval",
        route_after_human,
        {"approved": "finalize_approved", "rejected": "finalize_rejected"},
    )
    builder.add_edge("finalize_approved", END)
    builder.add_edge("finalize_rejected", END)

    return builder.compile(checkpointer=checkpointer)


def save_graph_image(graph, output_path: Path | None = None) -> Path | None:
    """Render the LangGraph workflow to PNG and return its Path if successful."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "pharma_hr_graph.png"
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        output_path.write_bytes(png_bytes)
        return output_path
    except Exception:
        return None


if __name__ == "__main__":
    g = build_pharma_hr_graph()
    img = save_graph_image(g)
    print("Graph compiled successfully. Image:", img if img else "Could not render PNG")
