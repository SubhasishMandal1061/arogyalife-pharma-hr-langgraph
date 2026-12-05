"""
01 - Nodes and Edges, with a model inside

A graph is two things and nothing more:

    NODES - the steps. Each one is an ordinary Python function.
    EDGES - the arrows. They say which step runs after which.

A node can be plain Python, or it can call a language model. The graph treats both
the same way. Here two nodes of the four call a model.

Run:  uv run 01_nodes_and_edges.py
"""

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 1 - NODES AND EDGES")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=150)


# The state is what travels between the nodes.
class State(TypedDict):
    message: str
    mood: str
    reply: str


# NODE 1: plain Python. It takes the state and returns only what it changes.
def tidy_up(state):
    print("  [tidy_up]  plain Python")
    return {"message": state["message"].strip()}


# NODE 2: a model call that labels the customer's mood.
def detect_mood(state):
    print("  [mood]     calling the model")
    answer = model.invoke(
        "Does this customer sound angry, worried or calm? "
        "Answer with exactly one word: angry, worried or calm.\n\n" + state["message"]
    )
    mood = answer.content.strip().lower().strip(".")
    if mood not in ("angry", "worried", "calm"):
        mood = "calm"          # fallback if the model says something unexpected
    return {"mood": mood}


# NODE 3: a model call that uses the mood to pick the tone of the reply.
def draft_reply(state):
    print("  [draft]    calling the model")
    answer = model.invoke(
        f"The customer sounds {state['mood']}. Write a one sentence reply that suits "
        "that tone:\n\n" + state["message"]
    )
    return {"reply": answer.content.strip()}


# NODE 4: plain Python again.
def sign_off(state):
    print("  [sign_off] plain Python")
    return {"reply": state["reply"] + " - SecureBank Support"}


# Build the graph: add the nodes, then draw the arrows between them.
builder = StateGraph(State)          # <-- this was the missing line
builder.add_node("tidy_up", tidy_up)
builder.add_node("detect_mood", detect_mood)
builder.add_node("draft_reply", draft_reply)
builder.add_node("sign_off", sign_off)

builder.add_edge(START, "tidy_up")
builder.add_edge("tidy_up", "detect_mood")
builder.add_edge("detect_mood", "draft_reply")
builder.add_edge("draft_reply", "sign_off")
builder.add_edge("sign_off", END)

# compile() turns the description into something you can run.
graph = builder.compile()

show(graph, "The graph you just built", image_name="01_nodes_and_edges.png")

result = graph.invoke({"message": "   My debit card was declined at a shop today.   ",
                       "mood": "", "reply": ""})

print("")
print("Message:", result["message"])
print("Reply  :", result["reply"])
print("------")


print("")
print("Message:", result["message"])
print("Mood   :", result["mood"])
print("Reply  :", result["reply"])