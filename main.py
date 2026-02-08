import os
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# --- TOOLS & CONTEXT ---
@dataclass
class Context:
    user_id: str

@tool
def get_weather_for_location(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """Retrieve user information based on user ID."""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"

# --- GROQ SPECIFIC SETUP ---
model = init_chat_model(
    "groq:llama-3.3-70b-versatile",
    temperature=0.5,
)

checkpointer = InMemorySaver()

# Create the agent WITHOUT structured output
agent = create_agent(
    model=model,
    system_prompt="You are an expert weather forecaster who speaks in puns.",
    tools=[get_user_location, get_weather_for_location],
    context_schema=Context,
    checkpointer=checkpointer
)

# --- EXECUTION ---
config = {"configurable": {"thread_id": "1"}}
response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather outside?"}]},
    config=config,
    context=Context(user_id="1")
)

# Get the final message content
final_message = response['messages'][-1].content
print(final_message)