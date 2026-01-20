# agent_v1.py
import os
from dotenv import load_dotenv

# Tools / Agents (v1 style)
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
# LLM (Gemini via Google Generative AI for LangChain)
from langchain_groq import ChatGroq

# Chains utilities
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

load_dotenv()  # expects GOOGLE_API_KEY in your .env

# --- 1) DEFINE THE TOOLS ------------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """Useful for calculating math expressions. Input should be a valid math string like '2 + 2'."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

@tool
def reverse_text(text: str) -> str:
    """Useful for reversing a string of text. Input is a simple string."""
    return text[::-1]


# --- 2) BUILD THE AGENT (The "Thinker") --------------------------------------

def build_agent(tools_allowed, model_name: str = "llama-3.3-70b-versatile"):
    """
    Returns a compiled agent graph (no AgentExecutor in v1).
    Call with agent.invoke({"messages": [{"role":"user","content":"..."}]})
    """
    llm = ChatGroq(model=model_name, temperature=0)

    # In v1, pass a system prompt string via `system_prompt`
    system_prompt = (
        "You are a helpful assistant. "
        "Use the provided tools when needed. "
        "If a request requires a tool you don't have, explain that limitation."
        "If you cannot use any tool for the user's request, respond with: 'No tools available for this purpose."
    )

    # Construct the agent (graph). No explicit prompt template with placeholders is required.
    agent = create_agent(
        model=llm,
        tools=tools_allowed,
        system_prompt=system_prompt,
        # You can also add middleware / response_format here if needed.
    )
    return agent


# Helper to query an agent graph and print the last AI message
def ask_agent(agent, user_text: str):
    """
    Feeds a single user message into the agent graph and prints the assistant reply.
    Returns the raw graph result dict (containing the full message list).
    """
    result = agent.invoke({"messages": [{"role": "user", "content": user_text}]})
    messages = result.get("messages", [])
 # Get the last AI message
    ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
    if ai_msgs:
        final_msg = ai_msgs[-1]
        print("✅ Final Answer:", final_msg.content)
        print("🔍 Tool Calls:", final_msg.tool_calls)  # if any
    else:
        print("⚠️ No assistant message found.")

    return result


# --- 3) BUILD THE CHAIN (The "Robot") ----------------------------------------

def build_chain(model_name: str = "llama-3.3-70b-versatile"):
    """
    A simple, hard-coded two-step chain:
      1) Ask the LLM to reverse text
      2) Ask the LLM to compute the length of that reversed text
    Note: This intentionally uses the LLM for both steps (no tools).
    """
    llm = ChatGroq(model=model_name, temperature=0)

    # Step 1: Force it to Reverse Text
    chain_step_1 = (
        ChatPromptTemplate.from_template("Reverse this text exactly: {input}")
        | llm
        | StrOutputParser()
    )

    # Step 2: Force it to Calculate the length of that reversed text
    chain_step_2 = (
        ChatPromptTemplate.from_template("Provide only the character length of this string: {reversed_text}")
        | llm
        | StrOutputParser()
    )

    # Use RunnableLambda to map step_1 output into the expected input for step_2
    chain = chain_step_1 | RunnableLambda(lambda x: {"reversed_text": x}) | chain_step_2
    return chain


# --- 4) RUN THE EXPERIMENTS ---------------------------------------------------

if __name__ == "__main__":
    print("----- EXPERIMENT 1: THE AGENT (Full Access) -----")
    agent_full = build_agent([calculator, reverse_text])
    ask_agent(agent_full, "Reverse the word 'LangChain' and then tell me what 50 + 20 is.")

    print("\n----- EXPERIMENT 2: RESTRICTED ACCESS -----")
    # Agent with ONLY the calculator tool
    agent_restricted = build_agent([calculator])
    # This should explain limitation (since reverse_text isn't available)
    ask_agent(agent_restricted, "Reverse the word 'LangChain'")

    print("\n----- EXPERIMENT 3: THE CHAIN (Hard-Coded) -----")
    chain = build_chain()
    result = chain.invoke({"input": "LangChain"})
    print(f"Chain Result: {result}")