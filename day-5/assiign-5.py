import os
import getpass

# 1. SETUP API KEYS
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google API Key: ")

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain.tools.retriever import create_retriever_tool

# --- THE FIX: NEW IMPORTS ---
from langchain.agents import create_agent  # <--- The new v1.0 replacement
from langgraph.checkpoint.memory import MemorySaver

# 2. INITIALIZE GEMINI & EMBEDDINGS
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# 3. BUILD RAG TOOL (The Guidebook)
print("--- Building Paris Knowledge Base ---")
guide_text = """
OFFICIAL PARIS TRAVEL GUIDE 2026:
1. Visa: US Citizens do not need a visa for stays under 90 days.
2. Best Time to Visit: May, June, September, and October.
3. Louvre Museum: Closed on Tuesdays. Tickets cost 22 Euros.
4. Tipping: Service is included in the bill. Extra tipping is optional.
5. Metro: The best way to get around. A single ticket costs 2.15 Euros.
"""

with open("paris_guide.txt", "w") as f:
    f.write(guide_text)

loader = TextLoader("paris_guide.txt")
docs = loader.load()
splits = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20).split_documents(docs)
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever()

travel_guide_tool = create_retriever_tool(
    retriever,
    "search_paris_guide",
    "Searches the official Paris Travel Guide. Use this for questions about visas, museums, tipping, or transport."
)

# 4. BUILD BUDGET TOOL
@tool
def estimate_trip_cost(days: int, travelers: int, luxury_level: str) -> str:
    """
    Estimates the total cost of the trip.
    Args:
        days: Number of days staying.
        travelers: Number of people.
        luxury_level: 'budget', 'standard', or 'luxury'.
    """
    base_daily_cost = {
        "budget": 100,
        "standard": 250,
        "luxury": 600
    }
    if luxury_level not in base_daily_cost:
        return "Error: Invalid luxury level. Choose budget, standard, or luxury."
    
    daily_rate = base_daily_cost[luxury_level]
    total = daily_rate * days * travelers
    return f"The estimated total cost for {travelers} people for {days} days ({luxury_level}) is ${total}."

tools = [travel_guide_tool, estimate_trip_cost]

# 5. CREATE THE AGENT (The New Way)
memory = MemorySaver()

agent_graph = create_agent(
    model=llm,
    tools=tools,
    checkpointer=memory,
    system_prompt="You are an enthusiastic travel agent named 'Voyager'. Always sound excited!"
)

# 6. RUN THE DEMO
def run_chat(user_input, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\nUser ({thread_id}): {user_input}")
    
    # The usage of .stream() remains exactly the same!
    for event in agent_graph.stream({"messages": [("user", user_input)]}, config, stream_mode="values"):
        message = event["messages"][-1]
        
        if message.type == "ai":
            if message.content:
                print(f"Voyager: {message.content}")
            elif message.tool_calls:
                print(f"Voyager (Thinking): I need to use {message.tool_calls[0]['name']}...")

# TEST RUNS
run_chat("I want to visit the Louvre on a Tuesday. Is that okay?", thread_id="Family_Vacation")
run_chat("We are a family of 4 staying for 7 days on a standard budget. How much will it cost?", thread_id="Family_Vacation")