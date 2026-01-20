import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful restaurant assistant."),
    MessagesPlaceholder(variable_name="chat_history"), # Memory Slot
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

# Helper function to print nicely
def chat_turn(label, user_input, history_list):
    print(f"\n[{label}] User: {user_input}")
    response = chain.invoke({"input": user_input, "chat_history": history_list})
    print(f"[{label}] AI:   {response}")

    history_list.append(HumanMessage(content=user_input))
    history_list.append(AIMessage(content=response))

# ==========================================
# TEST 1: Conversational Assistant (With Memory)
# ==========================================
print("\n=== TEST 1: NORMAL MEMORY ===")
memory_buffer = [] # This list is our "Brain"

# Turn 1: Establish Context
chat_turn("Memory", "Hi, I am a strict Vegan.", memory_buffer)

# Turn 2: Verify Memory (It should suggest vegan food)
chat_turn("Memory", "Recommend a main dish for me.", memory_buffer)


# ==========================================
# TEST 2: Remove Memory (Statelessness)
# ==========================================
print("\n=== TEST 2: MEMORY REMOVED ===")
# We pass an empty list [] every time, simulating a "brain wipe"

# Even though we just talked about being Vegan in Test 1, 
# this new call sends an EMPTY history.
response_stateless = chain.invoke({
    "input": "Recommend a main dish for me.", 
    "chat_history": [] # <--- EMPTY LIST = NO MEMORY
})

print(f"[No Memory] AI: {response_stateless}")
# Expected: It will suggest anything (Chicken, Beef, etc.) because it forgot I'm vegan.


# ==========================================
# TEST 3: Stale Memory (The "Steak" Conflict)
# ==========================================
print("\n=== TEST 3: FIXING STALE MEMORY ===")

# Scenario: We are still using 'memory_buffer' from Test 1.
# It currently contains: [User: I am Vegan, AI: OK, User: Recommend dish, AI: Salad]

# Step A: The Conflict
# The user wants steak, but the AI 'remembers' they are vegan.
# This often causes the AI to say: "I thought you were vegan?" or refuse.
chat_turn("Stale-State", "Actually, I changed my mind. I really want a Ribeye Steak.", memory_buffer)

# Step B: The Fix (Clear Memory)
print("\n... (User realizes the AI is confused/judgmental. Clearing Memory!) ...")
memory_buffer.clear() # <--- THE FIX

# Step C: Fresh Start
# Now that memory is gone, the AI accepts the steak order without 'stale' constraints.
chat_turn("Fresh-State", "I would like a Ribeye Steak, please.", memory_buffer)