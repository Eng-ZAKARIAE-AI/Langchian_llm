import time
from typing import TypedDict
from langchain_core.messages import HumanMessage
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import create_retriever_tool
from langchain_community.vectorstores import FAISS

# Local imports
from src.config import basic_model, advanced_model, get_chat_model, get_embeddings_model
from src.utils import print_markdown
from src.agents import setup_agent, get_memory_saver
from src.tools.custom_tools import (
    search_news, get_weather, get_employee_info, 
    web_search, tavily_search_tool, get_python_repl_tool
)
from src.middleware.agent_middleware import (
    dynamic_model_selection, handle_tool_errors, 
    user_role_prompt, HooksDemo
)
from src.schemas import ContactInfo

# --- Sections 1 & 2 ---
def section_1_simple_agent():
    print("\n--- Section 1: Création d'un Simple Agent ---")
    agent = setup_agent(model="openai:gpt-4o")
    
    print("Première requête: My name is Sajida")
    response = agent.invoke(input={'messages':[{'role':'user', 'content':'My name is Sajida'}]}) 
    print_markdown(response['messages'][-1].content)
    
    print("\nDeuxième requête: What is My Name?")
    response = agent.invoke(input={'messages':[{'role':'user', 'content':'What is My Name'}]})
    print_markdown(response['messages'][-1].content)

def section_2_config_controle():
    print("\n--- Section 2: Configuration et contrôle du modèle ---")
    llm = get_chat_model(temperature=0.1)
    agent = setup_agent(model=llm, debug=True)
    response = agent.invoke(input={"messages" : [HumanMessage(content="La ville la plus grande au Maroc")]})
    print_markdown(response['messages'][-1].content)

# --- Section 3 ---
def section_3_dynamic_models():
    print("\n--- Section 3: Utilisation dynamique des modèles ---")
    agent = setup_agent(model=basic_model, middleware=[dynamic_model_selection], debug=True)
    agent.invoke(input={'messages':[HumanMessage(content='Test 1')]}, context={'env':'test'})
    agent.invoke(input={'messages':[HumanMessage(content='Test 1')]}, context={'env':'prod'})

# --- Section 4 ---
def section_4_agent_memory():
    print("\n--- Section 4: Agent Memory ---")
    agent = setup_agent(model="openai:gpt-4o", checkpointer=get_memory_saver())
    
    res = agent.invoke(
        input={'messages':[HumanMessage(content='My Name is Sajida')]}, 
        config={'configurable':{'thread_id':1}}
    )
    print_markdown(res['messages'][-1].content)
    
    res = agent.invoke(
        input={'messages':[HumanMessage(content='What is my name')]},
        config={'configurable':{'thread_id':1}}
    )
    print_markdown(res['messages'][-1].content)

# --- Section 5 ---
def section_5_agent_tools():
    print("\n--- Section 5: Agent Tools ---")
    llm = get_chat_model(temperature=0)
    agent = setup_agent(model=llm, tools=[search_news, get_weather, get_employee_info])
    response = agent.invoke(input={'messages':[HumanMessage(content='What is the weather in Berkane')]})
    print_markdown(response['messages'][-1].content)

def section_5_i_duckduckgo():
    print("\n--- Section 5.i: Tools (DuckDuckGo) ---")
    agent = setup_agent(model="openai:gpt-4o", tools=[web_search]) 
    resp = agent.invoke(input={'messages':[HumanMessage(content='Search for python tutorials')]})
    print_markdown(resp['messages'][-1].content)

def section_5_tavily():
    print("\n--- Section 5: Tavily Search ---")
    agent = setup_agent(model="openai:gpt-4o", tools=[tavily_search_tool])
    resp = agent.invoke(input={'messages':[HumanMessage(content="Quel temps fait-il aujourd'hui à Berkane")]})
    print_markdown(resp['messages'][-1].content)

def section_5_ii_python_repl():
    print("\n--- Section 5.ii: PythonREPL Tool ---")
    repl_tool = get_python_repl_tool()
    agent = setup_agent(
        model="openai:gpt-4o-mini", 
        tools=[repl_tool], 
        system_prompt='generate python code and use the repl tool to execute'
    )
    resp = agent.invoke(input={'messages':[HumanMessage(content="Trie [5,3,8] et [1,9,3] et enregistre dans doc.txt")]})
    print_markdown(resp['messages'][-1].content)

# --- Section 6: Error Handling ---
def section_6_error_handling():
    print("\n--- Section 6: Tools Error handling ---")
    agent = setup_agent(model="openai:gpt-4o", tools=[get_weather], middleware=[handle_tool_errors], debug=True)
    print("Executing agent with error handling...")

# --- Advanced Features ---
def section_advanced_dynamic_prompt():
    print("\n--- Advanced: Dynamic System Prompt ---")
    agent = setup_agent(model="openai:gpt-4o-mini", middleware=[user_role_prompt])
    res = agent.invoke({"messages": [{"role": "user", "content": "Explain machine learning"}]}, context={"user_role": "expert"}) 
    print("Expert role:")
    print_markdown(res['messages'][-1].content)

def section_advanced_structured_output():
    print("\n--- Advanced: Structured Output ---")
    agent = setup_agent(model="openai:gpt-4o-mini", response_format=ToolStrategy(ContactInfo))
    result = agent.invoke({"messages": [{"role": "user", "content": "Extract contact info from: Mhammedi Sajida, s.mhammedi@gmail.com, (212) 123-4567"}]})
    contact = result["structured_response"]
    print(f"Name: {contact.name}, Email: {contact.email}, Phone: {contact.phone}")

def section_advanced_custom_middleware():
    print("\n--- Advanced: Custom Middleware ---")
    agent = setup_agent(model="openai:gpt-4o-mini", middleware=[HooksDemo()]) 
    agent.invoke({'messages':[HumanMessage(content='Tell me how many cities in morocco')]})

def section_advanced_rag_tool():
    print("\n--- Advanced: RAG As Agent Tool ---")
    texts = [
        "Mon nom est Mohamed Amine, je suis étudiant en Informatique et Intelligence Artificielle à l'ENIAD Berkane",
        "Je suis originaire de Rabat, la capitale du Maroc",
        "J'aime la programmation et les systèmes informatiques"
    ]
    embedding_model = get_embeddings_model()
    vector_store = FAISS.from_texts(texts=texts, embedding=embedding_model)
    retrieval_tool = create_retriever_tool(
        retriever=vector_store.as_retriever(search_kwargs={'k':2}), 
        name="kb_search", 
        description="Search information about me"
    )
    agent = setup_agent(model="openai:gpt-4o-mini", system_prompt="Search information about me", tools=[retrieval_tool])
    result = agent.invoke({'messages':[HumanMessage(content="Qui est Mohamed Amine?")]}) 
    print_markdown(result['messages'][-1].content)

if __name__ == "__main__":
    try:
        section_1_simple_agent()
        section_2_config_controle()
        section_3_dynamic_models()
        section_4_agent_memory()
        section_5_agent_tools()
        section_5_i_duckduckgo()
        section_5_tavily()
        section_5_ii_python_repl()
        section_6_error_handling()
        section_advanced_dynamic_prompt()
        section_advanced_structured_output()
        section_advanced_custom_middleware()
        # section_advanced_rag_tool() # Uncomment if you have API key and want to run RAG
    except Exception as e:
        print(f"\nErreur: {e}")
        print("Certaines sections nécessitent une clé API valide dans .env")
