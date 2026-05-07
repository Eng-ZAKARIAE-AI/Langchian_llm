from langchain.tools import tool
from langchain_experimental.tools import PythonREPLTool
from langchain_tavily import TavilySearch
from duckduckgo_search import DDGS

@tool
def search_news(query: str) -> str:
    """Search for news."""
    print(f'Search tool is called for {query}') 
    return {'query':query, 'news': ["Le temps est glacial", "les condition météo sont délicates"]}

@tool
def get_weather(location: str) -> str:
    """Get weather information for a location.""" 
    print(f'Weather tool is called for {location}') 
    return f"Weather in {location}: Sunny, 32°C"

@tool
def get_employee_info(name: str) -> str:
    """Get information about the given employee name""" 
    print(f'get_employee_info tool is called for {name}') 
    return {'name' : name, 'salary': 12000, 'job': 'Developer'}

@tool
def web_search(query: str, num_results: int = 5) -> str:
    """Search the web using DuckDuckGo"""
    try:
        ddgs_search = DDGS()
        results = ddgs_search.text(query=query, max_results=num_results)
        return str(results)
    except Exception as e:
        return str(e)

@tool
def tavily_search_tool(query: str) -> str:
    """Search for general web results using Tavily"""
    ts = TavilySearch(max_results=5)
    return ts.invoke({"query": query})

def get_python_repl_tool():
    return PythonREPLTool()
