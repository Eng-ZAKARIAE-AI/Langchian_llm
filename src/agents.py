from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

def setup_agent(model, tools=None, system_prompt="You are a helpful assistant", middleware=None, checkpointer=None, debug=False, response_format=None):
    """
    Helper function to create an agent with standard defaults.
    """
    return create_agent(
        model=model,
        tools=tools or [],
        system_prompt=system_prompt,
        middleware=middleware,
        checkpointer=checkpointer,
        debug=debug,
        response_format=response_format
    )

def get_memory_saver():
    return InMemorySaver()
