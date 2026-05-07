import time
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse, wrap_tool_call, dynamic_prompt, AgentMiddleware
from langchain_core.messages import ToolMessage
from src.config import basic_model, advanced_model

@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    env = request.runtime.context.get('env','test') 
    if env == 'prod':
        model = advanced_model 
        print("Advanced model selected ...........")
    else:
        model = basic_model
        print("Basic model selected ............")
    return handler(request.override(model=model))

@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request) 
    except Exception as e:
        print('Error handled by middleware')
        return ToolMessage(content=f"Tool error: {str(e)}", tool_call_id=request.tool_call["id"])

@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    user_role = request.runtime.context.get("user_role", "user") 
    base_prompt = "You are a helpful assistant." 
    if user_role == "expert":
        return f"{base_prompt} Provide detailed technical responses."
    elif user_role == "beginner":
        return f"{base_prompt} Explain concepts simply and avoid jargon."
    return base_prompt

class HooksDemo(AgentMiddleware): 
    def __init__(self):
        super().__init__() 
        self.starttime = 0.0
    def before_agent(self, state, runtime): 
        self.starttime = time.time()
        print('Before agent triggered')
    def after_agent(self, state, runtime): 
        print(f"After agent triggered. Duration = {time.time() - self.starttime:.4f}s")
