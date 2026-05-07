import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables
load_dotenv(override=True)

# LLM Configurations
basic_model = ChatOpenAI(model="gpt-4o-mini")
advanced_model = ChatOpenAI(model="gpt-4o")

def get_chat_model(model_name="gpt-4o", temperature=0.1, max_tokens=1000, timeout=30):
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout
    )

def get_embeddings_model(model="text-embedding-3-large"):
    return OpenAIEmbeddings(model=model)
