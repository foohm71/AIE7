"""
Environment Configuration for LangGraph A2A Agent

This file shows what environment variables are needed for the langgraph_agent package.
Copy these to your .env file or set them in your environment.

Required for LangSmith tracing:
- LANGCHAIN_API_KEY: Your LangSmith API key (get from https://smith.langchain.com/)

Optional but recommended:
- LANGCHAIN_PROJECT: Project name for LangSmith (auto-generated with timestamp)
- LANGCHAIN_TRACING_V2: Enable tracing (default: true)
- A2A_SERVER_URL: A2A server URL (default: http://localhost:10000)
- LOG_LEVEL: Logging level (default: INFO)

Note: The main A2A server (in the parent directory) needs its own .env file
with OPENAI_API_KEY and TAVILY_API_KEY for the actual AI processing.
"""

import os
from typing import Optional

def get_env_config() -> dict:
    """Get environment configuration with defaults."""
    return {
        "LANGCHAIN_API_KEY": os.getenv("LANGCHAIN_API_KEY"),
        "LANGCHAIN_PROJECT": os.getenv("LANGCHAIN_PROJECT", "auto-generated"),
        "LANGCHAIN_TRACING_V2": os.getenv("LANGCHAIN_TRACING_V2", "true"),
        "A2A_SERVER_URL": os.getenv("A2A_SERVER_URL", "http://localhost:10000"),
        "LOG_LEVEL": os.getenv("LOG_LEVEL", "INFO"),
    }

def check_required_env() -> bool:
    """Check if required environment variables are set."""
    config = get_env_config()
    
    if not config["LANGCHAIN_API_KEY"]:
        print("⚠️  Warning: LANGCHAIN_API_KEY not set. LangSmith tracing will be limited.")
        print("   Set LANGCHAIN_API_KEY for full tracing capabilities.")
        return False
    
    return True

def print_env_instructions():
    """Print instructions for setting up environment variables."""
    print("🔧 Environment Setup Instructions:")
    print("=" * 50)
    print("1. Create a .env file in the langgraph_agent directory")
    print("2. Add the following variables:")
    print()
    print("   # Required for LangSmith tracing")
    print("   LANGCHAIN_API_KEY=your_langsmith_api_key_here")
    print()
    print("   # Optional (have defaults)")
    print("   LANGCHAIN_PROJECT=auto-generated  # Will be auto-generated with timestamp")
    print("   LANGCHAIN_TRACING_V2=true")
    print("   A2A_SERVER_URL=http://localhost:10000")
    print("   LOG_LEVEL=INFO")
    print()
    print("3. Get your LangSmith API key from: https://smith.langchain.com/")
    print("=" * 50)

if __name__ == "__main__":
    print_env_instructions()
    print()
    print("Current configuration:")
    config = get_env_config()
    for key, value in config.items():
        if key == "LANGCHAIN_API_KEY" and value:
            value = f"{value[:4]}...{value[-4:]}" if len(value) > 8 else "****"
        print(f"  {key}: {value}")
