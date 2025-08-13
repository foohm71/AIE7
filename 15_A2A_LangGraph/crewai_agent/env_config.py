"""
Environment Configuration for CrewAI A2A Agent

This module provides configuration and instructions for environment variables
needed by the CrewAI A2A agent.
"""

import os
from typing import Dict, Optional

def get_env_config() -> Dict[str, Optional[str]]:
    """
    Get the current environment configuration.
    
    Returns:
        Dictionary containing environment variable values
    """
    return {
        "LANGCHAIN_API_KEY": os.getenv("LANGCHAIN_API_KEY"),
        "LANGCHAIN_PROJECT": os.getenv("LANGCHAIN_PROJECT", "auto-generated"),
        "LANGCHAIN_TRACING_V2": os.getenv("LANGCHAIN_TRACING_V2", "true"),
        "A2A_SERVER_URL": os.getenv("A2A_SERVER_URL", "http://localhost:10000"),
        "LOG_LEVEL": os.getenv("LOG_LEVEL", "INFO"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
    }

def check_required_env() -> bool:
    """
    Check if required environment variables are set.
    
    Returns:
        True if all required variables are set, False otherwise
    """
    config = get_env_config()
    
    # Check for OpenAI API key (required for CrewAI)
    if not config["OPENAI_API_KEY"]:
        print("❌ OPENAI_API_KEY is required for CrewAI to function")
        return False
    
    # Check for LangSmith API key (optional but recommended)
    if not config["LANGCHAIN_API_KEY"]:
        print("⚠️  LANGCHAIN_API_KEY not set - LangSmith tracing will be disabled")
    
    return True

def print_env_instructions():
    """Print instructions for setting up environment variables."""
    print("\n" + "="*60)
    print("🔧 Environment Setup Instructions")
    print("="*60)
    print("\nRequired Environment Variables:")
    print("  OPENAI_API_KEY     - Your OpenAI API key (required for CrewAI)")
    print("\nOptional but recommended:")
    print("  LANGCHAIN_API_KEY  - Your LangSmith API key for tracing")
    print("  LANGCHAIN_PROJECT  - Project name for LangSmith (auto-generated)")
    print("  LANGCHAIN_TRACING_V2 - Enable LangSmith tracing (default: true)")
    print("  A2A_SERVER_URL     - URL of the A2A server (default: http://localhost:10000)")
    print("  LOG_LEVEL          - Logging level (default: INFO)")
    print("\nSetup Options:")
    print("  1. Export variables in your shell:")
    print("     export OPENAI_API_KEY='your-openai-key'")
    print("     export LANGCHAIN_API_KEY='your-langsmith-key'")
    print("\n  2. Create a .env file (if not blocked by IDE):")
    print("     OPENAI_API_KEY=your-openai-key")
    print("     LANGCHAIN_API_KEY=your-langsmith-key")
    print("     A2A_SERVER_URL=http://localhost:10000")
    print("\n  3. Set variables in your IDE's environment configuration")
    print("="*60 + "\n")

if __name__ == "__main__":
    print_env_instructions()
    if check_required_env():
        print("✅ Environment configuration looks good!")
    else:
        print("❌ Please set the required environment variables.")
