#!/usr/bin/env python3
"""
Main script for testing the LangGraph A2A agent.
Provides an interactive loop for user queries until 'quit' is entered.
"""

import asyncio
import logging
import os
import sys
from typing import Optional

from a2a_agent import A2AAgent, create_a2a_agent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AgentInterface:
    """Interactive interface for the A2A LangGraph agent."""
    
    def __init__(self, base_url: str = "http://localhost:10000"):
        self.base_url = base_url
        self.agent: Optional[A2AAgent] = None
        self.config = {
            "configurable": {
                "thread_id": None  # Will be set on first query
            }
        }
    
    async def initialize(self):
        """Initialize the A2A agent."""
        try:
            logger.info("Initializing A2A LangGraph agent...")
            
            # Test basic connectivity
            if not await self.test_a2a_connection():
                logger.error(f"Cannot connect to A2A server at {self.base_url}")
                logger.error("Please ensure the A2A server is running with: uv run python -m app")
                return False
            
            # Initialize the agent
            self.agent = await create_a2a_agent(self.base_url)
            logger.info("✅ Agent initialized successfully!")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            return False
    
    async def process_query(self, query: str) -> str:
        """Process a user query through the agent."""
        if not self.agent:
            return "❌ Agent not initialized"
        
        try:
            logger.info(f"Processing query: {query[:50]}...")
            response = await self.agent.process_query(query, self.config)
            logger.info("✅ Query processed successfully")
            return response
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return f"❌ Error: {str(e)}"
    
    def display_welcome(self):
        """Display welcome message and instructions."""
        print("\n" + "="*60)
        print("🤖 LangGraph A2A Agent Interface")
        print("="*60)
        print("This agent communicates with the A2A server using the A2A protocol.")
        print("It's integrated with LangSmith for tracing and monitoring.")
        print("\nCommands:")
        print("  - Type your question and press Enter")
        print("  - Type 'quit' to exit")
        print("  - Type 'help' for this message")
        print("  - Type 'status' to check agent status")
        print("="*60)
    
    def display_help(self):
        """Display help information."""
        print("\n📖 Help Information:")
        print("- Ask any question and the agent will communicate with the A2A server")
        print("- The agent supports multi-turn conversations")
        print("- All interactions are traced in LangSmith")
        print("- Example queries:")
        print("  * 'What are the latest developments in AI?'")
        print("  * 'Find recent papers on transformer architectures'")
        print("  * 'Search for information about machine learning'")
        print("\nCommands:")
        print("  quit   - Exit the application")
        print("  help   - Show this help message")
        print("  status - Check agent connection status")
    
    async def check_status(self) -> str:
        """Check the status of the agent connection."""
        if not self.agent:
            return "❌ Agent not initialized"
        
        try:
            # Try a simple test query
            test_response = await self.agent.process_query("test", self.config)
            if test_response and test_response != "❌ Agent not initialized":
                return "✅ Agent is connected and working"
            else:
                return "⚠️  Agent is initialized but not responding properly"
        except Exception as e:
            return f"❌ Agent connection error: {str(e)}"
    
    async def test_a2a_connection(self) -> bool:
        """Test basic A2A server connectivity."""
        try:
            import httpx
            from a2a.client import A2ACardResolver
            
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
                resolver = A2ACardResolver(
                    httpx_client=client,
                    base_url=self.base_url,
                )
                
                try:
                    agent_card = await resolver.get_agent_card()
                    logger.info(f"✅ Connected to A2A server: {agent_card.name}")
                    return True
                except Exception as card_error:
                    logger.error(f"Failed to connect to A2A server: {card_error}")
                    return False
                        
        except Exception as e:
            logger.error(f"A2A server connection test failed: {e}")
            return False
    
    async def run_interactive_loop(self):
        """Run the main interactive loop."""
        self.display_welcome()
        
        while True:
            try:
                # Get user input
                print("\n🤔 Enter your query (or 'quit' to exit):")
                user_input = input("> ").strip()
                
                # Handle commands
                if user_input.lower() == 'quit':
                    print("👋 Goodbye!")
                    break
                elif user_input.lower() == 'help':
                    self.display_help()
                    continue
                elif user_input.lower() == 'status':
                    status = await self.check_status()
                    print(f"📊 Status: {status}")
                    continue
                elif not user_input:
                    print("⚠️  Please enter a query or command")
                    continue
                
                # Process the query
                print("🔄 Processing your query...")
                response = await self.process_query(user_input)
                
                # Display response
                print("\n🤖 Agent Response:")
                print("-" * 40)
                print(response)
                print("-" * 40)
                
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted by user. Goodbye!")
                break
            except Exception as e:
                logger.error(f"Unexpected error in main loop: {e}")
                print(f"❌ Unexpected error: {e}")
    
    async def cleanup(self):
        """Clean up resources."""
        if self.agent:
            await self.agent.close()
            logger.info("Agent resources cleaned up")


async def main():
    """Main function to run the agent interface."""
    # Check if A2A server URL is provided as command line argument
    base_url = "http://localhost:10000"
    if len(sys.argv) > 1:
        base_url = sys.argv[1]
    
    print(f"🎯 Connecting to A2A server at: {base_url}")
    
    # Create and run the interface
    interface = AgentInterface(base_url)
    
    try:
        # Initialize the agent
        if not await interface.initialize():
            print("❌ Failed to initialize agent. Please check:")
            print("   1. Is the A2A server running?")
            print("   2. Is the server URL correct?")
            print("   3. Are all dependencies installed?")
            return
        
        # Run the interactive loop
        await interface.run_interactive_loop()
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"❌ Fatal error: {e}")
    finally:
        await interface.cleanup()


if __name__ == "__main__":
    # Check for required environment variables
    if not os.getenv("LANGCHAIN_API_KEY"):
        print("⚠️  Warning: LANGCHAIN_API_KEY not set. LangSmith tracing will be limited.")
        print("   Set LANGCHAIN_API_KEY for full tracing capabilities.")
    
    # Run the main function
    asyncio.run(main())
