#!/usr/bin/env python3
"""
Test script for the CrewAI A2A Agent

This script provides an interactive command-line interface for testing
the CrewAI agent that communicates with the A2A server.
"""

import asyncio
import logging
from typing import Dict, Any

from a2a_agent import create_a2a_crewai_agent

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CrewAIAgentInterface:
    """
    Interactive interface for the CrewAI A2A agent.
    
    Provides a command-line interface for users to interact with the
    CrewAI agent that communicates with the A2A server.
    """
    
    def __init__(self, base_url: str = "http://localhost:10000"):
        self.base_url = base_url
        self.agent = None
        self.config = {}
    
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
    
    async def initialize(self):
        """Initialize the CrewAI A2A agent."""
        try:
            logger.info("Initializing CrewAI A2A agent...")
            
            # Test basic connectivity
            if not await self.test_a2a_connection():
                logger.error(f"Cannot connect to A2A server at {self.base_url}")
                logger.error("Please ensure the A2A server is running with: uv run python -m app")
                return False
            
            # Initialize the agent
            self.agent = await create_a2a_crewai_agent(self.base_url)
            logger.info("✅ Agent initialized successfully!")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            return False
    
    async def process_query(self, query: str) -> str:
        """Process a user query through the CrewAI agent."""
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
        """Display welcome message and basic instructions."""
        print("\n" + "="*60)
        print("🤖 CrewAI A2A Agent Interface")
        print("="*60)
        print("This interface allows you to interact with a CrewAI agent")
        print("that communicates with an A2A server using the A2A protocol.")
        print("\nCommands:")
        print("  help     - Show this help message")
        print("  status   - Check agent connection status")
        print("  quit     - Exit the interface")
        print("\nOr simply type your query to get a response from the A2A server.")
        print("="*60 + "\n")
    
    def display_help(self):
        """Display help information."""
        print("\n📖 Help Information:")
        print("-" * 40)
        print("This CrewAI agent communicates with an A2A server to process your queries.")
        print("\nAvailable commands:")
        print("  help     - Show this help message")
        print("  status   - Check if the agent is connected and working")
        print("  quit     - Exit the interface")
        print("\nQuery examples:")
        print("  'What is the maximum Pell Grant amount?'")
        print("  'How do I apply for financial aid?'")
        print("  'What are the eligibility requirements for student loans?'")
        print("\nThe agent will use CrewAI to process your query and communicate")
        print("with the A2A server to get the best possible response.")
        print("-" * 40 + "\n")
    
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
    
    async def run_interactive_loop(self):
        """Run the main interactive loop."""
        self.display_welcome()
        
        while True:
            try:
                user_input = input("> ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == 'quit':
                    print("👋 Goodbye!")
                    break
                
                if user_input.lower() == 'help':
                    self.display_help()
                    continue
                
                if user_input.lower() == 'status':
                    status = await self.check_status()
                    print(f"\n📊 Status: {status}\n")
                    continue
                
                # Process the query
                print("\n🤖 Processing your query...")
                response = await self.process_query(user_input)
                
                print("\n🤖 Agent Response:")
                print("-" * 40)
                print(response)
                print("-" * 40 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                logger.error(f"Unexpected error in interactive loop: {e}")
                print(f"❌ Unexpected error: {str(e)}\n")
    
    async def cleanup(self):
        """Clean up resources."""
        if self.agent:
            await self.agent.cleanup()

async def main():
    """Main function to run the CrewAI agent interface."""
    interface = CrewAIAgentInterface()
    
    try:
        # Initialize the agent
        if not await interface.initialize():
            print("❌ Failed to initialize agent. Exiting.")
            return
        
        # Run the interactive loop
        await interface.run_interactive_loop()
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        print(f"❌ Error: {str(e)}")
    
    finally:
        # Clean up
        await interface.cleanup()

if __name__ == "__main__":
    asyncio.run(main())
