"""
CrewAI Agent for A2A Server Communication

This module implements a CrewAI agent that communicates with an A2A server
using the A2A protocol. It provides the same functionality as the LangGraph
agent but uses the CrewAI framework instead.
"""

import os
import asyncio
import logging
from datetime import datetime
from typing import Dict, Any, Optional

import httpx
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from a2a.client import A2AClient, A2ACardResolver
from a2a.types import SendMessageRequest, MessageSendParams
from uuid import uuid4

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_langsmith_config():
    """Set up LangSmith configuration with timestamp suffix."""
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    langsmith_key = os.getenv("LANGCHAIN_API_KEY")
    if not langsmith_key:
        logger.warning("⚠️  LANGCHAIN_API_KEY not set. LangSmith tracing will be disabled.")
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return "langsmith-disabled"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_name = f"a2a-crewai-agent_{timestamp}"
    os.environ["LANGCHAIN_PROJECT"] = project_name
    return project_name

PROJECT_NAME = setup_langsmith_config()
if PROJECT_NAME != "langsmith-disabled":
    logger.info(f"📊 LangSmith project initialized: {PROJECT_NAME}")
else:
    logger.info("📊 LangSmith tracing disabled (no API key)")

class A2ACrewAIAgent:
    """
    CrewAI Agent that communicates with an A2A server.
    
    This agent uses CrewAI's framework to create a single agent that
    handles communication with the A2A server using the A2A protocol.
    """
    
    def __init__(self, base_url: str = "http://localhost:10000"):
        self.base_url = base_url
        self.httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
        self.agent_card = None
        self.a2a_client = None
        self.crew = None
        self.config = {}
        
    async def _initialize_a2a_client(self):
        """Initialize the A2A client connection."""
        if self.a2a_client is not None:
            return
        
        try:
            resolver = A2ACardResolver(
                httpx_client=self.httpx_client,
                base_url=self.base_url
            )
            self.agent_card = await resolver.get_agent_card()
            self.a2a_client = A2AClient(
                httpx_client=self.httpx_client,
                agent_card=self.agent_card
            )
            logger.info(f"✅ A2A client initialized with agent: {self.agent_card.name}")
        except Exception as e:
            logger.error(f"Failed to initialize A2A client: {e}")
            raise RuntimeError(f"Failed to initialize A2A client: {e}")
    
    def _create_crewai_agent(self) -> Agent:
        """Create the CrewAI agent that will handle A2A communication."""
        return Agent(
            role="A2A Communication Agent",
            goal="Communicate effectively with the A2A server to process user queries and return helpful responses",
            backstory="""You are a specialized agent designed to communicate with A2A (Agent-to-Agent) 
            protocol servers. You understand the A2A protocol and can send queries to external 
            A2A servers, process their responses, and return the results to users. You are 
            particularly skilled at handling educational and financial aid queries.""",
            verbose=True,
            allow_delegation=False,
            tools=[self._create_a2a_tool()]
        )
    
    def _create_a2a_tool(self) -> BaseTool:
        """Create a proper CrewAI tool for A2A communication."""
        agent_instance = self  # Capture the agent instance in closure
        
        class A2ACommunicationTool(BaseTool):
            name: str = "a2a_communication_tool"
            description: str = "Communicates with an A2A server to process queries and get responses"
            
            def _run(self, query: str) -> str:
                """Run the A2A communication tool."""
                try:
                    # Always use the sync version to avoid event loop conflicts
                    return agent_instance._sync_a2a_communication(query)
                except Exception as e:
                    logger.error(f"Error in A2A communication tool: {e}")
                    return f"Error communicating with A2A server: {str(e)}"
        
        return A2ACommunicationTool()
    
    def _sync_a2a_communication(self, query: str) -> str:
        """
        Synchronous version of A2A communication for CrewAI compatibility.
        """
        try:
            # Create a new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(self._async_a2a_communication(query))
            finally:
                loop.close()
        except Exception as e:
            logger.error(f"Error in sync A2A communication: {e}")
            return f"Error communicating with A2A server: {str(e)}"
    
    async def _async_a2a_communication(self, query: str) -> str:
        """Async method to communicate with the A2A server."""
        try:
            # Ensure A2A client is initialized
            await self._initialize_a2a_client()
            
            # Prepare the message request
            send_message_payload = {
                'message': {
                    'role': 'user',
                    'parts': [
                        {'kind': 'text', 'text': query}
                    ],
                    'message_id': uuid4().hex,
                }
            }
            
            # Add context_id if we have one for multi-turn conversations
            if self.config.get("context_id"):
                send_message_payload['message']['context_id'] = self.config["context_id"]
            
            request = SendMessageRequest(
                id=str(uuid4()), 
                params=MessageSendParams(**send_message_payload)
            )
            
            # Send the message to the A2A server
            response = await self.a2a_client.send_message(request)
            
            # Check if response has root
            if not hasattr(response, 'root') or not response.root:
                logger.error("Response missing 'root' attribute")
                return "Error: Invalid response format from A2A server"
            
            # Check if root is an error response
            if hasattr(response.root, 'error') and response.root.error:
                logger.error(f"A2A server error: {response.root.error}")
                return f"A2A Server Error: {response.root.error}"
            
            # Check if root has result (success response)
            if not hasattr(response.root, 'result') or not response.root.result:
                logger.error("Response missing 'result' attribute")
                return "Error: Invalid response format from A2A server"
            
            # Extract response data
            result = response.root.result
            task_id = result.id
            context_id = result.context_id
            
            # Update config for next query (only context_id, not task_id)
            self.config["context_id"] = context_id
            
            # Get the response content from artifacts
            if hasattr(result, 'artifacts') and result.artifacts:
                # Extract content from the first artifact
                artifact = result.artifacts[0]
                if hasattr(artifact, 'parts') and artifact.parts:
                    part = artifact.parts[0]
                    if hasattr(part, 'root') and hasattr(part.root, 'text'):
                        content = part.root.text
                        logger.info(f"Successfully retrieved response from A2A server")
                        return content
            
            # Fallback: check for content in other locations
            if hasattr(result, 'content') and result.content:
                logger.info(f"Successfully retrieved response from A2A server")
                return result.content
            else:
                logger.warning("No content found in A2A server response")
                return "No response content received from A2A server"
                
        except Exception as e:
            logger.error(f"Error in async A2A communication: {e}")
            return f"Error communicating with A2A server: {str(e)}"
    
    def _create_task(self, query: str) -> Task:
        """Create a CrewAI task for processing the user query."""
        return Task(
            description=f"""Process the following user query by communicating with the A2A server:
            
            Query: {query}
            
            Your task is to:
            1. Send the query to the A2A server using the A2A protocol
            2. Process the response from the server
            3. Return the response content to the user
            
            Make sure to handle any errors gracefully and provide clear feedback if something goes wrong.
            """,
            agent=self._create_crewai_agent(),
            expected_output="A clear, helpful response from the A2A server or an appropriate error message"
        )
    
    async def process_query(self, query: str, config: Optional[Dict[str, Any]] = None) -> str:
        """
        Process a user query by communicating directly with the A2A server.
        
        Args:
            query: The user's query string
            config: Optional configuration dictionary for multi-turn conversations
            
        Returns:
            The response from the A2A server or an error message
        """
        try:
            # Update config if provided
            if config:
                self.config.update(config)
            
            # Use direct A2A communication instead of CrewAI for simplicity
            return await self._async_a2a_communication(query)
                
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return f"Error processing query: {str(e)}"
    
    async def cleanup(self):
        """Clean up resources."""
        if self.httpx_client:
            await self.httpx_client.aclose()

async def create_a2a_crewai_agent(base_url: str = "http://localhost:10000") -> A2ACrewAIAgent:
    """
    Factory function to create and initialize an A2A CrewAI agent.
    
    Args:
        base_url: The base URL of the A2A server
        
    Returns:
        An initialized A2ACrewAIAgent instance
    """
    agent = A2ACrewAIAgent(base_url)
    await agent._initialize_a2a_client()
    return agent
