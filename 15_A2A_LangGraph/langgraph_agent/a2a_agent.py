"""
LangGraph Agent that communicates with A2A server using A2A protocol.
Integrated with LangSmith for tracing and monitoring.
"""

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Annotated, TypedDict
from uuid import uuid4

import httpx
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import AgentCard, MessageSendParams, SendMessageRequest
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH

# Configure logging first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure LangSmith tracing with timestamp suffix
def setup_langsmith_config():
    """Set up LangSmith configuration with timestamp suffix."""
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    
    # Check if LangSmith API key is available
    langsmith_key = os.getenv("LANGCHAIN_API_KEY")
    if not langsmith_key:
        logger.warning("⚠️  LANGCHAIN_API_KEY not set. LangSmith tracing will be disabled.")
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return "langsmith-disabled"
    
    # Generate project name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_name = f"a2a-langgraph-agent_{timestamp}"
    os.environ["LANGCHAIN_PROJECT"] = project_name
    
    return project_name

# Initialize LangSmith configuration
PROJECT_NAME = setup_langsmith_config()
if PROJECT_NAME != "langsmith-disabled":
    logger.info(f"📊 LangSmith project initialized: {PROJECT_NAME}")
else:
    logger.info("📊 LangSmith tracing disabled (no API key)")


class AgentState(TypedDict):
    """State schema for the A2A agent graph."""
    messages: Annotated[List, add_messages]
    a2a_response: str
    task_id: str
    context_id: str


class A2AAgent:
    """LangGraph agent that communicates with A2A server."""
    
    def __init__(self, base_url: str = "http://localhost:10000"):
        self.base_url = base_url
        self.httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
        self.agent_card = None
        self.a2a_client = None
        self.memory = MemorySaver()
        self.graph = self._build_graph()
        
    async def _initialize_a2a_client(self):
        """Initialize A2A client by fetching agent card."""
        if self.a2a_client is not None:
            return
            
        try:
            # Initialize A2ACardResolver
            resolver = A2ACardResolver(
                httpx_client=self.httpx_client,
                base_url=self.base_url,
            )
            
            # Fetch public agent card
            logger.info(f"Fetching agent card from: {self.base_url}{AGENT_CARD_WELL_KNOWN_PATH}")
            self.agent_card = await resolver.get_agent_card()
            logger.info("Successfully fetched agent card")
            
            # Initialize A2A client
            self.a2a_client = A2AClient(
                httpx_client=self.httpx_client,
                agent_card=self.agent_card
            )
            logger.info("A2A client initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize A2A client: {e}")
            raise RuntimeError(f"Failed to initialize A2A client: {e}")

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph with A2A communication nodes."""
        
        def call_a2a_server(state: AgentState) -> Dict[str, Any]:
            """Call the A2A server with the user query."""
            # Get the latest user message
            messages = state["messages"]
            user_message = messages[-1]
            
            if not isinstance(user_message, HumanMessage):
                raise ValueError("Expected HumanMessage")
            
            # For now, return a simple response to test the graph
            # We'll handle the A2A communication separately
            return {
                "a2a_response": f"Mock response to: {user_message.content}",
                "task_id": "mock-task-id",
                "context_id": "mock-context-id"
            }

        def create_response_message(state: AgentState) -> Dict[str, Any]:
            """Create an AI message from the A2A response."""
            a2a_response = state.get("a2a_response", "No response received")
            ai_message = AIMessage(content=a2a_response)
            return {"messages": [ai_message]}

        # Build the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("call_a2a", call_a2a_server)
        workflow.add_node("create_response", create_response_message)
        
        # Set entry point
        workflow.set_entry_point("call_a2a")
        
        # Add edges
        workflow.add_edge("call_a2a", "create_response")
        workflow.add_edge("create_response", END)
        
        return workflow.compile(checkpointer=self.memory)

    async def process_query(self, query: str, config: Dict[str, Any] = None) -> str:
        """Process a user query through the LangGraph agent."""
        if config is None:
            config = {}
            
        # Initialize A2A client if needed
        await self._initialize_a2a_client()
        
        # Prepare A2A request
        send_message_payload = {
            'message': {
                'role': 'user',
                'parts': [
                    {'kind': 'text', 'text': query}
                ],
                'message_id': uuid4().hex,
            },
        }
        
        # For now, don't reuse task_id to avoid terminal state errors
        # Only use context_id for conversation continuity
        if config.get("context_id"):
            send_message_payload['message']['context_id'] = config["context_id"]
        
        try:
            # Send request to A2A server
            request = SendMessageRequest(
                id=str(uuid4()),
                params=MessageSendParams(**send_message_payload)
            )
            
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
            config["context_id"] = context_id
            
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
            logger.error(f"Error communicating with A2A server: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            return f"Error: {str(e)}"

    async def close(self):
        """Close the HTTP client."""
        if self.httpx_client:
            await self.httpx_client.aclose()


# Convenience function to create and use the agent
async def create_a2a_agent(base_url: str = "http://localhost:10000") -> A2AAgent:
    """Create and initialize an A2A agent."""
    agent = A2AAgent(base_url)
    await agent._initialize_a2a_client()
    return agent
