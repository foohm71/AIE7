"""
FastAPI Agentic RAG Application with Redis Caching

This application provides a production-ready API for RAG queries, Arxiv searches, and web searches
using the simple_agent from the LangGraph implementation with Redis caching.
"""

import os
import json
import time
from typing import Dict, Any, Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import redis
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import our custom LLMOps library
from langgraph_agent_lib import (
    ProductionRAGChain,
    create_langgraph_agent,
    setup_llm_cache,
    get_openai_model
)

# Initialize FastAPI app
app = FastAPI(
    title="Agentic RAG API",
    description="Production-ready RAG API with Redis caching and agent integration",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Redis configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")

# Initialize Redis client
redis_client = None

def setup_redis_connection():
    """Setup Redis connection with server management."""
    global redis_client
    
    try:
        # First, try to connect to existing Redis server
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            password=REDIS_PASSWORD,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5
        )
        # Test connection
        redis_client.ping()
        print("✅ Redis connection established")
        return True
    except Exception as e:
        print(f"❌ Redis connection failed: {e}")
        print("🔄 Attempting to start Redis server...")
        
        # Try to start Redis server if connection fails
        try:
            from redis_server import RedisServerManager
            manager = RedisServerManager()
            
            # Check if Redis is installed
            if not manager.check_redis_installed():
                print("📦 Redis not installed. Attempting to install...")
                if manager.install_redis():
                    print("✅ Redis installed successfully")
                else:
                    print("❌ Failed to install Redis. Please install manually.")
                    return False
            
            # Start Redis server
            if manager.start_redis_server():
                time.sleep(2)  # Wait for server to start
                
                # Try connecting again
                redis_client = redis.Redis(
                    host=REDIS_HOST,
                    port=REDIS_PORT,
                    db=REDIS_DB,
                    password=REDIS_PASSWORD,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5
                )
                redis_client.ping()
                print("✅ Redis server started and connection established")
                return True
            else:
                print("❌ Failed to start Redis server")
                return False
                
        except Exception as setup_error:
            print(f"❌ Failed to setup Redis server: {setup_error}")
            return False

# Setup Redis connection
setup_redis_connection()

# Global variables for caching
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))  # 1 hour default
EMBEDDING_CACHE_PREFIX = "embedding:"
LLM_CACHE_PREFIX = "llm:"
AGENT_CACHE_PREFIX = "agent:"

# Initialize RAG chain and agent
rag_chain = None
simple_agent = None

# Pydantic models for API requests/responses
class QueryRequest(BaseModel):
    query: str = Field(..., description="The query to process")
    use_cache: bool = Field(True, description="Whether to use caching")
    cache_ttl: Optional[int] = Field(None, description="Cache TTL in seconds")

class QueryResponse(BaseModel):
    query: str
    response: str
    cache_hit: bool
    response_time: float
    timestamp: datetime
    metadata: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    redis_connected: bool
    agent_ready: bool
    rag_ready: bool
    timestamp: datetime

class CacheStatsResponse(BaseModel):
    total_requests: int
    cache_hits: int
    cache_misses: int
    hit_rate: float
    average_response_time: float

# Cache utilities
def get_cache_key(prefix: str, content: str) -> str:
    """Generate a cache key for content."""
    import hashlib
    content_hash = hashlib.md5(content.encode()).hexdigest()
    return f"{prefix}{content_hash}"

def get_from_cache(cache_key: str) -> Optional[Dict[str, Any]]:
    """Get data from Redis cache."""
    if not redis_client:
        return None
    
    try:
        cached_data = redis_client.get(cache_key)
        if cached_data:
            return json.loads(cached_data)
    except Exception as e:
        print(f"Cache read error: {e}")
    return None

def set_in_cache(cache_key: str, data: Dict[str, Any], ttl: int = CACHE_TTL):
    """Set data in Redis cache."""
    if not redis_client:
        return
    
    try:
        redis_client.setex(cache_key, ttl, json.dumps(data))
    except Exception as e:
        print(f"Cache write error: {e}")

# Initialize components
def initialize_components():
    """Initialize RAG chain and agent with Redis caching."""
    global rag_chain, simple_agent
    
    try:
        # Set up LLM cache to use Redis
        if redis_client:
            # For now, we'll use in-memory cache but store results in Redis manually
            # In a more advanced implementation, we'd create a custom Redis cache backend
            setup_llm_cache("memory")
            print("✅ LLM cache configured")
        
        # Initialize RAG chain if PDF file exists
        pdf_path = os.getenv("PDF_FILE_PATH", "./data/The_Direct_Loan_Program.pdf")
        if os.path.exists(pdf_path):
            rag_chain = ProductionRAGChain(
                file_path=pdf_path,
                cache_dir="./cache",
                embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                llm_model=os.getenv("LLM_MODEL", "gpt-4.1-mini")
            )
            print("✅ RAG chain initialized")
        else:
            print(f"⚠️ PDF file not found at {pdf_path}")
        
        # Initialize simple agent
        simple_agent = create_langgraph_agent(
            model_name=os.getenv("AGENT_MODEL", "gpt-4"),
            temperature=float(os.getenv("AGENT_TEMPERATURE", "0.1")),
            rag_chain=rag_chain
        )
        print("✅ Simple agent initialized")
        
    except Exception as e:
        print(f"❌ Error initializing components: {e}")

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    initialize_components()

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check the health of the API and its dependencies."""
    return HealthResponse(
        status="healthy",
        redis_connected=redis_client is not None and redis_client.ping(),
        agent_ready=simple_agent is not None,
        rag_ready=rag_chain is not None,
        timestamp=datetime.now()
    )

# Main query endpoint
@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a query using the simple agent with caching."""
    if not simple_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    start_time = time.time()
    cache_hit = False
    response_data = None
    
    # Check cache if enabled
    if request.use_cache and redis_client:
        cache_key = get_cache_key(AGENT_CACHE_PREFIX, request.query)
        cached_response = get_from_cache(cache_key)
        
        if cached_response:
            cache_hit = True
            response_data = cached_response
            print(f"✅ Cache hit for query: {request.query[:50]}...")
    
    # Process query if not cached
    if not response_data:
        try:
            # Create initial state for the agent
            from langchain_core.messages import HumanMessage
            initial_state = {"messages": [HumanMessage(content=request.query)]}
            
            # Invoke the agent
            result = simple_agent.invoke(initial_state)
            
            # Extract the final response
            final_message = result["messages"][-1]
            response_text = final_message.content if hasattr(final_message, 'content') else str(final_message)
            
            response_data = {
                "query": request.query,
                "response": response_text,
                "cache_hit": False,
                "response_time": time.time() - start_time,
                "timestamp": datetime.now().isoformat(),
                "metadata": {
                    "agent_type": "simple_agent",
                    "model": os.getenv("AGENT_MODEL", "gpt-4"),
                    "message_count": len(result["messages"])
                }
            }
            
            # Cache the response if caching is enabled
            if request.use_cache and redis_client:
                ttl = request.cache_ttl or CACHE_TTL
                cache_key = get_cache_key(AGENT_CACHE_PREFIX, request.query)
                set_in_cache(cache_key, response_data, ttl)
                print(f"💾 Cached response for query: {request.query[:50]}...")
                
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")
    
    # Update response time for cached responses
    if cache_hit:
        response_data["response_time"] = time.time() - start_time
        response_data["cache_hit"] = True
    
    return QueryResponse(**response_data)

# RAG-specific endpoint
@app.post("/rag", response_model=QueryResponse)
async def rag_query(request: QueryRequest):
    """Process a query using only the RAG chain."""
    if not rag_chain:
        raise HTTPException(status_code=503, detail="RAG chain not initialized")
    
    start_time = time.time()
    cache_hit = False
    response_data = None
    
    # Check cache if enabled
    if request.use_cache and redis_client:
        cache_key = get_cache_key(f"{LLM_CACHE_PREFIX}rag:", request.query)
        cached_response = get_from_cache(cache_key)
        
        if cached_response:
            cache_hit = True
            response_data = cached_response
            print(f"✅ RAG cache hit for query: {request.query[:50]}...")
    
    # Process query if not cached
    if not response_data:
        try:
            result = rag_chain.invoke(request.query)
            response_text = result.content if hasattr(result, 'content') else str(result)
            
            response_data = {
                "query": request.query,
                "response": response_text,
                "cache_hit": False,
                "response_time": time.time() - start_time,
                "timestamp": datetime.now().isoformat(),
                "metadata": {
                    "agent_type": "rag_only",
                    "model": os.getenv("LLM_MODEL", "gpt-4.1-mini")
                }
            }
            
            # Cache the response if caching is enabled
            if request.use_cache and redis_client:
                ttl = request.cache_ttl or CACHE_TTL
                cache_key = get_cache_key(f"{LLM_CACHE_PREFIX}rag:", request.query)
                set_in_cache(cache_key, response_data, ttl)
                print(f"💾 Cached RAG response for query: {request.query[:50]}...")
                
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing RAG query: {str(e)}")
    
    # Update response time for cached responses
    if cache_hit:
        response_data["response_time"] = time.time() - start_time
        response_data["cache_hit"] = True
    
    return QueryResponse(**response_data)

# Cache statistics endpoint
@app.get("/cache/stats", response_model=CacheStatsResponse)
async def get_cache_stats():
    """Get cache statistics."""
    if not redis_client:
        raise HTTPException(status_code=503, detail="Redis not available")
    
    try:
        # Get cache statistics from Redis
        # This is a simplified implementation - in production you'd want more detailed metrics
        total_keys = redis_client.dbsize()
        
        # Count keys by prefix
        embedding_keys = len([k for k in redis_client.keys(f"{EMBEDDING_CACHE_PREFIX}*")])
        llm_keys = len([k for k in redis_client.keys(f"{LLM_CACHE_PREFIX}*")])
        agent_keys = len([k for k in redis_client.keys(f"{AGENT_CACHE_PREFIX}*")])
        
        total_requests = embedding_keys + llm_keys + agent_keys
        cache_hits = total_keys  # Simplified - in reality you'd track hits/misses separately
        cache_misses = max(0, total_requests - cache_hits)
        hit_rate = cache_hits / total_requests if total_requests > 0 else 0
        
        return CacheStatsResponse(
            total_requests=total_requests,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            hit_rate=hit_rate,
            average_response_time=0.0  # Would need to track this separately
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting cache stats: {str(e)}")

# Cache management endpoints
@app.delete("/cache/clear")
async def clear_cache():
    """Clear all cache data."""
    if not redis_client:
        raise HTTPException(status_code=503, detail="Redis not available")
    
    try:
        redis_client.flushdb()
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing cache: {str(e)}")

@app.get("/cache/keys")
async def list_cache_keys():
    """List all cache keys."""
    if not redis_client:
        raise HTTPException(status_code=503, detail="Redis not available")
    
    try:
        keys = redis_client.keys("*")
        return {
            "total_keys": len(keys),
            "keys": keys[:100]  # Limit to first 100 keys
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing cache keys: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
