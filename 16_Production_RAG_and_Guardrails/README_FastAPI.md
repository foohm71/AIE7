# FastAPI Agentic RAG API - Advanced Build Implementation

A production-ready FastAPI application that provides RAG (Retrieval Augmented Generation) queries, Arxiv searches, and web searches using the `simple_agent` from the LangGraph implementation with Redis caching. This implementation includes the complete Advanced Build requirements from `AdvancedBuild.md`.

## 🎯 Advanced Build Features Implemented

✅ **FastAPI API with Agentic RAG**: Built using the `simple_agent` code from the notebook  
✅ **Redis Server Building**: Automated Redis server installation, configuration, and management  
✅ **Persistent Caching**: Redis-based embedding and LLM response caching  
✅ **Postman Collection**: Complete test suite for API endpoints  
✅ **Dockerization**: Multi-instance FastAPI deployment with Docker Compose  
✅ **Nginx Load Balancer**: Round-robin load balancing with configurable instances  
✅ **Separate Startup Scripts**: Local development and Docker deployment modes  
✅ **Production Ready**: Error handling, monitoring, and scalability features

## 🚀 Features

- **Agentic RAG**: Uses the `simple_agent` from LangGraph for intelligent query processing
- **Redis Caching**: Persistent caching for both embeddings and LLM responses
- **Multiple Endpoints**: 
  - `/query` - Full agent processing with tool selection
  - `/rag` - RAG-only queries
  - `/health` - Health check and dependency status
  - `/cache/*` - Cache management and statistics
- **Production Ready**: Error handling, logging, and monitoring capabilities
- **Postman Collection**: Complete test suite included
- **Docker Support**: Multi-instance deployment with Docker Compose
- **Load Balancing**: Nginx round-robin load balancer for scalability
- **Redis Server Management**: Automated Redis installation and configuration

## 📋 Prerequisites

- Python 3.8+
- Docker and Docker Compose (for Docker mode)
- OpenAI API key
- Optional: Tavily API key (for web search), Qdrant (for vector storage)
- Note: Redis server is automatically built and managed by the application

## 🛠️ Installation

1. **Clone the repository** (if not already done):
   ```bash
   git clone <repository-url>
   cd 16_Production_RAG_and_Guardrails
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   ```bash
   cp .env_example .env
   # Edit .env with your actual API keys and configuration
   ```

4. **Redis server is automatically managed**:
   ```bash
   # The application automatically builds and manages Redis server
   # No manual Redis setup required
   ```

5. **Ensure you have the PDF file**:
   ```bash
   # Make sure the PDF file exists at the path specified in .env
   ls -la data/student_loans.pdf
   ```

## 🚀 Running the Application

### 🐳 Docker Mode with Load Balancer (Recommended for Production)

This mode provides the complete Advanced Build implementation with:
- Multiple FastAPI instances (3 instances by default)
- Nginx round-robin load balancer
- Shared Redis cache across all instances
- Automatic Redis server management

```bash
# Start complete system (Redis + FastAPI instances + Nginx load balancer)
python start_agentic_rag_docker.py start

# Stop all services
python start_agentic_rag_docker.py stop

# Restart all services
python start_agentic_rag_docker.py restart

# Check status of all services
python start_agentic_rag_docker.py status

# View logs from all services
python start_agentic_rag_docker.py logs

# Build Docker images only (without starting)
python start_agentic_rag_docker.py build

# Start without rebuilding images
python start_agentic_rag_docker.py start --no-build

# Start and follow logs in real-time
python start_agentic_rag_docker.py start --follow-logs

# Or use Docker Compose directly
docker-compose up -d
docker-compose down
```

**Docker Services Architecture:**
- **Nginx Load Balancer**: `http://localhost:8000` (main entry point)
- **FastAPI Instance 1**: Internal port 8001 (load balanced)
- **FastAPI Instance 2**: Internal port 8002 (load balanced)
- **FastAPI Instance 3**: Internal port 8003 (load balanced)
- **Redis Server**: Internal port 6379 (shared cache)

**Load Balancer Features:**
- Round-robin request distribution
- Rate limiting (10 requests/second per IP)
- Gzip compression
- Security headers
- Health check endpoint (`/nginx-health`)

### 🖥️ Local Development Mode

This mode is for development and testing without Docker:

```bash
# Automated startup (builds Redis server and starts FastAPI)
python start_agentic_rag.py

# Manual Redis server management
python redis_server.py start

# Run FastAPI application
python app.py

# Or using uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

**Local Services:**
- **FastAPI Application**: `http://localhost:8000`
- **Redis Server**: `localhost:6379` (automatically managed)

### Production Mode (Local)

```bash
# Ensure Redis server is running
python redis_server.py start

# Run with production settings
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at `http://localhost:8000`

## 🔧 Configuration

### Adding More FastAPI Instances (Docker Mode)

To add more FastAPI instances for better load distribution:

1. **Edit `docker-compose.yml`**:
   ```yaml
   # Add more agentic_rag services
   agentic_rag_4:
     build: .
     # ... (copy from existing instances)
   ```

2. **Update `nginx.conf`**:
   ```nginx
   upstream fastapi_backend {
       server agentic_rag_1:8000;
       server agentic_rag_2:8000;
       server agentic_rag_3:8000;
       server agentic_rag_4:8000;  # Add new instance
   }
   ```

3. **Restart services**:
   ```bash
   python start_agentic_rag_docker.py restart
   ```

## 📚 API Endpoints

### Health Check
```bash
GET /health
```
Returns the health status of the API and its dependencies.

### Agent Query
```bash
POST /query
Content-Type: application/json

{
  "query": "What is the main purpose of the Direct Loan Program?",
  "use_cache": true,
  "cache_ttl": 3600
}
```
Processes a query using the full agent with tool selection (RAG, web search, academic search).

### RAG Query
```bash
POST /rag
Content-Type: application/json

{
  "query": "What are the eligibility requirements for student loans?",
  "use_cache": true,
  "cache_ttl": 3600
}
```
Processes a query using only the RAG chain.

### Cache Management
```bash
GET /cache/stats          # Get cache statistics
GET /cache/keys           # List cache keys
DELETE /cache/clear       # Clear all cache data
```

## 🧪 Testing

### Using the Test Script

```bash
# Run the automated test suite (for local mode)
python test_fastapi.py
```

### Using Postman

#### Local Development Testing
1. Import the `Agentic_RAG_API.postman_collection.json` file into Postman
2. Set the `base_url` variable to `http://localhost:8000`
3. Run the collection tests

#### Docker Testing with Load Balancer
1. Import the `Agentic_RAG_API.postman_collection.json` file into Postman
2. Set the `base_url` variable to `http://localhost:8000` (Nginx load balancer)
3. Run the collection tests to verify load balancing works correctly
4. Monitor which FastAPI instance handles each request in the logs

### Docker Load Testing

```bash
# Test Nginx load balancer health
curl http://localhost:8000/nginx-health

# Test main API through load balancer
curl http://localhost:8000/health

# Test load balancing (multiple requests will be distributed across instances)
for i in {1..10}; do
  echo "Request $i:"
  curl -X POST http://localhost:8000/query \
    -H "Content-Type: application/json" \
    -d '{"query": "What is the main purpose of the Direct Loan Program?", "use_cache": true}' \
    -s | jq '.metadata.agent_type'
done

# Test shared Redis cache (same query should hit cache across instances)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main purpose of the Direct Loan Program?", "use_cache": true}'

# Check cache statistics
curl http://localhost:8000/cache/stats
```

### Manual Testing with curl

```bash
# Health check
curl http://localhost:8000/health

# Agent query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main purpose of the Direct Loan Program?", "use_cache": true}'

# RAG query
curl -X POST http://localhost:8000/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the eligibility requirements for student loans?", "use_cache": true}'

# Cache stats
curl http://localhost:8000/cache/stats
```

## 🔧 Configuration

### Redis Server Management

The application includes a Redis server manager that can automatically build and manage Redis:

```bash
# Install Redis (if not present)
python redis_server.py install

# Setup Redis configuration
python redis_server.py setup

# Start Redis server
python redis_server.py start

# Stop Redis server
python redis_server.py stop

# Restart Redis server
python redis_server.py restart

# Check Redis server status
python redis_server.py status

# Get Redis server information
python redis_server.py info
```

### Environment Variables

Key configuration options in `.env`:

```bash
# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_PASSWORD=your_redis_password_here

# Redis Server Configuration (for building/managing Redis server)
REDIS_CONFIG_FILE=./redis.conf
REDIS_PID_FILE=./redis.pid
REDIS_LOG_FILE=./redis.log
REDIS_DATA_DIR=./redis_data

# Cache Configuration
CACHE_TTL=3600  # Cache TTL in seconds

# Model Configuration
AGENT_MODEL=gpt-4
AGENT_TEMPERATURE=0.1
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4.1-mini

# PDF File Path
PDF_FILE_PATH=./data/student_loans.pdf

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
```

### Cache Configuration

The application uses Redis for caching with the following prefixes:
- `agent:` - Agent query responses
- `llm:rag:` - RAG query responses
- `embedding:` - Embedding vectors (if implemented)

## 📊 Monitoring and Logging

### Health Check Response

```json
{
  "status": "healthy",
  "redis_connected": true,
  "agent_ready": true,
  "rag_ready": true,
  "timestamp": "2024-01-15T10:30:00"
}
```

### Query Response

```json
{
  "query": "What is the main purpose of the Direct Loan Program?",
  "response": "The main purpose of the Direct Loan Program is...",
  "cache_hit": false,
  "response_time": 2.45,
  "timestamp": "2024-01-15T10:30:00",
  "metadata": {
    "agent_type": "simple_agent",
    "model": "gpt-4",
    "message_count": 3
  }
}
```

## 🔍 Troubleshooting

### Common Issues

1. **Redis Connection Failed**
   - Ensure Redis server is running
   - Check Redis host/port configuration
   - Verify Redis password if configured

2. **Agent Not Initialized**
   - Check if PDF file exists at the specified path
   - Verify OpenAI API key is valid
   - Check for any import errors in the console

3. **Cache Not Working**
   - Verify Redis connection
   - Check cache TTL settings
   - Monitor cache statistics endpoint

4. **Slow Response Times**
   - Check cache hit rates
   - Monitor Redis performance
   - Consider adjusting model parameters

### Debug Mode

Enable debug logging by setting:
```bash
LOG_LEVEL=DEBUG
ENABLE_DEBUG_LOGGING=true
```

## 🚀 Next Steps

After successful testing of the FastAPI application with Redis caching, the next steps are:

1. **Dockerization**: Containerize the application for easy deployment
2. **Load Balancing**: Set up Nginx round-robin load balancer
3. **Scaling**: Configure multiple instances
4. **Monitoring**: Add comprehensive monitoring and alerting
5. **Security**: Implement authentication and rate limiting

## 📝 API Documentation

Once the application is running, you can access the interactive API documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is part of the AIE7 course materials.
