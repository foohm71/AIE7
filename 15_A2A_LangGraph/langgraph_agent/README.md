# LangGraph A2A Agent

A LangGraph agent that communicates with an A2A (Agent-to-Agent) server using the A2A protocol. This agent is integrated with LangSmith for tracing and monitoring.

## 🚀 Features

- **A2A Protocol Compliance**: Communicates with A2A servers using the standard protocol
- **LangGraph Integration**: Built with LangGraph for structured workflows
- **LangSmith Tracing**: Full tracing and monitoring capabilities
- **Multi-turn Conversations**: Supports conversation continuity
- **Interactive Interface**: Command-line interface for easy testing

## 📁 File Structure

```
langgraph_agent/
├── __init__.py              # Package initialization
├── a2a_agent.py            # Main LangGraph agent implementation
├── test_agent.py           # Interactive test script
├── requirements.txt        # Dependencies
├── env_config.py           # Environment configuration helper
└── README.md              # This file
```

## 🛠️ Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables**:
   
   **Option A: Create a .env file**
   ```bash
   # Create .env file in langgraph_agent directory
   cp env_config.py .env
   # Edit .env and add your actual values
   ```
   
   **Option B: Set environment variables directly**
   ```bash
   export LANGCHAIN_API_KEY="your_langsmith_api_key"
   export LANGCHAIN_PROJECT="a2a-langgraph-agent"
   ```
   
   **Required variables:**
   - `LANGCHAIN_API_KEY`: Your LangSmith API key (get from https://smith.langchain.com/)
   
   **Optional variables (have defaults):**
   - `LANGCHAIN_PROJECT`: Project name for LangSmith (auto-generated with timestamp)
   - `LANGCHAIN_TRACING_V2`: Enable tracing (default: true)
   - `A2A_SERVER_URL`: A2A server URL (default: http://localhost:10000)
   - `LOG_LEVEL`: Logging level (default: INFO)
   
   **Note:** The main A2A server (in the parent directory) needs its own .env file with `OPENAI_API_KEY` and `TAVILY_API_KEY` for the actual AI processing.

## 🎯 Usage

### Prerequisites

Make sure the A2A server is running. You can start it with:
```bash
# From the main project directory
uv run python -m app
```

### Running the Agent

1. **Basic usage** (connects to localhost:10000):
   ```bash
   python test_agent.py
   ```

2. **Custom server URL**:
   ```bash
   python test_agent.py http://your-server:port
   ```

### Interactive Commands

Once running, you can use these commands:

- **Ask questions**: Type any question and press Enter
- **`help`**: Show help information
- **`status`**: Check agent connection status
- **`quit`**: Exit the application

### Example Queries

```
> What are the latest developments in artificial intelligence?
> Find recent papers on transformer architectures
> Search for information about machine learning
> What do the policy documents say about student loans?
```

## 🔧 Architecture

### A2AAgent Class

The main agent class that:
- Initializes A2A client connection
- Builds LangGraph workflow
- Handles message processing
- Manages conversation state

### LangGraph Workflow

```
User Query → call_a2a_server → create_response_message → END
```

1. **call_a2a_server**: Sends query to A2A server via protocol
2. **create_response_message**: Creates AI message from A2A response
3. **State Management**: Maintains conversation context and thread IDs

### A2A Protocol Integration

- Fetches agent card from A2A server
- Sends properly formatted messages
- Handles multi-turn conversations
- Extracts responses from A2A protocol format

## 📊 LangSmith Integration

The agent automatically traces all interactions in LangSmith:

- **Project**: `a2a-langgraph-agent`
- **Traces**: All agent interactions and A2A communications
- **Metrics**: Response times, success rates, etc.

To view traces:
1. Set `LANGCHAIN_API_KEY` environment variable
2. Visit [LangSmith](https://smith.langchain.com)
3. Navigate to your project

## 🐛 Troubleshooting

### Common Issues

1. **Connection Failed**:
   - Ensure A2A server is running
   - Check server URL and port
   - Verify network connectivity

2. **Import Errors**:
   - Install all dependencies: `pip install -r requirements.txt`
   - Check Python version (3.12+ recommended)

3. **LangSmith Issues**:
   - Set `LANGCHAIN_API_KEY` environment variable
   - Check API key validity

### Debug Mode

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🔄 Development

### Adding New Features

1. **New Graph Nodes**: Add to `_build_graph()` method in `A2AAgent`
2. **Custom Tools**: Extend the agent with additional capabilities
3. **Protocol Extensions**: Modify A2A communication logic

### Testing

```bash
# Run the interactive test
python test_agent.py

# Test with custom server
python test_agent.py http://localhost:8080
```

## 📝 API Reference

### A2AAgent

```python
agent = A2AAgent(base_url="http://localhost:10000")
response = await agent.process_query("Your question here")
```

### Methods

- `process_query(query: str, config: Dict = None) -> str`: Process a user query
- `close()`: Clean up resources
- `_initialize_a2a_client()`: Initialize A2A connection

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is part of the AIE7 course materials.
