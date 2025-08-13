# CrewAI A2A Agent

A CrewAI-based agent that communicates with A2A (Agent-to-Agent) protocol servers. This agent provides the same functionality as the LangGraph agent but uses the CrewAI framework instead.

## 🚀 Features

- **CrewAI Framework**: Built using CrewAI for agent orchestration and task management
- **A2A Protocol Support**: Communicates with A2A servers using the A2A protocol
- **LangSmith Integration**: Built-in tracing and monitoring support
- **Multi-turn Conversations**: Supports conversation continuity with context management
- **Interactive Interface**: Command-line interface for easy testing and interaction
- **Error Handling**: Robust error handling and graceful degradation
- **Clean Logging**: Professional logging with essential information only

## 📁 File Structure

```
crewai_agent/
├── __init__.py           # Package initialization
├── a2a_agent.py         # Main CrewAI agent implementation
├── test_agent.py        # Interactive test script
├── requirements.txt     # Python dependencies
├── env_config.py        # Environment configuration helper
└── README.md           # This file
```

## 🛠️ Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set Environment Variables**:
   ```bash
   # Required
   export OPENAI_API_KEY="your-openai-api-key"
   
   # Optional but recommended
   export LANGCHAIN_API_KEY="your-langsmith-api-key"
   export A2A_SERVER_URL="http://localhost:10000"
   ```

   Or run the environment helper:
   ```bash
   python env_config.py
   ```

## 🚀 Usage

### Quick Start

1. **Start the A2A Server** (in another terminal):
   ```bash
   cd ..  # Go to main project directory
   uv run python -m app
   ```

2. **Run the CrewAI Agent**:
   ```bash
   python test_agent.py
   ```

### Interactive Commands

Once the agent is running, you can use these commands:

- `help` - Show help information
- `status` - Check agent connection status
- `quit` - Exit the interface
- Any other text - Send as a query to the A2A server

### Example Queries

```
> What is the maximum Pell Grant amount for 2024-2025?
> How do I apply for financial aid?
> What are the eligibility requirements for student loans?
> What documents do I need for verification?
```

## 🏗️ Architecture

### Core Components

1. **A2ACrewAIAgent**: Main agent class that handles A2A communication
2. **CrewAI Integration**: Uses CrewAI's Agent, Task, and Crew classes
3. **A2A Client**: Manages communication with the A2A server
4. **Tool Integration**: Custom tool for A2A protocol communication

### Workflow

```
User Query → CrewAI Agent → A2A Communication Tool → A2A Server → Response → User
```

### Key Features

- **Single Agent Design**: Uses one CrewAI agent with a custom tool
- **Async/Sync Bridge**: Handles async A2A communication in CrewAI's sync environment
- **Context Management**: Maintains conversation context for multi-turn interactions
- **Error Recovery**: Graceful handling of connection and protocol errors

## 🔧 Configuration

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | - | OpenAI API key for CrewAI |
| `LANGCHAIN_API_KEY` | ❌ No | - | LangSmith API key for tracing |
| `LANGCHAIN_PROJECT` | ❌ No | auto-generated | LangSmith project name |
| `LANGCHAIN_TRACING_V2` | ❌ No | true | Enable LangSmith tracing |
| `A2A_SERVER_URL` | ❌ No | http://localhost:10000 | A2A server URL |
| `LOG_LEVEL` | ❌ No | INFO | Logging level |

### Agent Configuration

The agent can be configured with:

```python
from a2a_agent import create_a2a_crewai_agent

# Create agent with custom server URL
agent = await create_a2a_crewai_agent("http://your-a2a-server:10000")

# Process queries
response = await agent.process_query("Your query here")
```

## 🔍 Troubleshooting

### Common Issues

1. **"Cannot connect to A2A server"**
   - Ensure the A2A server is running: `uv run python -m app`
   - Check the server URL in environment variables
   - Verify network connectivity

2. **"OPENAI_API_KEY is required"**
   - Set your OpenAI API key: `export OPENAI_API_KEY="your-key"`
   - CrewAI requires OpenAI for agent functionality

3. **"LangSmith authentication failed"**
   - Set your LangSmith API key: `export LANGCHAIN_API_KEY="your-key"`
   - Or disable tracing by setting `LANGCHAIN_TRACING_V2=false`

4. **"Task is in terminal state"**
   - This is normal behavior - the agent handles this automatically
   - Each query creates a new task while maintaining conversation context

### Debug Mode

Enable debug logging:

```bash
export LOG_LEVEL=DEBUG
python test_agent.py
```

## 🔄 Comparison with LangGraph Agent

| Feature | LangGraph Agent | CrewAI Agent |
|---------|----------------|--------------|
| Framework | LangGraph | CrewAI |
| Architecture | State-based workflow | Agent-Task-Crew |
| Async Handling | Direct async support | Sync wrapper around async |
| Complexity | More complex state management | Simpler agent design |
| Flexibility | High (custom nodes) | High (custom tools) |
| Learning Curve | Steeper | Gentler |

## 📊 LangSmith Integration

The agent automatically integrates with LangSmith for tracing:

- **Project Naming**: Auto-generates project names with timestamps
- **Trace Visibility**: All agent interactions are traced
- **Performance Monitoring**: Track response times and success rates
- **Error Tracking**: Monitor and debug failures

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is part of the A2A LangGraph project and follows the same licensing terms.

## 🆘 Support

For issues and questions:

1. Check the troubleshooting section above
2. Review the logs for error details
3. Ensure all dependencies are installed
4. Verify environment variables are set correctly

---

**Note**: This CrewAI agent provides the same functionality as the LangGraph agent but uses a different framework. Choose based on your preference for agent orchestration patterns.
