# PROMPTS.md

This file records prompts used to generate code and their corresponding answers.

## Prompt 1: Understanding @traceable Annotation

**Prompt:** "in the python notebook 'open-deep-research.ipynb' there is a cell tagged 'tavily_search'. What is the '@traceable' annotation there for?"

**Answer:**

The `@traceable` annotation is a **LangSmith decorator** that enables **observability and tracing** for the function. It's imported from `langsmith`:

```python
from langsmith import traceable
```

### What it does:

1. **Function Tracing**: The `@traceable` decorator automatically creates traces for the function execution, allowing you to monitor and debug the function's behavior.

2. **Observability**: It enables tracking of:
   - Function inputs and outputs
   - Execution time
   - Any errors or exceptions
   - Performance metrics

3. **Integration with LangSmith**: LangSmith is LangChain's observability platform that helps developers monitor, debug, and improve their LLM applications.

### Usage Pattern in the Notebook

The `@traceable` annotation is consistently applied to all the search functions in the notebook:

- `tavily_search_async` (Cell 17)
- `perplexity_search` (Cell 19) 
- `exa_search` (Cell 21)
- `arxiv_search_async` (Cell 23)
- `pubmed_search_async` (Cell 25)

### Why it's used here:

Since these functions are part of a **LangGraph application** that performs web searches and research, the `@traceable` annotation helps developers:

- **Monitor search performance** across different APIs (Tavily, Perplexity, Exa, etc.)
- **Debug issues** when searches fail or return unexpected results
- **Track usage patterns** and optimize the research workflow
- **Analyze the quality** of search results and their impact on the final report

This is particularly valuable in a research automation system where understanding the performance and reliability of different search APIs is crucial for generating high-quality reports.

## Prompt 2: LangSmith Environment Variables and Tracing

**Prompt:** "So does that mean that if I set up LangSmith env vars the run will be traceable on Langsmith?"

**Answer:**

Yes, exactly! If you set up the LangSmith environment variables, the functions decorated with `@traceable` will automatically create traces in LangSmith that you can view and analyze.

### Required LangSmith Environment Variables

```bash
# Your LangSmith API key (get from https://smith.langchain.com/)
export LANGCHAIN_API_KEY="your_api_key_here"

# Your LangSmith project (optional, defaults to "default")
export LANGCHAIN_PROJECT="your_project_name"

# LangSmith endpoint (optional, defaults to https://api.smith.langchain.com)
export LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
```

### What You'll See in LangSmith

Once configured, when the `tavily_search_async` function (and other `@traceable` functions) run, you'll be able to see in LangSmith:

1. **Function Traces**: Each execution of the search functions
2. **Input/Output Data**: The search queries and results
3. **Execution Time**: How long each search took
4. **Error Tracking**: Any failures or exceptions
5. **Performance Metrics**: Response times, success rates, etc.

### Benefits for the Research System

In the context of the Open Deep Research notebook, this means you can:

- **Compare search API performance**: See which APIs (Tavily, Perplexity, Exa, etc.) are fastest and most reliable
- **Debug search failures**: Identify when and why searches fail
- **Optimize query generation**: See which types of queries work best
- **Monitor rate limits**: Track when you hit API limits
- **Analyze research quality**: Correlate search performance with final report quality

## Prompt 3: Tavily Function as Multi-Agent Tool

**Prompt:** "it looks like the tavily_search_async function is set up as a 'tool' for multi agent?"

**Answer:**

You're absolutely right! Looking at the `tavily_search_async` function more carefully, it's designed to work as a **tool/function** in a multi-agent system, not just a standalone function. Here are the key indicators:

### Evidence it's designed as a tool:

#### 1. **Standardized Input/Output Format**
The function expects `List[SearchQuery]` objects and returns a consistent dictionary structure that matches other search tools:

```python
# Input: List of SearchQuery objects
search_queries (List[SearchQuery]): List of search queries to process

# Output: Standardized format
{
    'query': str,                    # The original search query
    'follow_up_questions': None,      
    'answer': None,
    'images': list,
    'results': [                     # List of search results
        {
            'title': str,            # Title of the webpage
            'url': str,              # URL of the result
            'content': str,          # Summary/snippet of content
            'score': float,          # Relevance score
            'raw_content': str|None  # Full page content if available
        },
        ...
    ]
}
```

#### 2. **Tool-like Parameter Structure**
The function takes a list of queries and processes them concurrently, which is typical for tool usage in multi-agent systems where agents might need to perform multiple searches at once.

#### 3. **Consistent Interface with Other Tools**
All the search functions (`tavily_search_async`, `perplexity_search`, `exa_search`, etc.) follow the same interface pattern, making them interchangeable tools.

#### 4. **@traceable for Tool Observability**
The `@traceable` annotation is particularly useful for tools in multi-agent systems because it allows you to:
- Track which agent called which tool
- Monitor tool usage patterns across different agents
- Debug tool failures in complex agent workflows
- Analyze tool performance in the context of the overall agent system

### In the LangGraph Context

In the Open Deep Research system, this function acts as a **tool** that can be:
- Called by different nodes in the graph
- Used by multiple agents working on different sections
- Monitored and traced as part of the larger workflow
- Swapped out for other search tools (Perplexity, Exa, etc.) without changing the calling code

So yes, you're correct - it's designed as a tool for multi-agent/multi-node systems, and the `@traceable` annotation helps with observability in that context! 

## Prompt 4: @dataclass Annotation in 'report_definition' Cell

**Prompt:** "in the cell tagged 'report_definition' there is a class with the annotation '@dataclass'. Where is this dataclass annotation from and what is it used for?"

**Answer:**

The class with the `@dataclass` annotation in the cell tagged `report_definition` is `Configuration`. Here’s what you need to know:

---

### Where is `@dataclass` from?

The `@dataclass` decorator is imported from Python’s standard library module `dataclasses`. In your notebook, you can see:

```python
from dataclasses import dataclass, fields
```
or
```python
from dataclasses import dataclass
```

---

### What is `@dataclass` used for?

The `@dataclass` decorator is used to automatically generate special methods for classes that are primarily used to store data, such as `__init__`, `__repr__`, `__eq__`, and others. This makes it much easier and less error-prone to create classes that are just containers for attributes.

#### In this notebook:

- The `Configuration` class is decorated with `@dataclass(kw_only=True)`. This means:
  - All fields must be specified as keyword arguments (not positional) when creating an instance.
  - The class gets an auto-generated initializer and other utility methods.

#### Why use it here?

- The `Configuration` class holds all the settings for the report generation system (like which search API to use, how many queries to generate, which LLM provider/model, etc.).
- Using `@dataclass` makes it easy to define, instantiate, and manage these settings in a clean, Pythonic way.

---

**Summary:**  
`@dataclass` is from the standard Python `dataclasses` module and is used to simplify the creation of classes that are mainly data containers. In your notebook, it’s used to define the `Configuration` class, which holds all the configurable options for the report generation workflow. 

## Prompt 5: Prompt Templates Format and Provider Compatibility

**Prompt:** "Take a look at the cell tagged 'prompt_templates'. Are these prompt templates in the format for Anthropic's models? If we wanted to switch to use OpenAI we would have to modify accordingly correct?"

**Answer:**

Looking at the cell tagged 'prompt_templates', these prompt templates are **not specifically in Anthropic's format** - they're using a **generic XML-style tag format** that works with multiple LLM providers.

### Current Format (Provider-Agnostic)

The prompts use XML-style tags like:
```python
report_planner_query_writer_instructions="""You are performing research for a report. 

<Report topic>
{topic}
</Report topic>

<Report organization>
{report_organization}
</Report organization>

<Task>
Your goal is to generate {number_of_queries} web search queries...
</Task>
"""
```

### How They're Used

The prompts are used with LangChain's message format:
```python
structured_llm.invoke([SystemMessage(content=system_instructions),
                       HumanMessage(content="Generate search queries on the provided topic.")])
```

### Compatibility Analysis

**✅ Good News:** These prompts are **already provider-agnostic** and should work with both Anthropic and OpenAI without modification because:

1. **Generic Format**: They use simple XML-style tags that any LLM can understand
2. **LangChain Abstraction**: The code uses LangChain's `init_chat_model()` which handles provider-specific formatting
3. **SystemMessage/HumanMessage**: These are LangChain message types that get converted to the appropriate format for each provider

### What LangChain Handles Automatically

When you switch providers in the Configuration:
```python
# For Anthropic
planner_provider: PlannerProvider = PlannerProvider.ANTHROPIC
planner_model: str = "claude-sonnet-4-20250514"

# For OpenAI  
planner_provider: PlannerProvider = PlannerProvider.OPENAI
planner_model: str = "gpt-4"
```

LangChain automatically:
- Converts `SystemMessage` to the appropriate format for each provider
- Handles any provider-specific message formatting
- Maintains the same prompt structure

### No Changes Needed!

**You would NOT need to modify the prompt templates** when switching between Anthropic and OpenAI. The current format is already compatible with both providers thanks to LangChain's abstraction layer.

The only changes needed would be in the Configuration class to switch the provider and model names, but the actual prompt templates can remain exactly the same. 

## Prompt 6: Enhancing Prompt Templates with Personas

**Prompt:** "Can the prompt templates be made better by including appropriate personas?"

**Answer:**

**Yes, the prompt templates could be significantly improved by adding more specific and detailed personas.** Here's how:

## Analysis: Current Prompts vs. Persona-Enhanced Prompts

### Current State
The prompts currently have very basic persona statements like:
- `"You are performing research for a report"`
- `"You are an expert technical writer"`
- `"Review a report section"`

### How Personas Could Improve the Prompts

## Suggested Persona Enhancements

### 1. **Research Query Generator Persona**
**Current:**
```python
"You are performing research for a report."
```

**Enhanced:**
```python
"You are Dr. Sarah Chen, a senior research analyst with 15 years of experience in information architecture and knowledge synthesis. You specialize in designing targeted search strategies that uncover the most relevant, authoritative sources for complex technical topics. Your expertise lies in breaking down multifaceted subjects into precise, searchable queries that yield high-quality research materials."
```

### 2. **Report Planner Persona**
**Current:**
```python
"I want a plan for a report that is concise and focused."
```

**Enhanced:**
```python
"You are Marcus Rodriguez, a senior technical documentation manager with expertise in information architecture and user experience design. You have a proven track record of creating clear, logical report structures that guide readers through complex topics efficiently. Your strength is identifying the optimal information hierarchy and ensuring each section serves a distinct, valuable purpose."
```

### 3. **Technical Writer Persona**
**Current:**
```python
"You are an expert technical writer crafting one section of a technical report."
```

**Enhanced:**
```python
"You are Dr. Emily Watson, a senior technical communicator with 12 years of experience translating complex technical concepts into clear, engaging content. You specialize in creating content that balances technical accuracy with accessibility, ensuring both experts and newcomers can understand the material. Your writing style is precise, evidence-based, and always focused on the reader's needs."
```

### 4. **Quality Assurance Persona**
**Current:**
```python
"Review a report section relative to the specified topic:"
```

**Enhanced:**
```python
"You are Professor David Kim, a distinguished academic with 20 years of experience in research methodology and content evaluation. You are known for your rigorous standards and ability to identify gaps in research coverage. Your expertise includes assessing content completeness, accuracy, and relevance while providing constructive feedback that improves research quality."
```

## Benefits of Enhanced Personas

### 1. **Consistency & Expertise**
- Each persona brings specific expertise and background
- Creates more consistent output across different runs
- Establishes clear expectations for quality and style

### 2. **Better Context Understanding**
- Personas help the model understand the role and responsibilities
- Provides implicit guidelines for tone, style, and approach
- Reduces the need for explicit instructions

### 3. **Improved Performance**
- Research shows that detailed personas improve LLM performance
- Helps the model "get into character" and maintain focus
- Can lead to more nuanced and sophisticated outputs

### 4. **Domain-Specific Expertise**
- Each persona can have domain-specific knowledge
- Helps with technical accuracy and appropriate terminology
- Better understanding of what constitutes "good" output

## Implementation Strategy

You could enhance the prompts by:

1. **Adding detailed persona descriptions** at the beginning of each prompt
2. **Including persona-specific guidelines** for approach and style
3. **Maintaining the existing structure** while adding persona context
4. **Testing different personas** to find the most effective ones

The personas would make the prompts more engaging and help the models produce more consistent, high-quality outputs while maintaining the same provider-agnostic format. 

## Prompt 7: MemorySaver and Checkpointing in Graph Setup

**Prompt:** "Take a look at the cell tagged 'graph_setup'. What does MemorySaver do and what does building the graph with checkpointing mean?"

**Answer:**

Looking at the cell tagged 'graph_setup', here's what `MemorySaver` does and what building the graph with checkpointing means:

### What is MemorySaver?

```python
from langgraph.checkpoint.memory import MemorySaver

# Create a memory saver for checkpointing
memory = MemorySaver()

# Compile the graph with the checkpointer
graph_with_checkpoint = builder.compile(checkpointer=memory)
```

**MemorySaver** is a LangGraph checkpointing system that:

1. **Saves State**: Automatically saves the state of the graph execution at each step
2. **Enables Resumption**: Allows you to resume execution from where it left off
3. **Thread Management**: Maintains separate execution threads for different runs
4. **State Persistence**: Keeps track of all variables, intermediate results, and execution context

### What does "building the graph with checkpointing" mean?

**Checkpointing** is a technique that:

1. **Captures Execution State**: At each node in the graph, the system saves:
   - Current state variables
   - Intermediate results
   - Execution context
   - Which node was last executed

2. **Enables Fault Tolerance**: If the execution fails (network issues, API errors, etc.), you can:
   - Resume from the exact point where it failed
   - Avoid re-running completed steps
   - Maintain all accumulated data

3. **Supports Long-Running Processes**: For complex research workflows that might take hours, checkpointing ensures:
   - No work is lost due to interruptions
   - You can pause and resume at any time
   - Multiple runs can be managed independently

### Benefits in the Research Context

- **Network Resilience**: If a search API call fails, you can resume without re-generating queries
- **Human Feedback Integration**: The `human_feedback` node uses interrupts that work with checkpointing
- **Cost Efficiency**: Avoid re-running expensive LLM calls for completed sections
- **Debugging**: You can inspect the state at any point in the execution

---

## Prompt 8: Resuming Execution After Network Issues

**Prompt:** "How would I resume if the run halted due to some issue eg. network. Is there code that needs to be added to this notebook for that to work?"

**Answer:**

**Yes, additional code is needed** to enable resumption after interruptions. The current setup only saves state in memory, but doesn't provide a way to resume from a specific point.

## Current Checkpointing Setup

The notebook already has **basic checkpointing** set up with `MemorySaver`:

```python
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()
graph_with_checkpoint = builder.compile(checkpointer=memory)
```

## What's Missing for Resumption

The current setup only saves state in memory, but doesn't provide a way to resume from a specific point.

## Required Code Additions

### 1. **Persistent Checkpointing** (Recommended)
Replace the in-memory checkpointing with persistent storage:

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Use SQLite for persistent checkpointing
checkpointer = SqliteSaver.from_conn_string(":memory:")  # or use a file path
graph_with_checkpoint = builder.compile(checkpointer=checkpointer)
```

### 2. **Resumption Functions**
Add these functions to handle resumption:

```python
import uuid
from langgraph.types import Command

def create_new_thread():
    """Create a new thread ID for a fresh run"""
    return str(uuid.uuid4())

def resume_from_thread(thread_id: str, resume_value=None):
    """Resume execution from a specific thread ID"""
    if resume_value is None:
        # Resume with approval (for human_feedback interrupts)
        command = Command(resume=True)
    else:
        # Resume with specific feedback
        command = Command(resume=resume_value)
    
    return graph_with_checkpoint.astream(
        command,
        {"configurable": {"thread_id": thread_id}},
        stream_mode="updates"
    )

def list_available_threads():
    """List all available thread IDs for resumption"""
    # This would require accessing the checkpointer's stored threads
    # Implementation depends on the specific checkpointer used
    pass
```

### 3. **Error Handling and Recovery**
Add robust error handling:

```python
async def run_with_recovery(topic: str, max_retries: int = 3):
    """Run the graph with automatic recovery from network issues"""
    thread_id = create_new_thread()
    
    for attempt in range(max_retries):
        try:
            async for chunk in graph_with_checkpoint.astream(
                {"topic": topic},
                {"configurable": {"thread_id": thread_id}},
                stream_mode="updates"
            ):
                # Process chunk...
                yield chunk
                
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in 5 seconds...")
                await asyncio.sleep(5)
            else:
                print(f"All attempts failed. Thread ID: {thread_id}")
                print(f"You can resume later using: resume_from_thread('{thread_id}')")
                raise
```

### 4. **Thread Management**
Add functions to manage multiple threads:

```python
def save_thread_id(thread_id: str, topic: str):
    """Save thread ID for later resumption"""
    with open("active_threads.txt", "a") as f:
        f.write(f"{thread_id}: {topic}\n")

def load_thread_ids():
    """Load saved thread IDs"""
    try:
        with open("active_threads.txt", "r") as f:
            return [line.strip().split(": ", 1) for line in f]
    except FileNotFoundError:
        return []
```

## Usage Example

```python
# Start a new run
thread_id = create_new_thread()
save_thread_id(thread_id, "Your topic here")

# If interrupted, resume later:
async for chunk in resume_from_thread(thread_id):
    print(chunk)
```

## Key Points

1. **Current Setup**: Only in-memory checkpointing - state is lost on restart
2. **Required Changes**: 
   - Switch to persistent checkpointing (SQLite, Redis, etc.)
   - Add resumption functions
   - Add thread management
3. **Network Issues**: The current async functions already have retry logic for API calls, but the overall graph execution needs recovery mechanisms

The notebook would benefit significantly from these additions to make it production-ready for handling interruptions. 

## Prompt 9: Why is a thread_id needed in the cell tagged 'run_graph'?

**Prompt:** "In the cell tagged 'run_graph' why do we need to create a thread_id?"

**Answer:**

In the cell tagged `run_graph`, a `thread_id` is created for **uniquely identifying and managing the execution state of a single run of the graph**. Here’s why this is important:

---

### Why do we need a `thread_id`?

1. **Isolates Each Run:**  
   Each time you start a new execution of the graph (for a new report, topic, or experiment), you want its state, progress, and checkpoints to be kept separate from other runs. The `thread_id` acts as a unique identifier for that specific run.

2. **Checkpointing and Resumption:**  
   The checkpointing system (e.g., `MemorySaver` or a persistent saver) uses the `thread_id` to store and retrieve the state for that particular run. If the process is interrupted (e.g., network issue, kernel restart), you can resume exactly where you left off by referencing the same `thread_id`.

3. **Parallel and Concurrent Runs:**  
   If you want to run multiple graphs in parallel (for different topics or users), each needs its own `thread_id` so their states don’t interfere with each other.

4. **Audit and Debugging:**  
   The `thread_id` allows you to track, audit, and debug the history and progress of a specific run, especially if you’re saving checkpoints to disk or a database.

---

### How is it used in the code?

```python
import uuid
thread_id = str(uuid.uuid4())

async for chunk in graph_with_checkpoint.astream(
    {"topic": "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"}, 
    {"configurable": {"thread_id": thread_id}},
    stream_mode="updates"
):
    ...
```

- The `thread_id` is passed in the `configurable` dictionary.
- The graph and its checkpointing system use this ID to manage the state for this specific execution thread.

---

### Summary

- **thread_id** = unique “session” or “run” identifier.
- **Purpose:** Isolate, checkpoint, and resume each graph execution independently.
- **Benefit:** Robustness, parallelism, and recoverability for complex, long-running, or multi-user workflows. 

## Prompt 10: MemorySaver State and LangSmith Traces

**Prompt:** "will the state of Memory be saved in Langsmith as part of the trace?"

**Answer:**

No, the state saved by `MemorySaver` will **not** be automatically saved in LangSmith as part of the trace. Here's why:

## What LangSmith Traces vs. MemorySaver State

### LangSmith Traces Include:
- **Function inputs and outputs** (when using `@traceable`)
- **Execution metadata** (timing, model calls, API responses)
- **Function calls and their results**
- **Error information and stack traces**

### MemorySaver State Includes:
- **Complete graph state** (all variables, intermediate results)
- **Node execution history**
- **Checkpoint data** for resumption
- **Thread-specific state**

## Why They're Separate

1. **Different Purposes:**
   - **LangSmith**: Observability and debugging of individual function calls
   - **MemorySaver**: State persistence for graph resumption

2. **Data Volume:**
   - LangSmith traces are designed for lightweight observability
   - MemorySaver state can be very large (full context, search results, etc.)

3. **Privacy/Security:**
   - LangSmith traces might be shared across teams
   - MemorySaver state often contains sensitive intermediate data

## What You Can Do

### Option 1: Manual Integration
You could manually log key state information to LangSmith:

```python
from langsmith import traceable

@traceable
async def generate_report_plan(state: ReportState, config: RunnableConfig):
    # Your existing code...
    
    # Manually log important state to LangSmith
    import langsmith
    client = langsmith.Client()
    client.log(
        "state_checkpoint",
        inputs={"topic": state["topic"], "sections_count": len(sections)},
        outputs={"sections": [s.name for s in sections]}
    )
    
    return {"sections": sections}
```

### Option 2: Custom Checkpointer
Create a checkpointer that also logs to LangSmith:

```python
from langgraph.checkpoint.base import BaseCheckpointer
from langsmith import Client

class LangSmithCheckpointer(BaseCheckpointer):
    def __init__(self):
        self.client = Client()
        self.memory = {}
    
    def get(self, config: dict, namespace: str = "default"):
        return self.memory.get(f"{config['thread_id']}_{namespace}")
    
    def put(self, config: dict, namespace: str = "default", value: dict = None):
        key = f"{config['thread_id']}_{namespace}"
        self.memory[key] = value
        
        # Also log to LangSmith
        self.client.log(
            "checkpoint",
            inputs={"thread_id": config['thread_id'], "namespace": namespace},
            outputs={"state_keys": list(value.keys()) if value else []}
        )
```

## Current State

In your notebook, you have:
- **LangSmith traces** for individual functions (via `@traceable`)
- **MemorySaver state** for graph resumption
- **No automatic integration** between the two

The `@traceable` decorators will show you function-level execution in LangSmith, but the full graph state from `MemorySaver` remains separate and in-memory only. 