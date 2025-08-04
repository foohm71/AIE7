# PROMPTS.md

This file logs all prompts and answers from our conversation about the OpenAI Agents SDK project.

## Conversation Log

### Prompt 1
**User:** Please log all prompts and answers in PROMPTS.md

**Response:** I'll help you log all prompts and answers in a PROMPTS.md file. First, let me examine the current workspace structure and then create the PROMPTS.md file to track our conversation.

**Actions Taken:**
- Examined the current workspace structure
- Created PROMPTS.md file to track all prompts and responses
- Logged this initial interaction

**Files Created/Modified:**
- Created `PROMPTS.md` in the root directory

---

### Prompt 2
**User:** In the python notebook OpenAI_Agents_SDK there is a cell tagged 'nest_asyncio'. Can you explain why this is needed?

**Response:** I examined the notebook and found the cell tagged 'nest_asyncio' which contains:

```python
import nest_asyncio
nest_asyncio.apply()
```

**Why nest_asyncio is needed:**

The `nest_asyncio` library is required in Jupyter notebooks when working with asyncio-based code because:

1. **Jupyter's Event Loop Conflict**: Jupyter notebooks already run their own asyncio event loop to handle cell execution and IPython's interactive features. When you try to run asyncio code directly in a notebook, it conflicts with this existing event loop.

2. **Nested Event Loops**: The notebook's event loop is already running, so when you try to start another event loop (like with `asyncio.run()`), it fails because you can't have nested event loops in the same thread.

3. **nest_asyncio.apply()**: This function patches the asyncio module to allow nested event loops, which is exactly what's needed in Jupyter environments.

**In this specific notebook context:**
- The notebook uses `asyncio.run(main())` in the final cell to execute the async research workflow
- The `ResearchManager` class uses `asyncio.create_task()` and `asyncio.as_completed()` for concurrent web searches
- Without `nest_asyncio.apply()`, these async operations would fail in the Jupyter environment

**Alternative solutions:**
- Run the code outside of Jupyter (in a regular Python script)
- Use `await` directly in async functions instead of `asyncio.run()`
- Use IPython's `%autoawait` magic command

**Actions Taken:**
- Examined the notebook structure and identified the nest_asyncio cell
- Analyzed the async code usage throughout the notebook
- Explained the technical reason for the dependency

---

### Prompt 3
**User:** The context is the Agent SDK as used in the same notebook. The question is this: Why is it important to provide a structured response template? (As in: Why are structured outputs helpful/preferred in Agentic workflows?). My hunch is that it is so that the Agent has the right context as to the information that is passed between them and is able to better reason. Since Agents are at their core LLMs and LLMs perform better with clearer and sufficient context - structured response template helps achieve that

**Response:** Your hunch is absolutely correct! Structured response templates are crucial in Agentic workflows for exactly the reasons you've identified. Let me explain why this is so important in the context of the OpenAI Agents SDK notebook:

**Why Structured Outputs Are Essential in Agentic Workflows:**

1. **Clear Context for Inter-Agent Communication**: 
   - In the notebook, we see three agents working together: `PlannerAgent` → `SearchAgent` → `WriterAgent`
   - Each agent needs to understand exactly what data structure it's receiving from the previous agent
   - Structured outputs eliminate ambiguity about data format and content

2. **LLMs Perform Better with Clear Context**:
   - Your insight about LLMs needing clearer context is spot-on
   - When an agent receives structured data (like `WebSearchPlan` with `searches: list[WebSearchItem]`), it knows exactly what fields are available
   - This reduces hallucination and improves reasoning quality

3. **Type Safety and Validation**:
   - The notebook uses Pydantic `BaseModel` classes for structured outputs:
     ```python
     class WebSearchItem(BaseModel):
         reason: str
         query: str
     
     class WebSearchPlan(BaseModel):
         searches: list[WebSearchItem]
     ```
   - This ensures data integrity between agents

4. **Predictable Data Flow**:
   - The `PlannerAgent` outputs `WebSearchPlan` → `SearchAgent` processes each `WebSearchItem` → `WriterAgent` receives structured search results
   - Each agent knows exactly what to expect, reducing errors and improving reliability

5. **Better Reasoning and Decision Making**:
   - When an agent receives structured data, it can make more informed decisions
   - For example, the `WriterAgent` knows it will receive a list of search summaries and can plan its report structure accordingly
   - The `SearchAgent` knows each search item has both a `query` and `reason`, allowing it to provide more targeted summaries

**Real Examples from the Notebook:**

- **PlannerAgent**: Outputs `WebSearchPlan` with structured search items, each containing a `reason` and `query`
- **SearchAgent**: Processes these structured items and produces consistent summaries
- **WriterAgent**: Outputs `ReportData` with `short_summary`, `markdown_report`, and `follow_up_questions`

**Benefits in Multi-Agent Systems:**
- **Reduced Parsing Errors**: No need to parse free-form text responses
- **Consistent Data Format**: All agents work with the same data structures
- **Better Debugging**: Structured outputs make it easier to trace data flow
- **Improved Reliability**: Type validation catches errors early

**Actions Taken:**
- Analyzed the structured output models in the notebook (`WebSearchItem`, `WebSearchPlan`, `ReportData`)
- Examined how these structured outputs enable inter-agent communication
- Explained the benefits for LLM reasoning and context clarity
- Connected the concept to the multi-agent workflow in the research bot example

---

### Prompt 4
**User:** What are all the tools supported by OpenAI's Responses API?

**Response:** Based on the latest OpenAI documentation and the notebook context, here are all the tools currently supported by OpenAI's Responses API:

**Core Tools Available:**

1. **WebSearchTool** - Web search functionality
   - Allows agents to search the web for current information
   - Used in the notebook's `SearchAgent` for gathering research data
   - Provides real-time web search results

2. **FileSearchTool** - File search and retrieval
   - Enables searching through uploaded files and documents
   - Useful for document analysis and information extraction
   - Supports various file formats

3. **ComputerTool** - Computer interaction capabilities
   - Allows agents to interact with the computer system
   - Can perform actions like taking screenshots, file operations
   - Provides system-level access for automation tasks

4. **FunctionTool** - Custom function calling
   - Enables calling custom functions defined by developers
   - Supports structured function calls with parameters
   - Allows integration with external APIs and services

**Tool Types in the Responses API:**

From the type definitions, the Responses API supports these tool categories:

```python
from openai.types.responses import (
    ComputerTool,
    FileSearchTool,
    FunctionTool,
    WebSearchTool,
    # ... other tool-related types
)
```

**Tool Integration in Agents:**

In the notebook example, tools are integrated into agents like this:
```python
search_agent = Agent(
    name="Search agent",
    instructions=SEARCH_PROMPT,
    tools=[WebSearchTool()],  # Tool integration
    model_settings=ModelSettings(tool_choice="required"),
)
```

**Key Features of Responses API Tools:**

- **Hosted Tools**: Some tools like `WebSearchTool` are hosted by OpenAI
- **Tool Choice Control**: Can specify `tool_choice="required"` to force tool usage
- **Structured Outputs**: Tools return structured data that can be processed by agents
- **Streaming Support**: Tools work with streaming responses for real-time interaction

**Tool Usage Patterns:**

1. **Web Search**: For gathering current information and research
2. **File Search**: For analyzing uploaded documents and files
3. **Computer Interaction**: For system-level automation tasks
4. **Custom Functions**: For integrating with external services and APIs

**Actions Taken:**
- Researched the latest OpenAI Responses API documentation
- Identified the four main tool types available
- Examined how tools are used in the notebook example
- Provided code examples for tool integration
- Explained the key features and usage patterns

--- 

### Prompt 5
**User:** In the notebook there is a question:  Why are we electing to use a reasoning model for writing our report? (see 'writer_agent'). My hunch is that unlike the other agents, the writer agent has to deal with more nuanced reasoning about the article to be written since it could be in different voices eg. a tech writer for a paid newsletter for executive level readers. The writer agent has to figure out given all the information retrieved by the search agent how to structure the report, what points to highlight and how to frame the conclusions of the report

**Response:**
Your hunch is exactly right, and here's a detailed explanation:

---

**Why are we electing to use a reasoning model for writing our report?**

The `writer_agent` is tasked with synthesizing all the research findings into a comprehensive, well-structured report. Unlike the other agents (such as the planner or search agents), the writer agent's job is not just to aggregate or summarize information, but to:

- **Interpret and prioritize** the information retrieved by the search agent.
- **Determine structure and flow**: Decide on the best way to organize the report for clarity and impact.
- **Adapt to audience and voice**: Write in a style appropriate for the intended audience (e.g., a technical report for executives, a casual blog post, etc.).
- **Highlight key insights**: Identify which points are most important, which evidence is most compelling, and how to frame conclusions.
- **Generate follow-up questions**: Suggest further avenues for research based on gaps or open questions in the findings.

All of these tasks require nuanced reasoning, judgment, and the ability to synthesize and contextualize information—capabilities that are best handled by a reasoning-optimized LLM. A reasoning model is specifically trained or tuned to:

- Handle complex instructions and multi-step tasks.
- Maintain coherence and logical flow over long outputs.
- Make decisions about what to include, emphasize, or omit.
- Adapt its writing style and structure to the context and audience.

**In summary:**  
We use a reasoning model for the writer agent because writing a high-quality, audience-appropriate report is a fundamentally creative and analytical task. It requires more than just summarizing facts—it demands the ability to reason about the material, structure it effectively, and communicate it clearly, all of which are strengths of advanced reasoning LLMs.

**Actions Taken:**
- Analyzed the writer agent's role in the notebook
- Explained the unique requirements of the writing task
- Connected the need for nuanced reasoning to the choice of a reasoning model

---

### Prompt 6
**User:** Can you review the Agentic flow coded in the notebook into a directed graph type diagram

**Response:** I'll create a directed graph (flowchart) of the Agentic flow in the notebook. Here's the breakdown:

**Agentic Flow in the Notebook:**
- User provides a research query
- **PlannerAgent**: Breaks down the query into search items
- **SearchAgent**: Executes web searches for each item and summarizes results
- **WriterAgent**: Synthesizes all search results into a structured report and follow-up questions
- The flow is orchestrated by the `ResearchManager`

**Mermaid Diagram Created:**
```mermaid
graph TD
  User["User provides research query"] --> Planner["PlannerAgent: Plan searches"]
  Planner --> Search["SearchAgent: Perform web searches"]
  Search --> Writer["WriterAgent: Synthesize report"]
  Writer --> Output["Final Report & Follow-up Questions"]
  subgraph Orchestration
    ResearchManager["ResearchManager: Orchestrates the flow"]
  end
  ResearchManager -.-> Planner
  ResearchManager -.-> Search
  ResearchManager -.-> Writer
```

**PNG File Created:** `agentic_flow.png` - A visual representation of the agentic workflow

**Actions Taken:**
- Analyzed the notebook's agentic workflow
- Created a Mermaid diagram showing the directed flow
- Generated a PNG file (`agentic_flow.png`) for visual representation
- Documented the orchestration by ResearchManager

--- 