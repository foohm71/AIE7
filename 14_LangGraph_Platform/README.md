<p align = "center" draggable=”false” ><img src="https://github.com/AI-Maker-Space/LLM-Dev-101/assets/37101144/d1343317-fa2f-41e1-8af1-1dbb18399719" 
     width="200px"
     height="auto"/>
</p>

## <h1 align="center" id="heading">Session 14: Build & Serve Agentic Graphs with LangGraph</h1>

| 🤓 Pre-work | 📰 Session Sheet | ⏺️ Recording     | 🖼️ Slides        | 👨‍💻 Repo         | 📝 Homework      | 📁 Feedback       |
|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|
| – | – | – | – | You are here! | – | – |

# Build 🏗️

Run the repository and complete the following:

- 🤝 Breakout Room Part #1 — Building and serving your LangGraph Agent Graph
  - Task 1: Getting Dependencies & Environment
    - Configure `.env` (OpenAI, Tavily, optional LangSmith)
  - Task 2: Serve the Graph Locally
    - `uv run langgraph dev` (API on http://localhost:2024)
  - Task 3: Call the API
    - `uv run test_served_graph.py` (sync SDK example)
  - Task 4: Explore assistants (from `langgraph.json`)
    - `agent` → `simple_agent` (tool-using agent)
    - `agent_helpful` → `agent_with_helpfulness` (separate helpfulness node)

- 🤝 Breakout Room Part #2 — Using LangGraph Studio to visualize the graph
  - Task 1: Open Studio while the server is running
    - https://smith.langchain.com/studio?baseUrl=http://localhost:2024
  - Task 2: Visualize & Stream
    - Start a run and observe node-by-node updates
  - Task 3: Compare Flows
    - Contrast `agent` vs `agent_helpful` (tool calls vs helpfulness decision)

<details>
<summary>🚧 Advanced Build 🚧 (OPTIONAL - <i>open this section for the requirements</i>)</summary>

- Create and deploy a locally hosted MCP server with FastMCP.
- Extend your tools in `tools.py` to allow your LangGraph to consume the MCP Server.
</details>

# Ship 🚢

- Running local server (`langgraph dev`)
- Short demo showing both assistants responding

# Share 🚀
- Walk through your graph in Studio
- Share 3 lessons learned and 3 lessons not learned


#### ❓ Question:

What is the purpose of the `chunk_overlap` parameter when using `RecursiveCharacterTextSplitter` to prepare documents for RAG, and what trade-offs arise as you increase or decrease its value?

#### Answer

I checked my understanding with Cursor (see Prompt 2 in PROMPTS.md) and essentially it is this: as RecursiveCharacterTextSplitter is not aware of the semantics of the text while splitting, we want to make sure we preserve some of the text in the adjacent chunks to preserve some level of context coherence. 

As for the trade-offs as you increase or decrease the size of the overlap - well if we increase too much it covers the adjacent chunk. If the overlap is too small we don't preserve enough context in the chunk and lose context coherence. 

#### ❓ Question:

Your retriever is configured with `search_kwargs={"k": 5}`. How would adjusting `k` likely affect RAGAS metrics such as Context Precision and Context Recall in practice, and why?

#### Answer

Again I checked my understanding with Cursor (see Prompt 3). The key understanding is the trade off between precision and recall. When you have a small k - you may get high precision ie. all the chunks are relevant but you may get low recall cos some relevant chunks did not make the cut. On the flip side, with a high k, you may get chunks that are not relevant but you are less likely to miss the ones that are - so lower precision but higer recall is possible. 

#### ❓ Question:

Compare the `agent` and `agent_helpful` assistants defined in `langgraph.json`. Where does the helpfulness evaluator fit in the graph, and under what condition should execution route back to the agent vs. terminate?

#### Answer

You can actually see where the helpfulness evaluator fits in the graph when you look at LangGraph Studio. 
![](HelpfulAgent.png)

As for how it routes back to the agent and terminates well (see Prompt 4). Long story short: The `helpfulness evaluator` in `agent_with_helpfulness.py` does:
- Only terminate on 'Y' responses - when the response is deemed "extremely helpful"
- Loop back to the agent on 'N' responses - when the response needs improvement
- Have a safety short circuit - limiting to 10 messages to prevent infinite loops