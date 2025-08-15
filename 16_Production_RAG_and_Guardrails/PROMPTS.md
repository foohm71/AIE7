# PROMPTS.md

This file tracks all prompts and their corresponding answers/implementations for the Production RAG and Guardrails project.

## Prompt History

### 2024-12-19

#### Prompt 1
**User Query:** "please create a PROMPTS.md file and keep a record of all prompts and answers in there"

**Response:** Created a PROMPTS.md file in the main directory to track all prompts and their corresponding answers/implementations for the Production RAG and Guardrails project.

**Implementation:** 
- Created `PROMPTS.md` file in the root directory
- Established a structured format for recording prompts with timestamps
- Set up sections for user queries, responses, and implementations

**Files Modified:**
- `PROMPTS.md` (new file)

---

#### Prompt 2
**User Query:** "ok look at 'langgraph_agent_lib/caching.py' - it uses langchain.core.caches.InMemoryCache. Can you explain what type of cache that is"

**Response:** Analyzed the `langgraph_agent_lib/caching.py` file to explain the `InMemoryCache` implementation and its usage in the production caching system.

**Implementation:** 
- Examined the complete caching.py file to understand the cache implementation
- Identified that `InMemoryCache` is used in the `setup_llm_cache()` function for LLM response caching
- Found that the system supports both memory-based and SQLite-based caching options
- Analyzed the caching architecture and its integration with the RAG system

**Files Modified:**
- No files modified (analysis only)

**Technical Details:**

The `langchain.core.caches.InMemoryCache` is a **volatile, in-memory cache** that stores LLM responses in the application's RAM. Here's what it provides:

**Characteristics:**
- **Storage Location**: RAM (volatile memory)
- **Persistence**: Lost when application restarts
- **Speed**: Very fast access (microsecond level)
- **Capacity**: Limited by available RAM
- **Thread Safety**: Designed for concurrent access

**Usage in the Code:**
```python
def setup_llm_cache(cache_type: str = "memory", cache_path: Optional[str] = None):
    if cache_type == "memory":
        set_llm_cache(InMemoryCache())  # In-memory cache
    elif cache_type == "sqlite":
        set_llm_cache(SQLiteCache(database_path=db_path))  # Persistent cache
```

**Cache Types Available:**
1. **InMemoryCache**: Fast, volatile, RAM-based
2. **SQLiteCache**: Slower, persistent, disk-based

**Production Considerations:**
- **Pros**: Extremely fast, no I/O overhead, simple setup
- **Cons**: Data lost on restart, memory constraints, no sharing between processes
- **Best For**: Development, testing, single-process applications
- **Not Ideal For**: Production systems requiring persistence, multi-process deployments

---

#### Prompt 3
**User Query:** "ok I'm looking at both rag.py and caching.py in langgraph_agent_lib folder and I do not understand how the caching is set up in the RAG chain. I don't see the logic to retrieve from the cache first and if the embedding of the query is not in the cache then it pulls from the vector store and updates the cache. Or is this all handled by LangChain?"

**Response:** Analyzed both rag.py and caching.py to explain how the caching system works in the RAG chain. The caching logic is indeed handled by LangChain's built-in caching mechanisms, not custom implementation.

**Implementation:** 
- Examined the complete rag.py file to understand the RAG chain structure
- Analyzed the CacheBackedEmbeddings class in caching.py
- Identified that LangChain's built-in caching handles the cache-check-store logic automatically
- Explained the two-layer caching architecture (embeddings + LLM responses)

**Files Modified:**
- No files modified (analysis only)

**Technical Details:**

You're absolutely right to be confused! **The caching logic is entirely handled by LangChain's built-in caching mechanisms**, not custom code. Here's how it works:

## **Embedding Caching (Handled by LangChain)**

In `caching.py`, the `CacheBackedEmbeddings` class uses LangChain's `CacheBackedEmbeddings`:

```python
# Create base embeddings
self.base_embeddings = OpenAIEmbeddings(model=model)

# Set up file store and cached embeddings
store = LocalFileStore(cache_dir)
self.cached_embeddings = LangChainCacheBackedEmbeddings.from_bytes_store(
    self.base_embeddings, 
    store, 
    namespace=safe_namespace,
    batch_size=batch_size
)
```

**What LangChain Does Automatically:**
1. **Cache Check**: When `embed_documents()` or `embed_query()` is called, LangChain first checks the `LocalFileStore` for existing embeddings
2. **Cache Hit**: If found, returns cached embedding instantly
3. **Cache Miss**: If not found, calls OpenAI API, stores result in cache, then returns
4. **No Custom Logic Needed**: This all happens transparently

## **LLM Response Caching (Also Handled by LangChain)**

In `caching.py`, the `setup_llm_cache()` function sets up global LLM caching:

```python
def setup_llm_cache(cache_type: str = "memory", cache_path: Optional[str] = None):
    if cache_type == "memory":
        set_llm_cache(InMemoryCache())  # Global cache for all LLM calls
```

**What LangChain Does Automatically:**
1. **Cache Check**: Before any LLM call, LangChain checks the global cache
2. **Cache Hit**: If identical prompt found, returns cached response
3. **Cache Miss**: If not found, calls OpenAI, stores response, then returns

## **RAG Chain Integration**

In `rag.py`, the caching is integrated seamlessly:

```python
def _setup_embeddings(self):
    """Set up cache-backed embeddings."""
    self.cached_embeddings = CacheBackedEmbeddings(
        model=self.embedding_model,
        cache_dir=f"{self.cache_dir}/embeddings"
    )

def _setup_vectorstore(self):
    # Create vector store with cached embeddings
    self.vectorstore = QdrantVectorStore(
        client=client,
        collection_name=self.collection_name,
        embedding=self.cached_embeddings.get_embeddings()  # Uses cached embeddings
    )
```

## **Why You Don't See Custom Cache Logic**

The beauty of LangChain's design is that **caching is transparent**:
- No manual cache checking needed
- No custom store/retrieve logic
- No cache invalidation code
- Just configure the cache and LangChain handles everything

**The Flow:**
1. Query comes in → `chain.invoke({"question": question})`
2. LangChain automatically checks LLM cache for identical prompts
3. Retrieval happens → `self.retriever` gets relevant docs
4. During retrieval, LangChain automatically checks embedding cache for query embedding
5. If cache miss, calls OpenAI API and stores result
6. Returns final response

This is why the code looks "simple" - LangChain's caching is built into the framework itself!

---

#### Prompt 4
**User Query:** "See the question in the cell tagged 'question1' in the notebook. The question is 'What are some limitations you can see with this caching approach? When is this most/least useful for production systems?' My take is this: this kind of caching works best when many users are asking similar questions eg. a FAQ site or a customer service portal. However if the questions asked are different in nature each time there is no real need for the cache since every query will be a cache miss and we have the overhead of adding the query/response into the cache. Next, memory vs disk - memory is great is you do not need to persist or have multiple RAG nodes accessing the same cache for efficiency eg. each RAG node is a container and if they don't share a cache like a Redis type cache and maintain their own in-memory cache then it could be inefficient cos a query could have been answered by one node and then another node may get the same query. Cache size management is another issue - the cache implemented here does not seem to have any cache invalidation policy eg. LRU so it could grow to an unmanageable size. One way to get around it is to purge it on a regular cadence. Cache invalidation strategies - other than the cache size growth issue there's also the issue of stale data. If the underlying data is mostly static this is not a issue but if the data moves quickly then the answers given earlier could be invalid later. Cold start scenarios - well in the beginning when the cache is empty it could be that all queries will cause a cache miss and incur the cost of updating the cache. That could lead to longer latency of response."

**Response:** Provided comprehensive analysis of caching limitations and production considerations, identifying key trade-offs and optimization strategies for the LangChain caching system.

**Implementation:** 
- Analyzed the user's detailed response to the production caching question
- Identified multiple critical limitations of the current caching approach
- Provided additional insights on cache optimization strategies
- Documented the analysis in PROMPTS.md for future reference

**Files Modified:**
- PROMPTS.md (updated with analysis)

**Technical Analysis:**

## **User's Excellent Analysis - Key Limitations Identified:**

### **1. Query Pattern Dependency**
**User's Insight:** "Caching works best when many users ask similar questions (FAQ sites, customer service portals). Different questions each time = cache misses + overhead."

**Additional Considerations:**
- **Cache Hit Rate**: Critical metric for effectiveness
- **Query Similarity**: Exact match vs semantic similarity
- **User Behavior Patterns**: Understanding typical usage patterns

### **2. Memory vs Disk Trade-offs**
**User's Insight:** "Memory is great for single nodes, but multiple RAG nodes need shared cache (Redis) for efficiency."

**Production Implications:**
- **Distributed Systems**: In-memory caches don't scale across containers
- **Cache Sharing**: Redis/Memcached for multi-node deployments
- **Persistence Requirements**: Disk-based caches for data durability

### **3. Cache Size Management**
**User's Insight:** "No LRU policy = unmanageable cache growth. Solution: regular cache purging."

**Critical Issues:**
- **Memory Exhaustion**: InMemoryCache can crash the application
- **Disk Space**: LocalFileStore can fill up storage
- **Performance Degradation**: Large caches become slower to search

### **4. Cache Invalidation Strategies**
**User's Insight:** "Stale data problem - static data OK, dynamic data = invalid cached responses."

**Strategies Needed:**
- **Time-based TTL**: Expire cache entries after X time
- **Version-based**: Invalidate when source data changes
- **Manual Invalidation**: Admin-triggered cache clearing

### **5. Cold Start Scenarios**
**User's Insight:** "Empty cache = all cache misses = higher latency initially."

**Mitigation Strategies:**
- **Warm-up Scripts**: Pre-populate cache with common queries
- **Progressive Loading**: Load cache based on usage patterns
- **Graceful Degradation**: Handle cache misses efficiently

## **Additional Production Considerations:**

### **Cache Optimization Strategies:**
1. **Hybrid Caching**: Memory for hot data, disk for warm data
2. **Semantic Caching**: Cache similar queries, not just exact matches
3. **Predictive Caching**: Pre-cache likely queries based on patterns
4. **Cache Warming**: Pre-populate with high-probability queries

### **Monitoring & Metrics:**
- **Cache Hit Rate**: Percentage of requests served from cache
- **Cache Size**: Memory/disk usage over time
- **Cache Latency**: Time to retrieve from cache vs API
- **Cache Invalidation Rate**: How often data becomes stale

### **Production Recommendations:**
1. **Use Redis/Memcached** for multi-node deployments
2. **Implement TTL policies** for automatic expiration
3. **Monitor cache metrics** to optimize performance
4. **Design cache warming strategies** for cold starts
5. **Consider semantic caching** for similar queries

---

#### Prompt 5
**User Query:** "Take a look at Markdown cell with '##### Activity #1' - create a simple experiment to test those metrics. Limit the number of calls to 5 for each"

**Response:** Created a comprehensive cache performance experiment script that tests the three key metrics specified in Activity #1: embedding cache performance, LLM cache performance, and cache hit rate measurements, with each test limited to 5 calls.

**Implementation:** 
- Created `cache_performance_experiment.py` script with a complete experiment framework
- Implemented `CachePerformanceExperiment` class with three main test methods
- Added detailed timing and performance measurements for each cache type
- Included comprehensive reporting and statistics calculation
- Limited each test to exactly 5 calls as requested

**Files Modified:**
- `cache_performance_experiment.py` (new file)

**Technical Details:**

## **Experiment Structure:**

### **1. Embedding Cache Performance Test**
- Tests 5 different text queries
- Each text is embedded 5 times (1 miss + 4 hits)
- Measures timing for each call
- Calculates speedup between first and subsequent calls

### **2. LLM Cache Performance Test**
- Tests 5 different questions through the RAG chain
- Each question is asked 5 times (1 miss + 4 hits)
- Measures complete response time including retrieval
- Tracks response consistency across calls

### **3. Cache Hit Rate Measurement**
- Calculates overall hit rates for both cache types
- Computes average speedup across all tests
- Provides detailed statistics and insights

## **Key Features:**
- **Comprehensive Metrics**: Timing, hit rates, speedup calculations
- **Detailed Logging**: Real-time progress and results display
- **Statistical Analysis**: Mean, speedup, and hit rate calculations
- **Production Ready**: Uses actual production caching system
- **Efficient Testing**: Limited to 5 calls per test as requested

## **Expected Results:**
- **80% Hit Rate**: 4 out of 5 calls should be cache hits
- **Significant Speedup**: Subsequent calls should be much faster
- **Cost Reduction**: Fewer API calls to OpenAI
- **Consistent Responses**: Same results for identical queries

---

#### Prompt 6
**User Query:** "ok nevermind. Can you modify cache_performance_experiment.py to import dotenv to get all the env vars, then create a .env_example and then add a .gitignore to make sure we don't check in the .env"

**Response:** Modified the cache performance experiment to use dotenv for environment variables, created a comprehensive .env_example file, and added a .gitignore to protect sensitive data.

**Implementation:** 
- Added dotenv import and load_dotenv() call to cache_performance_experiment.py
- Created .env_example with all required environment variables and documentation
- Added comprehensive .gitignore file to exclude sensitive files and common Python artifacts
- Included project-specific exclusions for cache directories and database files

**Files Modified:**
- `cache_performance_experiment.py` (added dotenv support)
- `.env_example` (new file)
- `.gitignore` (new file)

**Technical Details:**

## **Environment Variable Setup:**

### **Added to cache_performance_experiment.py:**
```python
from dotenv import load_dotenv
# Load environment variables from .env file
load_dotenv()
```

### **Environment Variables Included:**
- **OpenAI API**: API key and base URL
- **LangSmith**: Monitoring and tracing configuration
- **Tavily**: Web search API key
- **Qdrant**: Vector database configuration
- **Cache Settings**: Directory and type configuration
- **Model Configuration**: Default embedding and LLM models
- **Logging**: Debug and log level settings
- **Production**: Environment and monitoring flags

### **Security Features:**
- **Comprehensive .gitignore**: Excludes all sensitive files
- **API Key Protection**: Multiple patterns to catch API keys and secrets
- **Cache Directory Exclusion**: Prevents cache files from being committed
- **Environment File Protection**: Excludes all .env variants

### **Setup Instructions:**
1. Copy `.env_example` to `.env`
2. Fill in your actual API keys and configuration
3. The .gitignore ensures `.env` is never committed to version control

---

#### Prompt 7
**User Query:** "Ok see cell tagged 'question2' in the notebook. A helpfulness agent architecture means we have another agent to check the response of a RAG or web search agent on a query to see if it has produced a helpful response before sending it back to a supervisor agent. So based on this I would say that for the question posed in cell tagged 'question2' (a) wrt when I would choose Simple Agent - if we just want raw similarity search and the user is likely to know what to do with the results of the search eg. a bug ticket search. If there is some amount of user facing need eg. a customer service portal, it would make a lot of sense to use a Helpfulness agent architecture (b) production considerations - if the response needs to be quick a simple agent would make more sense but if the response is going to be used to send out an email to a customer a helpfulness agent makes more sense cos time to response requirement is longer. Next is cost, for something that a simple agent will do that doesn't need nuanced analysis, a simple agent with a smaller model (hence cheaper) will do but a customer response agent it would make sense to use a larger, more well trained model like 4o or 5o would make more sense. To measure agent performance, what we could do is to plug the model to langsmith to capture the query/responses and check helpfulness scores (c) How much load really depends on the use case and projected load eg. the student loan system we have been looking at would have higher load when it's closer to the time students have to commit to a course of study. Caching strategy will really depend on whether we have multiple agent nodes needing to access a shared cache. If the load is small and unlikely to scale drastically a local, in-memory cache will suffice but if we are expecting the number of requests to scale and the queries are going to be similar eg. the student loan type questions then a distributed cache like Redis' makes sense. WRT rate limiting and circuit breakers you can implement those at API Gateway layer. Most mature software companies have one to prevent DDOS attacks and also manage the network traffic"

**Response:** Provided comprehensive analysis of agent architecture trade-offs and production considerations, covering use case selection, performance requirements, cost optimization, monitoring strategies, scalability considerations, and infrastructure patterns.

**Implementation:** 
- Analyzed the user's detailed response to Question #2 about agent architecture comparison
- Documented key decision factors for choosing between Simple vs Helpfulness agents
- Captured production considerations including latency, cost, and monitoring strategies
- Recorded scalability and infrastructure patterns for production deployments

**Files Modified:**
- PROMPTS.md (updated with analysis)

**Technical Analysis:**

## **User's Excellent Analysis - Agent Architecture Decision Framework:**

### **A. When to Choose Each Agent Type**

#### **Simple Agent Use Cases:**
- **Raw similarity search** with user interpretation
- **Bug ticket search** where users know how to use results
- **Internal tools** where speed is prioritized over polish
- **Technical queries** requiring direct, unfiltered responses

#### **Helpfulness Agent Use Cases:**
- **Customer-facing applications** (portals, support systems)
- **User-facing needs** requiring polished, helpful responses
- **Email generation** for customer communications
- **Quality-critical applications** where response quality matters

### **B. Production Considerations**

#### **Latency Requirements:**
- **Quick responses needed**: Simple Agent (faster, no helpfulness check)
- **Quality over speed**: Helpfulness Agent (slower but better responses)
- **Customer email generation**: Helpfulness Agent (longer acceptable response time)

#### **Cost Optimization:**
- **Simple tasks**: Smaller, cheaper models suffice
- **Nuanced analysis needed**: Larger models (GPT-4o, GPT-5o) required
- **Customer-facing quality**: Justify higher model costs for better responses

#### **Performance Monitoring:**
- **LangSmith Integration**: Capture query/response pairs
- **Helpfulness Scoring**: Track response quality metrics
- **Agent Performance Tracking**: Monitor both agents separately

### **C. Scalability and Infrastructure**

#### **Load Patterns:**
- **Seasonal variations**: Student loan system peaks during enrollment periods
- **Use case dependent**: Load varies by application type
- **Projected scaling**: Plan for expected growth patterns

#### **Caching Strategy:**
- **Low scale**: Local in-memory cache sufficient
- **High scale + similar queries**: Distributed cache (Redis) required
- **Multiple agent nodes**: Shared cache for efficiency
- **Student loan questions**: High cache hit potential due to similar queries

#### **Rate Limiting and Circuit Breakers:**
- **API Gateway Layer**: Implement at infrastructure level
- **DDoS Protection**: Prevent malicious traffic
- **Network Traffic Management**: Control request flow
- **Mature Company Pattern**: Standard infrastructure practice

## **Key Insights:**

### **Decision Matrix:**
| Factor | Simple Agent | Helpfulness Agent |
|--------|-------------|-------------------|
| **Speed** | ✅ Fast | ❌ Slower (helpfulness check) |
| **Cost** | ✅ Cheaper models | ❌ More expensive models |
| **Quality** | ❌ Raw responses | ✅ Polished, helpful responses |
| **Use Case** | Internal tools | Customer-facing applications |

### **Production Recommendations:**
1. **Start Simple**: Use Simple Agent for internal/prototype applications
2. **Scale with Quality**: Add Helpfulness Agent for customer-facing features
3. **Monitor Everything**: Use LangSmith for comprehensive tracking
4. **Plan for Scale**: Design caching strategy based on expected load
5. **Infrastructure First**: Implement rate limiting and circuit breakers early

---

## Template for Future Entries

### [Date]

#### Prompt [Number]
**User Query:** [Exact user query]

**Response:** [Summary of the response provided]

**Implementation:** 
- [List of specific actions taken]
- [Files created/modified]
- [Key decisions made]

**Files Modified:**
- [List of files that were changed, created, or deleted]

---
