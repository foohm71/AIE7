"""
Simple Agentic RAG Example with Together AI and LangGraph
This example demonstrates how to build a simple RAG (Retrieval-Augmented Generation) 
agent using Together AI endpoints and LangGraph, based on patterns from Sessions 14 and 15.
Requirements:
- Set TOGETHER_API_KEY environment variable
- Install dependencies: uv add langchain-together langchain-community langchain-text-splitters langgraph qdrant-client pymupdf
"""

import os
from typing import List, TypedDict, Annotated
from langchain_together import ChatTogether, TogetherEmbeddings
from langchain_community.vectorstores import Qdrant
from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages


# State definitions
class RAGState(TypedDict):
    """State for simple RAG pipeline"""
    question: str
    context: List[Document]
    response: str


class AgentState(TypedDict):
    """State for agent with tools"""
    messages: Annotated[List, add_messages]


def setup_models():
    """
    Set up Together AI models for chat and embeddings.
    
    Replace 'your-username/openai/gpt-oss-20b-unique-id' with your actual endpoint
    from Together AI, or use the serverless endpoint 'openai/gpt-oss-20b'.
    """
    # Chat model - use your dedicated endpoint or serverless
    chat_model = ChatTogether(
        model=os.getenv("TOGETHER_MODEL_ENDPOINT", "openai/gpt-oss-20b"),
        temperature=0,
        max_tokens=1024
    )
    
    # Embeddings model - using serverless endpoint
    embeddings = TogetherEmbeddings(
        model="BAAI/bge-large-en-v1.5"
    )
    
    return chat_model, embeddings


def build_rag_components(embeddings):
    """
    Build RAG components: document loader, splitter, and vector store.
    """
    # Load documents from data directory
    try:
        loader = DirectoryLoader(
            "data", 
            glob="**/*.pdf", 
            loader_cls=PyMuPDFLoader,
            show_progress=True
        )
        documents = loader.load()
        print(f"Loaded {len(documents)} documents")
    except Exception as e:
        print(f"Error loading documents: {e}")
        documents = []
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
    )
    chunks = text_splitter.split_documents(documents) if documents else []
    print(f"Created {len(chunks)} chunks")
    
    # Create in-memory vector store
    if chunks:
        vectorstore = Qdrant.from_documents(
            documents=chunks,
            embedding=embeddings,
            location=":memory:",
            collection_name="student_loans"
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    else:
        retriever = None
    
    return retriever


@tool
def retrieve_information(query: Annotated[str, "Query to search for in the documents"]):
    """Search for information about student loans and financial aid in the loaded documents."""
    # This will be set up with the actual retriever in the main function
    global _retriever, _chat_model
    
    if _retriever is None:
        return "No documents loaded. Please check the data directory."
    
    # Retrieve relevant documents
    docs = _retriever.invoke(query)
    
    if not docs:
        return "No relevant information found in the documents."
    
    # Format context
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Generate response using the context
    prompt = ChatPromptTemplate.from_messages([
        ("human", """
        #CONTEXT:
        {context}
        
        QUERY:
        {query}
        
        Based on the provided context, answer the query accurately.
        If the answer is not in the context, say "The information is not available in the provided documents."
        """)
    ])
    
    chain = prompt | _chat_model | StrOutputParser()
    response = chain.invoke({"query": query, "context": context})
    
    return response


def build_simple_rag_graph(chat_model, retriever):
    """
    Build a simple two-node RAG graph: retrieve -> generate
    """
    # Define prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("human", """
        #CONTEXT:
        {context}
        
        QUERY:
        {query}
        
        Use the provided context to answer the query.
        Be specific and cite information from the context when possible.
        If you cannot find the answer in the context, say "I don't know based on the provided documents."
        """)
    ])
    
    def retrieve(state: RAGState) -> RAGState:
        """Retrieve relevant documents"""
        if retriever:
            retrieved_docs = retriever.invoke(state["question"])
            return {"context": retrieved_docs}
        return {"context": []}
    
    def generate(state: RAGState) -> RAGState:
        """Generate response based on retrieved context"""
        chain = prompt | chat_model | StrOutputParser()
        
        # Format context for the prompt
        context_text = "\n\n".join([
            doc.page_content for doc in state.get("context", [])
        ])
        
        response = chain.invoke({
            "query": state["question"],
            "context": context_text
        })
        return {"response": response}
    
    # Build the graph
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    
    return graph.compile()


def build_agent_with_tools(chat_model, retriever):
    """
    Build an agent that can use tools (similar to Session 14/15 pattern)
    """
    # Set global retriever for the tool
    global _retriever, _chat_model
    _retriever = retriever
    _chat_model = chat_model
    
    # Bind tools to the model
    tools = [retrieve_information]
    model_with_tools = chat_model.bind_tools(tools)
    
    def call_model(state: AgentState):
        """Call the model with tools"""
        messages = state["messages"]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def should_continue(state: AgentState):
        """Determine if we should use tools or end"""
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END
    
    # Build the graph
    graph = StateGraph(AgentState)
    tool_node = ToolNode(tools)
    
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END}
    )
    graph.add_edge("tools", "agent")
    
    return graph.compile()


def main():
    """
    Main function to demonstrate both simple RAG and agent with tools
    """
    # Check for API key
    if not os.getenv("TOGETHER_API_KEY"):
        print("Please set TOGETHER_API_KEY environment variable")
        return
    
    # Set up models
    print("Setting up Together AI models...")
    chat_model, embeddings = setup_models()
    
    # Build RAG components
    print("\nBuilding RAG components...")
    retriever = build_rag_components(embeddings)
    
    # Example 1: Simple RAG Graph
    print("\n" + "="*50)
    print("Example 1: Simple RAG Graph")
    print("="*50)
    
    simple_graph = build_simple_rag_graph(chat_model, retriever)
    
    test_questions = [
        "What is the Federal Pell Grant?",
        "How do students apply for financial aid?",
        "What are the eligibility requirements for Direct Loans?"
    ]
    
    for question in test_questions[:1]:  # Test with first question
        print(f"\nQuestion: {question}")
        result = simple_graph.invoke({"question": question})
        print(f"Response: {result.get('response', 'No response generated')}")
    
    # Example 2: Agent with Tools
    print("\n" + "="*50)
    print("Example 2: Agent with RAG Tool")
    print("="*50)
    
    agent_graph = build_agent_with_tools(chat_model, retriever)
    
    for question in test_questions[:1]:  # Test with first question
        print(f"\nQuestion: {question}")
        result = agent_graph.invoke({
            "messages": [("human", f"Please search for information about: {question}")]
        })
        # Get the last message from the agent
        last_message = result["messages"][-1]
        print(f"Response: {last_message.content}")


if __name__ == "__main__":
    # Global variables for the tool
    _retriever = None
    _chat_model = None
    
    main()