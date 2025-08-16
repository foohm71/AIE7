# Requirements for Advanced Build

## Objective

We want to build a cached Agentic RAG system in the following manner:

1. We want to use the `simple_agent` code as defined in `Prototyping_LangChain_Application_with_Production_Minded_Changes_Assignment.ipynb` to build a FastAPI API to perform the RAG query, Arxiv and web searches
2. We want to build a redis-server to be used as an embedding and LLM cache
3. We want this FastAPI Agentic RAG to access the Redis cache (from 2) for the embedding and LLM caches (instead of the qdrant one in the notebook)
4. We want a Postman collection to test the FastAPI Agentic RAG
5. We want to be able to test that the FastAPI version of the simple_agent can run with the redis cache. Pause on the developent until this part is complete
6. We want the FastAPI to be dockerized so multiple instances can be run
7. We want a Ngnix round robin load balancer to be set up to load balance between the dockerized simple_agent instances 