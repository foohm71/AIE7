#!/usr/bin/env python3
"""
Test script for the FastAPI Agentic RAG API

This script tests the basic functionality of the FastAPI application
to ensure it's working correctly with Redis caching.
"""

import requests
import json
import time
from typing import Dict, Any

# Configuration
BASE_URL = "http://localhost:8000"
TEST_QUERIES = [
    "What is the main purpose of the Direct Loan Program?",
    "How do students apply for federal loans?",
    "What are the latest developments in AI safety?",
    "Find recent papers about transformer architectures"
]

def test_health_check():
    """Test the health check endpoint."""
    print("🔍 Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed: {data}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_agent_query(query: str, use_cache: bool = True) -> Dict[str, Any]:
    """Test the agent query endpoint."""
    print(f"🤖 Testing agent query: {query[:50]}...")
    
    payload = {
        "query": query,
        "use_cache": use_cache,
        "cache_ttl": 3600
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/query",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Agent query successful (cache_hit: {data['cache_hit']}, time: {data['response_time']:.2f}s)")
            return data
        else:
            print(f"❌ Agent query failed: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ Agent query error: {e}")
        return None

def test_rag_query(query: str, use_cache: bool = True) -> Dict[str, Any]:
    """Test the RAG query endpoint."""
    print(f"📚 Testing RAG query: {query[:50]}...")
    
    payload = {
        "query": query,
        "use_cache": use_cache,
        "cache_ttl": 3600
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/rag",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ RAG query successful (cache_hit: {data['cache_hit']}, time: {data['response_time']:.2f}s)")
            return data
        else:
            print(f"❌ RAG query failed: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ RAG query error: {e}")
        return None

def test_cache_performance():
    """Test cache performance by making the same query multiple times."""
    print("\n🚀 Testing cache performance...")
    
    query = "What is the main purpose of the Direct Loan Program?"
    times = []
    cache_hits = []
    
    for i in range(3):
        print(f"  Run {i+1}/3...")
        start_time = time.time()
        result = test_agent_query(query, use_cache=True)
        
        if result:
            times.append(result['response_time'])
            cache_hits.append(result['cache_hit'])
        
        time.sleep(1)  # Small delay between requests
    
    if times:
        print(f"📊 Cache performance results:")
        print(f"  Average response time: {sum(times)/len(times):.2f}s")
        print(f"  Cache hits: {sum(cache_hits)}/{len(cache_hits)}")
        print(f"  Hit rate: {sum(cache_hits)/len(cache_hits)*100:.1f}%")

def test_cache_stats():
    """Test the cache statistics endpoint."""
    print("\n📈 Testing cache statistics...")
    try:
        response = requests.get(f"{BASE_URL}/cache/stats")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Cache stats: {data}")
            return data
        else:
            print(f"❌ Cache stats failed: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Cache stats error: {e}")
        return None

def test_cache_management():
    """Test cache management endpoints."""
    print("\n🗂️ Testing cache management...")
    
    # List cache keys
    try:
        response = requests.get(f"{BASE_URL}/cache/keys")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Cache keys: {data['total_keys']} keys found")
        else:
            print(f"❌ Cache keys failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Cache keys error: {e}")

def main():
    """Run all tests."""
    print("🧪 Starting FastAPI Agentic RAG API Tests")
    print("=" * 50)
    
    # Test health check
    if not test_health_check():
        print("❌ Health check failed. Make sure the API is running.")
        return
    
    print("\n" + "=" * 50)
    
    # Test agent queries
    print("🤖 Testing Agent Queries")
    print("-" * 30)
    for query in TEST_QUERIES:
        test_agent_query(query, use_cache=True)
        time.sleep(1)  # Small delay between requests
    
    print("\n" + "=" * 50)
    
    # Test RAG queries (only for the first query which should be RAG-related)
    print("📚 Testing RAG Queries")
    print("-" * 30)
    test_rag_query(TEST_QUERIES[0], use_cache=True)
    
    print("\n" + "=" * 50)
    
    # Test cache performance
    test_cache_performance()
    
    print("\n" + "=" * 50)
    
    # Test cache statistics
    test_cache_stats()
    
    print("\n" + "=" * 50)
    
    # Test cache management
    test_cache_management()
    
    print("\n" + "=" * 50)
    print("✅ All tests completed!")

if __name__ == "__main__":
    main()
