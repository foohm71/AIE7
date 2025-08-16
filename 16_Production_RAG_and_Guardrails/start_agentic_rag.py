#!/usr/bin/env python3
"""
Startup Script for Agentic RAG Application (Local Development)

This script builds the Redis server and starts the FastAPI Agentic RAG application.
It ensures all dependencies are properly configured before launching the API.
For Docker deployment, use start_agentic_rag_docker.py
"""

import os
import sys
import time
import subprocess
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def check_dependencies():
    """Check if all required dependencies are available."""
    print("🔍 Checking dependencies...")
    
    # Check Python packages
    required_packages = [
        'fastapi', 'uvicorn', 'redis', 'langchain', 'langchain_openai',
        'langgraph', 'qdrant_client', 'openai', 'tavily', 'arxiv'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("📦 Installing missing packages...")
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install'] + missing_packages, check=True)
            print("✅ Packages installed successfully")
        except subprocess.CalledProcessError:
            print("❌ Failed to install packages. Please run: pip install -r requirements.txt")
            return False
    
    print("✅ All dependencies available")
    return True

def build_redis_server():
    """Build and start the Redis server."""
    print("🔧 Building Redis server...")
    
    try:
        # Import Redis server manager
        from redis_server import RedisServerManager
        manager = RedisServerManager()
        
        # Check if Redis is installed
        if not manager.check_redis_installed():
            print("📦 Redis not installed. Installing...")
            if not manager.install_redis():
                print("❌ Failed to install Redis")
                return False
        
        # Setup Redis configuration
        print("⚙️ Setting up Redis configuration...")
        manager.create_redis_config()
        
        # Start Redis server
        print("🚀 Starting Redis server...")
        if manager.start_redis_server():
            time.sleep(2)  # Wait for server to start
            
            # Verify connection
            if manager.check_redis_connection():
                print("✅ Redis server built and started successfully")
                
                # Setup cache keyspaces
                manager.setup_cache_keyspaces()
                
                # Show Redis info
                info = manager.get_redis_info()
                if info:
                    print(f"📊 Redis Info: {info}")
                
                return True
            else:
                print("❌ Redis server started but connection failed")
                return False
        else:
            print("❌ Failed to start Redis server")
            return False
            
    except Exception as e:
        print(f"❌ Error building Redis server: {e}")
        return False

def start_fastapi_app():
    """Start the FastAPI application."""
    print("🚀 Starting FastAPI Agentic RAG application...")
    
    try:
        # Import and run the FastAPI app
        import uvicorn
        from app import app
        
        # Get configuration from environment
        host = os.getenv("API_HOST", "0.0.0.0")
        port = int(os.getenv("API_PORT", "8000"))
        reload = os.getenv("ENVIRONMENT", "development") == "development"
        
        print(f"🌐 Starting server on {host}:{port}")
        print(f"📝 Environment: {os.getenv('ENVIRONMENT', 'development')}")
        print(f"🔄 Auto-reload: {reload}")
        
        # Start the server
        uvicorn.run(
            "app:app",
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )
        
    except Exception as e:
        print(f"❌ Error starting FastAPI application: {e}")
        return False



def main():
    """Main startup function."""
    print("🚀 Agentic RAG Application Startup (Local Development)")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("❌ Dependency check failed")
        return
    
    print("\n" + "=" * 50)
    
    # Build Redis server
    if not build_redis_server():
        print("❌ Redis server build failed")
        return
    
    print("\n" + "=" * 50)
    
    # Start FastAPI application
    print("🎯 All systems ready! Starting FastAPI application...")
    start_fastapi_app()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️ Startup interrupted by user")
        print("🛑 Stopping services...")
        
        # Try to stop Redis server
        try:
            from redis_server import RedisServerManager
            manager = RedisServerManager()
            manager.stop_redis_server()
        except:
            pass
        
        print("✅ Services stopped")
    except Exception as e:
        print(f"❌ Startup failed: {e}")
        sys.exit(1)
