#!/usr/bin/env python3
"""
Docker Startup Script for Agentic RAG Application

This script builds the Redis server and starts the dockerized FastAPI Agentic RAG application.
It manages Docker containers and ensures all services are properly configured.
"""

import os
import sys
import time
import subprocess
import argparse
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def check_docker_availability():
    """Check if Docker and Docker Compose are available."""
    print("🔍 Checking Docker availability...")
    
    try:
        # Check Docker
        result = subprocess.run(['docker', '--version'], capture_output=True, text=True, check=True)
        print(f"✅ Docker available: {result.stdout.strip()}")
        
        # Check Docker Compose
        result = subprocess.run(['docker-compose', '--version'], capture_output=True, text=True, check=True)
        print(f"✅ Docker Compose available: {result.stdout.strip()}")
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Docker check failed: {e}")
        return False
    except FileNotFoundError:
        print("❌ Docker or Docker Compose not found. Please install Docker and Docker Compose.")
        return False

def build_redis_config():
    """Build Redis configuration for Docker."""
    print("🔧 Building Redis configuration...")
    
    try:
        from redis_server import RedisServerManager
        manager = RedisServerManager()
        config_file = manager.create_redis_config()
        print(f"✅ Redis configuration created: {config_file}")
        return True
    except Exception as e:
        print(f"❌ Failed to create Redis configuration: {e}")
        return False

def build_docker_containers():
    """Build Docker containers."""
    print("🔨 Building Docker containers...")
    
    try:
        # Build all services
        subprocess.run(['docker-compose', 'build'], check=True)
        print("✅ Docker containers built successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Docker build failed: {e}")
        return False

def start_docker_services():
    """Start Docker services."""
    print("🚀 Starting Docker services...")
    
    try:
        # Start all services in detached mode
        subprocess.run(['docker-compose', 'up', '-d'], check=True)
        print("✅ Docker services started")
        
        # Wait for services to be ready
        print("⏳ Waiting for services to be ready...")
        time.sleep(15)
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to start Docker services: {e}")
        return False

def check_service_health():
    """Check health of all services."""
    print("🏥 Checking service health...")
    
    try:
        # Check container status
        result = subprocess.run(['docker-compose', 'ps'], capture_output=True, text=True, check=True)
        print("📊 Container Status:")
        print(result.stdout)
        
        # Check if all containers are running
        if "Up" not in result.stdout:
            print("⚠️ Some containers may not be running properly")
            return False
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Health check failed: {e}")
        return False

def stop_docker_services():
    """Stop Docker services."""
    print("🛑 Stopping Docker services...")
    
    try:
        subprocess.run(['docker-compose', 'down'], check=True)
        print("✅ Docker services stopped")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to stop services: {e}")
        return False

def restart_docker_services():
    """Restart Docker services."""
    print("🔄 Restarting Docker services...")
    
    # Stop services
    if not stop_docker_services():
        return False
    
    time.sleep(5)
    
    # Start services
    if not start_docker_services():
        return False
    
    return True

def show_service_info():
    """Show information about running services."""
    print("📋 Service Information:")
    print("=" * 50)
    print("🌐 Services available at:")
    print("  - Redis Server: localhost:6379")
    print("  - Nginx Load Balancer: http://localhost:8000")
    print("  - FastAPI Instance 1: agentic_rag_instance_1:8000 (internal)")
    print("  - FastAPI Instance 2: agentic_rag_instance_2:8000 (internal)")
    print("  - FastAPI Instance 3: agentic_rag_instance_3:8000 (internal)")
    print()
    print("📚 API Documentation:")
    print("  - Swagger UI: http://localhost:8000/docs")
    print("  - ReDoc: http://localhost:8000/redoc")
    print()
    print("🧪 Testing:")
    print("  - Use Agentic_RAG_API.postman_collection.json (set base_url to http://localhost:8000)")
    print("  - Test health: curl http://localhost:8000/health")
    print("  - Test load balancer: curl http://localhost:8000/nginx-health")
    print()
    print("📊 Monitoring:")
    print("  - Container logs: docker-compose logs -f")
    print("  - Container status: docker-compose ps")
    print("  - Nginx logs: docker-compose logs nginx")

def show_logs():
    """Show logs from all services."""
    print("📝 Showing service logs...")
    try:
        subprocess.run(['docker-compose', 'logs', '-f'], check=True)
    except KeyboardInterrupt:
        print("\n⏹️ Log viewing stopped")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to show logs: {e}")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Docker Agentic RAG Application Startup')
    parser.add_argument('action', choices=['start', 'stop', 'restart', 'status', 'logs', 'build'],
                       help='Action to perform')
    parser.add_argument('--no-build', action='store_true',
                       help='Skip building containers (use existing images)')
    parser.add_argument('--follow-logs', action='store_true',
                       help='Follow logs after starting services')
    
    args = parser.parse_args()
    
    print("🐳 Docker Agentic RAG Application")
    print(f"🎯 Action: {args.action}")
    print("=" * 50)
    
    try:
        if args.action == 'build':
            if not check_docker_availability():
                return False
            
            if not build_redis_config():
                return False
            
            if not build_docker_containers():
                return False
            
            print("✅ Build completed successfully")
            
        elif args.action == 'start':
            if not check_docker_availability():
                return False
            
            if not build_redis_config():
                return False
            
            if not args.no_build:
                if not build_docker_containers():
                    return False
            
            if not start_docker_services():
                return False
            
            if not check_service_health():
                print("⚠️ Some services may not be healthy")
            
            show_service_info()
            
            if args.follow_logs:
                show_logs()
            
        elif args.action == 'stop':
            if not stop_docker_services():
                return False
            
        elif args.action == 'restart':
            if not restart_docker_services():
                return False
            
            if not check_service_health():
                print("⚠️ Some services may not be healthy")
            
            show_service_info()
            
        elif args.action == 'status':
            if not check_service_health():
                return False
            
            show_service_info()
            
        elif args.action == 'logs':
            show_logs()
            
    except KeyboardInterrupt:
        print("\n⚠️ Operation interrupted by user")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
