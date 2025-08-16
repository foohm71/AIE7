#!/usr/bin/env python3
"""
Redis Server Setup for Agentic RAG Application

This script sets up and manages a Redis server for the FastAPI Agentic RAG application.
It provides functionality to start, stop, and configure the Redis server.
"""

import os
import sys
import subprocess
import time
import signal
import json
from typing import Optional, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class RedisServerManager:
    """Manages Redis server for the Agentic RAG application."""
    
    def __init__(self):
        self.redis_host = os.getenv("REDIS_HOST", "localhost")
        self.redis_port = int(os.getenv("REDIS_PORT", "6379"))
        self.redis_password = os.getenv("REDIS_PASSWORD")
        self.redis_config_file = os.getenv("REDIS_CONFIG_FILE", "./redis.conf")
        self.redis_pid_file = os.getenv("REDIS_PID_FILE", "./redis.pid")
        self.redis_log_file = os.getenv("REDIS_LOG_FILE", "./redis.log")
        self.redis_data_dir = os.getenv("REDIS_DATA_DIR", "./redis_data")
        
        # Redis process
        self.redis_process: Optional[subprocess.Popen] = None
        
    def create_redis_config(self) -> str:
        """Create Redis configuration file."""
        config_content = f"""# Redis Configuration for Agentic RAG Application
# Generated automatically by redis_server.py

# Network
bind {self.redis_host}
port {self.redis_port}
timeout 300
tcp-keepalive 60

# General
daemonize no
pidfile {self.redis_pid_file}
loglevel notice
logfile {self.redis_log_file}

# Snapshotting
save 900 1
save 300 10
save 60 10000
stop-writes-on-bgsave-error yes
rdbcompression yes
rdbchecksum yes
dbfilename dump.rdb
dir {self.redis_data_dir}

# Replication
replica-serve-stale-data yes
replica-read-only yes

# Security
"""
        
        if self.redis_password:
            config_content += f"requirepass {self.redis_password}\n"
        
        config_content += """# Memory Management
maxmemory 256mb
maxmemory-policy allkeys-lru

# Append Only File
appendonly yes
appendfilename "appendonly.aof"
appendfsync everysec
no-appendfsync-on-rewrite no
auto-aof-rewrite-percentage 100
auto-aof-rewrite-min-size 64mb

# Lua scripting
lua-time-limit 5000

# Slow log
slowlog-log-slower-than 10000
slowlog-max-len 128

# Event notification
notify-keyspace-events ""

# Advanced config
hash-max-ziplist-entries 512
hash-max-ziplist-value 64
list-max-ziplist-size -2
list-compress-depth 0
set-max-intset-entries 512
zset-max-ziplist-entries 128
zset-max-ziplist-value 64
hll-sparse-max-bytes 3000
stream-node-max-bytes 4096
stream-node-max-entries 100
activerehashing yes
client-output-buffer-limit normal 0 0 0
client-output-buffer-limit replica 256mb 64mb 60
client-output-buffer-limit pubsub 32mb 8mb 60
hz 10
dynamic-hz yes
aof-rewrite-incremental-fsync yes
rdb-save-incremental-fsync yes
"""
        
        # Create data directory
        os.makedirs(self.redis_data_dir, exist_ok=True)
        
        # Write config file
        with open(self.redis_config_file, 'w') as f:
            f.write(config_content)
        
        print(f"✅ Redis configuration created: {self.redis_config_file}")
        return self.redis_config_file
    
    def check_redis_installed(self) -> bool:
        """Check if Redis is installed on the system."""
        try:
            result = subprocess.run(['redis-server', '--version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                print(f"✅ Redis found: {result.stdout.strip()}")
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
        
        print("❌ Redis not found. Please install Redis first.")
        return False
    
    def install_redis(self) -> bool:
        """Install Redis if not present."""
        print("🔧 Attempting to install Redis...")
        
        # Detect OS and install Redis
        import platform
        system = platform.system().lower()
        
        try:
            if system == "darwin":  # macOS
                print("📦 Installing Redis on macOS...")
                subprocess.run(['brew', 'install', 'redis'], check=True)
                return True
            elif system == "linux":
                print("📦 Installing Redis on Linux...")
                # Try different package managers
                for package_manager in ['apt-get', 'yum', 'dnf']:
                    try:
                        if package_manager == 'apt-get':
                            subprocess.run(['sudo', 'apt-get', 'update'], check=True)
                            subprocess.run(['sudo', 'apt-get', 'install', '-y', 'redis-server'], check=True)
                        else:
                            subprocess.run(['sudo', package_manager, 'install', '-y', 'redis'], check=True)
                        return True
                    except subprocess.CalledProcessError:
                        continue
            else:
                print(f"❌ Automatic installation not supported for {system}")
                print("Please install Redis manually: https://redis.io/download")
                return False
        except Exception as e:
            print(f"❌ Failed to install Redis: {e}")
            return False
    
    def start_redis_server(self) -> bool:
        """Start the Redis server."""
        if self.redis_process and self.redis_process.poll() is None:
            print("✅ Redis server is already running")
            return True
        
        # Create configuration
        config_file = self.create_redis_config()
        
        # Start Redis server
        try:
            cmd = ['redis-server', config_file]
            self.redis_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Wait a moment for server to start
            time.sleep(2)
            
            # Check if process is still running
            if self.redis_process.poll() is None:
                print(f"✅ Redis server started on {self.redis_host}:{self.redis_port}")
                print(f"📁 Data directory: {self.redis_data_dir}")
                print(f"📄 Config file: {config_file}")
                print(f"📝 Log file: {self.redis_log_file}")
                return True
            else:
                stdout, stderr = self.redis_process.communicate()
                print(f"❌ Failed to start Redis server:")
                print(f"STDOUT: {stdout}")
                print(f"STDERR: {stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Error starting Redis server: {e}")
            return False
    
    def stop_redis_server(self) -> bool:
        """Stop the Redis server."""
        if self.redis_process and self.redis_process.poll() is None:
            try:
                self.redis_process.terminate()
                self.redis_process.wait(timeout=10)
                print("✅ Redis server stopped")
                return True
            except subprocess.TimeoutExpired:
                self.redis_process.kill()
                print("⚠️ Redis server force killed")
                return True
            except Exception as e:
                print(f"❌ Error stopping Redis server: {e}")
                return False
        else:
            print("ℹ️ Redis server is not running")
            return True
    
    def check_redis_connection(self) -> bool:
        """Check if Redis server is accessible."""
        try:
            import redis
            r = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                password=self.redis_password,
                socket_connect_timeout=5,
                socket_timeout=5
            )
            r.ping()
            print("✅ Redis connection successful")
            return True
        except Exception as e:
            print(f"❌ Redis connection failed: {e}")
            return False
    
    def get_redis_info(self) -> Dict[str, Any]:
        """Get Redis server information."""
        try:
            import redis
            r = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                password=self.redis_password,
                socket_connect_timeout=5,
                socket_timeout=5
            )
            info = r.info()
            return {
                'version': info.get('redis_version'),
                'uptime': info.get('uptime_in_seconds'),
                'connected_clients': info.get('connected_clients'),
                'used_memory': info.get('used_memory_human'),
                'total_commands_processed': info.get('total_commands_processed'),
                'keyspace_hits': info.get('keyspace_hits'),
                'keyspace_misses': info.get('keyspace_misses')
            }
        except Exception as e:
            print(f"❌ Error getting Redis info: {e}")
            return {}
    
    def setup_cache_keyspaces(self) -> bool:
        """Setup initial cache keyspaces and test data."""
        try:
            import redis
            r = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                password=self.redis_password,
                socket_connect_timeout=5,
                socket_timeout=5
            )
            
            # Test cache prefixes
            test_data = {
                'agent:test': 'agent_cache_test',
                'llm:rag:test': 'llm_cache_test',
                'embedding:test': 'embedding_cache_test'
            }
            
            for key, value in test_data.items():
                r.setex(key, 300, value)  # 5 minute TTL
            
            print("✅ Cache keyspaces initialized")
            return True
        except Exception as e:
            print(f"❌ Error setting up cache keyspaces: {e}")
            return False

def main():
    """Main function to manage Redis server."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Redis Server Manager for Agentic RAG')
    parser.add_argument('action', choices=['start', 'stop', 'restart', 'status', 'install', 'setup'],
                       help='Action to perform')
    parser.add_argument('--config', help='Custom Redis config file')
    parser.add_argument('--host', help='Redis host')
    parser.add_argument('--port', type=int, help='Redis port')
    parser.add_argument('--password', help='Redis password')
    
    args = parser.parse_args()
    
    # Initialize manager
    manager = RedisServerManager()
    
    # Override settings if provided
    if args.config:
        manager.redis_config_file = args.config
    if args.host:
        manager.redis_host = args.host
    if args.port:
        manager.redis_port = args.port
    if args.password:
        manager.redis_password = args.password
    
    try:
        if args.action == 'install':
            if not manager.check_redis_installed():
                manager.install_redis()
        
        elif args.action == 'setup':
            print("🔧 Setting up Redis server...")
            manager.create_redis_config()
            if manager.check_redis_connection():
                manager.setup_cache_keyspaces()
        
        elif args.action == 'start':
            print("🚀 Starting Redis server...")
            if not manager.check_redis_installed():
                print("❌ Redis not installed. Run 'python redis_server.py install' first.")
                return
            
            if manager.start_redis_server():
                time.sleep(1)  # Wait for server to fully start
                if manager.check_redis_connection():
                    manager.setup_cache_keyspaces()
                    info = manager.get_redis_info()
                    if info:
                        print(f"📊 Redis Info: {json.dumps(info, indent=2)}")
        
        elif args.action == 'stop':
            print("🛑 Stopping Redis server...")
            manager.stop_redis_server()
        
        elif args.action == 'restart':
            print("🔄 Restarting Redis server...")
            manager.stop_redis_server()
            time.sleep(2)
            if manager.start_redis_server():
                time.sleep(1)
                manager.check_redis_connection()
        
        elif args.action == 'status':
            print("📊 Redis server status...")
            if manager.check_redis_connection():
                info = manager.get_redis_info()
                if info:
                    print(f"📊 Redis Info: {json.dumps(info, indent=2)}")
            else:
                print("❌ Redis server is not accessible")
    
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
        if manager.redis_process and manager.redis_process.poll() is None:
            manager.stop_redis_server()
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
