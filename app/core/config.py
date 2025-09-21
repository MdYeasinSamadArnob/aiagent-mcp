"""
Application configuration management
"""

from pydantic_settings import BaseSettings
from typing import List, Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Application Configuration
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    
    # Elasticsearch Configuration
    ELASTICSEARCH_HOST: str = "10.11.200.109"
    ELASTICSEARCH_PORT: int = 9200
    ELASTICSEARCH_SCHEME: str = "https"
    ELASTICSEARCH_USERNAME: str = "elastic"
    ELASTICSEARCH_PASSWORD: str = "123456"
    ELASTICSEARCH_VERIFY_CERTS: bool = False
    ELASTICSEARCH_SSL_SHOW_WARN: bool = False
    
    # Elasticsearch Indices
    ELASTICSEARCH_INDEX: str = "customer_data_v2"
    ELASTICSEARCH_RAG_INDEX: str = "transactional_history_v2"
    ELASTICSEARCH_CHAT_INDEX: str = "chat_sessions"
    ELASTICSEARCH_ANALYTICS_INDEX: str = "analytics_data"
    ELASTICSEARCH_INDICES: str = "customer_data_v2,transactional_history_v2"
    
    # Ollama Configuration
    OLLAMA_HOST: str = "10.11.200.109"
    OLLAMA_PORT: int = 11434
    OLLAMA_SCHEME: str = "http"
    OLLAMA_DEFAULT_MODEL: str = "qwen3-coder:latest"
    DYNAMIC_SEARCH_MODEL: str = "qwen3-coder:latest"
    OLLAMA_BASE_URL: str = "http://10.11.200.109:11434"
    
    # MCP Server Configuration
    MCP_SERVER_URL: str = "http://10.11.200.109:9999"
    MCP_ENDPOINT: str = "/mcp"
    MCP_SSE_ENDPOINT: str = "/mcp/sse"
    
    # Cache Configuration
    CACHE_DIR: str = "./cache"
    CACHE_FILE_DIR: str = "./cache/files"
    CACHE_DB_PATH: str = "./cache/cache.db"
    CACHE_SQLITE_PATH: str = "./cache/sqlite.db"
    CACHE_DEFAULT_TTL: int = 3600
    
    # Enhanced Query Configuration
    ENHANCED_QUERY: bool = True
    
    # Milvus Vector Database Configuration
    MILVUS_HOST: str = "10.11.200.109"
    MILVUS_PORT: int = 19530
    MILVUS_USER: str = ""
    MILVUS_PASSWORD: str = ""
    MILVUS_DB_NAME: str = "default"
    MILVUS_COLLECTION_NAME: str = "documents"
    VECTOR_STORE_BACKEND: str = "milvus"
    MILVUS_DIMENSION: int = 384
    
    # Audit Department Configuration
    AUDIT_MODE: bool = True
    DATA_PRIVACY_LEVEL: str = "audit_approved"
    ACCOUNT_ACCESS_ENABLED: bool = True
    AUDIT_LOGGING_ENABLED: bool = True
    COMPLIANCE_MODE: str = "audit_department"
    
    # Security Configuration
    SECURITY_MODE: str = "secure"
    ALLOWED_API_KEYS: str = "your-secret-key,your-api-key,test-key-123"
    
    @property
    def elasticsearch_indices_list(self) -> List[str]:
        """Get list of Elasticsearch indices"""
        return [idx.strip() for idx in self.ELASTICSEARCH_INDICES.split(",")]
    
    @property
    def allowed_api_keys_list(self) -> List[str]:
        """Get list of allowed API keys"""
        return [key.strip() for key in self.ALLOWED_API_KEYS.split(",")]
    
    @property
    def elasticsearch_url(self) -> str:
        """Get full Elasticsearch URL"""
        return f"{self.ELASTICSEARCH_SCHEME}://{self.ELASTICSEARCH_HOST}:{self.ELASTICSEARCH_PORT}"
    
    @property
    def mcp_full_url(self) -> str:
        """Get full MCP server URL"""
        return f"{self.MCP_SERVER_URL}{self.MCP_ENDPOINT}"
    
    @property
    def mcp_sse_full_url(self) -> str:
        """Get full MCP SSE URL"""
        return f"{self.MCP_SERVER_URL}{self.MCP_SSE_ENDPOINT}"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get application settings instance"""
    return settings