"""
Main FastAPI Application
"""
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from .core.config import get_settings
from .middleware.error_handler import (
    ErrorHandlingMiddleware,
    validation_exception_handler,
    http_exception_handler,
    app_exception_handler
)
from .middleware.monitoring import MonitoringMiddleware, HealthCheckService
from .utils.exceptions import BaseAppException
from .utils.logging import setup_logging, get_logger
from .api.chat import router as chat_router
from .api.endpoints.banking_rag import include_router as include_banking_rag_router
from .services.mcp_client import MCPClient
from .services.ollama_client import OllamaClient
from .services.agent_service import AgentService
from .services.search_service import SearchService
from langgraph_orchestrator import get_orchestrator


# Global service instances
mcp_client: MCPClient = None
ollama_client: OllamaClient = None
agent_service: AgentService = None
search_service: SearchService = None
health_service: HealthCheckService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    
    # Startup
    logger = get_logger(__name__)
    settings = get_settings()
    
    logger.info("Starting Elastic MCP Chat Application...")
    
    try:
        # Initialize services
        await initialize_services()
        
        # Register health checks
        await register_health_checks()
        
        logger.info("Application startup completed successfully")
        
        yield
        
    except Exception as exc:
        logger.error(f"Failed to start application: {exc}")
        raise
    
    finally:
        # Shutdown
        logger.info("Shutting down application...")
        await cleanup_services()
        logger.info("Application shutdown completed")


async def initialize_services():
    """Initialize all services"""
    
    global mcp_client, ollama_client, agent_service, search_service, health_service
    
    settings = get_settings()
    logger = get_logger(__name__)
    
    try:
        # Initialize MCP client
        logger.info("Initializing MCP client...")
        mcp_client = MCPClient(
            base_url=settings.MCP_SERVER_URL
        )
        await mcp_client.connect()
        
        # Initialize Ollama client
        logger.info("Initializing Ollama client...")
        ollama_client = OllamaClient(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_DEFAULT_MODEL
        )
        await ollama_client.initialize()
        
        # Initialize search service
        logger.info("Initializing search service...")
        search_service = SearchService(
            mcp_client=mcp_client,
            ollama_client=ollama_client
        )
        
        # Initialize agent service
        logger.info("Initializing agent service...")
        agent_service = AgentService(
            mcp_client=mcp_client,
            ollama_client=ollama_client
        )
        
        # Set global services in chat module
        from app.api import chat
        chat.agent_service = agent_service
        chat.mcp_client = mcp_client
        chat.ollama_client = ollama_client
        
        # Initialize health service
        health_service = HealthCheckService()
        
        logger.info("All services initialized successfully")
        
    except Exception as exc:
        logger.error(f"Failed to initialize services: {exc}")
        raise


async def register_health_checks():
    """Register health check functions"""
    
    global health_service, mcp_client, ollama_client
    
    async def check_mcp_server():
        """Check MCP server health"""
        try:
            if mcp_client and mcp_client.is_connected:
                # Try a simple request
                await mcp_client.get_indices()
                return {
                    'status': 'healthy',
                    'message': 'MCP server is responding',
                    'timestamp': get_current_timestamp()
                }
            else:
                return {
                    'status': 'unhealthy',
                    'message': 'MCP server is not connected',
                    'timestamp': get_current_timestamp()
                }
        except Exception as exc:
            return {
                'status': 'unhealthy',
                'message': f'MCP server check failed: {str(exc)}',
                'timestamp': get_current_timestamp()
            }
    
    async def check_ollama_service():
        """Check Ollama service health"""
        try:
            if ollama_client:
                await ollama_client.test_connection()
                return {
                    'status': 'healthy',
                    'message': 'Ollama service is responding',
                    'timestamp': get_current_timestamp()
                }
            else:
                return {
                    'status': 'unhealthy',
                    'message': 'Ollama client not initialized',
                    'timestamp': get_current_timestamp()
                }
        except Exception as exc:
            return {
                'status': 'unhealthy',
                'message': f'Ollama service check failed: {str(exc)}',
                'timestamp': get_current_timestamp()
            }
    
    async def check_elasticsearch():
        """Check Elasticsearch health via MCP"""
        try:
            if mcp_client and mcp_client.is_connected:
                # Get cluster health
                indices = await mcp_client.get_indices()
                return {
                    'status': 'healthy',
                    'message': f'Elasticsearch accessible with {len(indices)} indices',
                    'timestamp': get_current_timestamp(),
                    'details': {'index_count': len(indices)}
                }
            else:
                return {
                    'status': 'unhealthy',
                    'message': 'Cannot check Elasticsearch - MCP not connected',
                    'timestamp': get_current_timestamp()
                }
        except Exception as exc:
            return {
                'status': 'unhealthy',
                'message': f'Elasticsearch check failed: {str(exc)}',
                'timestamp': get_current_timestamp()
            }
    
    # Register checks
    health_service.register_check('mcp_server', check_mcp_server)
    health_service.register_check('ollama', check_ollama_service)
    health_service.register_check('elasticsearch', check_elasticsearch)


async def cleanup_services():
    """Cleanup services on shutdown"""
    
    global mcp_client, ollama_client, agent_service, search_service
    
    logger = get_logger(__name__)
    
    try:
        if agent_service:
            await agent_service.cleanup()
        
        if search_service:
            await search_service.cleanup()
        
        if mcp_client:
            await mcp_client.disconnect()
        
        if ollama_client:
            await ollama_client.cleanup()
            
    except Exception as exc:
        logger.error(f"Error during service cleanup: {exc}")


def get_current_timestamp():
    """Get current timestamp in ISO format"""
    from datetime import datetime
    return datetime.utcnow().isoformat()


# Dependency functions
def get_mcp_client() -> MCPClient:
    """Get MCP client instance"""
    if not mcp_client:
        raise HTTPException(status_code=503, detail="MCP client not available")
    return mcp_client


def get_ollama_client() -> OllamaClient:
    """Get Ollama client instance"""
    if not ollama_client:
        raise HTTPException(status_code=503, detail="Ollama client not available")
    return ollama_client


def get_agent_service() -> AgentService:
    """Get agent service instance"""
    if not agent_service:
        raise HTTPException(status_code=503, detail="Agent service not available")
    return agent_service


def get_search_service() -> SearchService:
    """Get search service instance"""
    if not search_service:
        raise HTTPException(status_code=503, detail="Search service not available")
    return search_service


def get_health_service() -> HealthCheckService:
    """Get health service instance"""
    if not health_service:
        raise HTTPException(status_code=503, detail="Health service not available")
    return health_service


# Create FastAPI application
def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    
    settings = get_settings()
    
    # Setup logging
    setup_logging(
        log_level=settings.LOG_LEVEL,
        log_dir="logs",
        enable_console=True,
        enable_file=True,
        enable_structured=True
    )
    
    # Create FastAPI app
    app = FastAPI(
        title="Elastic MCP Chat",
        description="Intelligent multi-index search with AI-powered decision making",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.DEBUG else None,
        redoc_url="/redoc" if settings.DEBUG else None
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Add monitoring middleware
    app.add_middleware(
        MonitoringMiddleware,
        enable_detailed_metrics=True
    )
    
    # Add error handling middleware
    app.add_middleware(
        ErrorHandlingMiddleware,
        debug=settings.DEBUG
    )
    
    # Add exception handlers
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(BaseAppException, app_exception_handler)
    
    # Include routers
    app.include_router(chat_router, tags=["chat"])
    
    # Include banking RAG router
    include_banking_rag_router(app)
    
    # Add health and monitoring endpoints
    @app.get("/health", tags=["monitoring"])
    async def health_check(health_service: HealthCheckService = Depends(get_health_service)):
        """Comprehensive health check"""
        try:
            health_status = await health_service.run_checks()
            status_code = 200 if health_status['status'] == 'healthy' else 503
            return JSONResponse(content=health_status, status_code=status_code)
        except Exception as exc:
            return JSONResponse(
                content={
                    'status': 'unhealthy',
                    'error': str(exc),
                    'timestamp': get_current_timestamp()
                },
                status_code=503
            )
    
    @app.get("/metrics", tags=["monitoring"])
    async def get_metrics():
        """Get application metrics"""
        try:
            # Get metrics from monitoring middleware
            for middleware in app.user_middleware:
                if isinstance(middleware.cls, type) and issubclass(middleware.cls, MonitoringMiddleware):
                    # Find the actual middleware instance
                    # This is a simplified approach - in production, you might want to store the reference
                    return {"message": "Metrics endpoint - implementation depends on middleware access pattern"}
            
            return {"error": "Monitoring middleware not found"}
        except Exception as exc:
            return JSONResponse(
                content={'error': str(exc)},
                status_code=500
            )
    
    @app.get("/", tags=["general"])
    async def root():
        """Root endpoint"""
        return {
            "message": "Elastic MCP Chat API",
            "version": "1.0.0",
            "status": "running",
            "docs": "/docs",
            "health": "/health"
        }
    
    # Mount static files
    try:
        app.mount("/static", StaticFiles(directory="app/static"), name="static")
    except Exception:
        # Static directory might not exist in development
        pass
    
    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    settings = get_settings()
    
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True
    )