"""
FastAPI Chat Endpoints for Intelligent Multi-Index Search with Banking RAG
"""

import json
import asyncio
from typing import Dict, List, Any, Optional
from datetime import datetime
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from loguru import logger

from app.services.agent_service import AgentService
from app.services.mcp_client import MCPClient
from app.services.ollama_client import OllamaClient
from app.core.config import get_settings
from banking_rag_system import BankingRAGSystem
from langgraph_orchestrator import get_orchestrator


# Pydantic models for API
class ChatMessage(BaseModel):
    """Chat message model"""
    message: str = Field(..., description="User message", min_length=1, max_length=2000)
    conversation_id: Optional[str] = Field(None, description="Conversation ID for context")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")


class ChatResponse(BaseModel):
    """Chat response model"""
    content: str = Field(..., description="Response content")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Search result sources")
    reasoning: Optional[str] = Field(None, description="AI reasoning explanation")
    follow_up_suggestions: List[str] = Field(default_factory=list, description="Follow-up question suggestions")
    conversation_id: str = Field(..., description="Conversation ID")
    timestamp: str = Field(..., description="Response timestamp")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Response metadata")


class SearchRequest(BaseModel):
    """Direct search request model"""
    query: str = Field(..., description="Search query", min_length=1, max_length=1000)
    indices: Optional[List[str]] = Field(None, description="Specific indices to search")
    filters: Optional[Dict[str, Any]] = Field(None, description="Search filters")
    size: int = Field(10, description="Number of results", ge=1, le=100)
    search_type: Optional[str] = Field("hybrid", description="Search type: keyword, semantic, hybrid")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    services: Dict[str, str]
    version: str = "1.0.0"


# Router setup
router = APIRouter(prefix="/api/v1", tags=["chat"])

# Global variables for service instances
agent_service: Optional[AgentService] = None
mcp_client: Optional[MCPClient] = None
ollama_client: Optional[OllamaClient] = None
banking_rag: Optional[BankingRAGSystem] = None
orchestrator = None

# WebSocket connection manager
class ConnectionManager:
    """Manages WebSocket connections"""
    
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.conversation_contexts: Dict[str, Dict[str, Any]] = {}
    
    async def connect(self, websocket: WebSocket, client_id: str):
        """Accept WebSocket connection"""
        await websocket.accept()
        self.active_connections[client_id] = websocket
        self.conversation_contexts[client_id] = {
            "connected_at": datetime.now().isoformat(),
            "message_count": 0
        }
        logger.info(f"WebSocket client {client_id} connected")
    
    def disconnect(self, client_id: str):
        """Remove WebSocket connection"""
        if client_id in self.active_connections:
            del self.active_connections[client_id]
        if client_id in self.conversation_contexts:
            del self.conversation_contexts[client_id]
        logger.info(f"WebSocket client {client_id} disconnected")
    
    async def send_personal_message(self, message: Dict[str, Any], client_id: str):
        """Send message to specific client"""
        if client_id in self.active_connections:
            websocket = self.active_connections[client_id]
            try:
                await websocket.send_text(json.dumps(message))
            except Exception as e:
                logger.error(f"Error sending message to {client_id}: {e}")
                self.disconnect(client_id)
    
    async def broadcast(self, message: Dict[str, Any]):
        """Broadcast message to all connected clients"""
        disconnected_clients = []
        for client_id, websocket in self.active_connections.items():
            try:
                await websocket.send_text(json.dumps(message))
            except Exception as e:
                logger.error(f"Error broadcasting to {client_id}: {e}")
                disconnected_clients.append(client_id)
        
        # Clean up disconnected clients
        for client_id in disconnected_clients:
            self.disconnect(client_id)


manager = ConnectionManager()


# Dependency to get services
async def get_agent_service() -> AgentService:
    """Get agent service instance"""
    global agent_service
    if not agent_service:
        raise HTTPException(status_code=503, detail="Agent service not initialized")
    return agent_service


async def get_mcp_client() -> MCPClient:
    """Get MCP client instance"""
    global mcp_client
    if not mcp_client:
        raise HTTPException(status_code=503, detail="MCP client not initialized")
    return mcp_client


async def get_ollama_client() -> OllamaClient:
    """Get Ollama client instance"""
    global ollama_client
    if not ollama_client:
        raise HTTPException(status_code=503, detail="Ollama client not initialized")
    return ollama_client


async def get_banking_rag() -> BankingRAGSystem:
    """Get banking RAG system instance"""
    global banking_rag
    if banking_rag is None:
        banking_rag = BankingRAGSystem()
        await banking_rag.initialize()
    return banking_rag


async def get_orchestrator():
    """Get LangGraph orchestrator instance"""
    global orchestrator
    if orchestrator is None:
        orchestrator = get_orchestrator()
    return orchestrator


# Initialize services
async def initialize_services():
    """Initialize all services"""
    global agent_service, mcp_client, ollama_client
    
    try:
        settings = get_settings()
        
        # Initialize MCP client
        mcp_client = MCPClient(settings.mcp_server_url)
        await mcp_client.connect()
        
        # Initialize Ollama client
        ollama_client = OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model
        )
        await ollama_client.test_connection()
        
        # Initialize agent service
        agent_service = AgentService(mcp_client, ollama_client)
        
        logger.info("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise


# REST API Endpoints

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatMessage,
    agent: AgentService = Depends(get_agent_service),
    banking_rag: BankingRAGSystem = Depends(get_banking_rag)
) -> ChatResponse:
    """
    Process chat message and return intelligent response with Banking RAG support
    """
    try:
        logger.info(f"Processing chat message: {request.message[:100]}...")
        
        # Check if this is a banking RAG request
        if request.message.startswith("[Banking RAG]") or request.message.startswith("[RAG Mode]"):
            # Use banking RAG system
            query = request.message.replace("[Banking RAG]", "").replace("[RAG Mode]", "").strip()
            response = await banking_rag.process_query(query)
            
            return ChatResponse(
                content=response["answer"],
                sources=response.get("sources", []),
                reasoning=response.get("reasoning", ""),
                follow_up_suggestions=response.get("follow_up_suggestions", []),
                conversation_id=request.conversation_id or f"rag_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                timestamp=datetime.now().isoformat(),
                metadata={
                    "mode": "banking_rag",
                    "confidence": response.get("confidence", 0.0),
                    "query_type": response.get("query_type", "unknown"),
                    **response.get("metadata", {})
                }
            )
        
        # Use standard agent processing
        response = await agent.process_message(request.message)
        
        # Generate conversation ID if not provided
        conversation_id = request.conversation_id or f"conv_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return ChatResponse(
            content=response["content"],
            sources=response["sources"],
            reasoning=response.get("reasoning", ""),
            follow_up_suggestions=response["follow_up_suggestions"],
            conversation_id=conversation_id,
            timestamp=datetime.now().isoformat(),
            metadata=response["metadata"]
        )
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")


@router.post("/search")
async def direct_search_endpoint(
    request: SearchRequest,
    mcp: MCPClient = Depends(get_mcp_client)
):
    """
    Direct search endpoint for advanced users
    """
    try:
        logger.info(f"Direct search: {request.query}")
        
        # Use default indices if not specified
        indices = request.indices or ["customer_data_v2", "transactional_history_v2"]
        
        # Execute search based on type
        if request.search_type == "semantic":
            results = await mcp.semantic_search(
                query=request.query,
                indices=indices,
                size=request.size
            )
        else:
            results = await mcp.search_multi_index(
                query=request.query,
                indices=indices,
                filters=request.filters,
                size=request.size
            )
        
        return {
            "query": request.query,
            "search_type": request.search_type,
            "indices": indices,
            "results": [
                {
                    "index": result.index,
                    "document_id": result.document_id,
                    "score": result.score,
                    "source": result.source,
                    "highlights": result.highlights
                }
                for result in results
            ],
            "total_results": len(results),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in direct search: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@router.get("/conversation/{conversation_id}/history")
async def get_conversation_history(
    conversation_id: str,
    agent: AgentService = Depends(get_agent_service)
):
    """
    Get conversation history for a specific conversation
    """
    try:
        history = agent.get_conversation_history()
        return {
            "conversation_id": conversation_id,
            "history": history,
            "total_messages": len(history),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting conversation history: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get history: {str(e)}")


@router.delete("/conversation/{conversation_id}/history")
async def clear_conversation_history(
    conversation_id: str,
    agent: AgentService = Depends(get_agent_service)
):
    """
    Clear conversation history
    """
    try:
        agent.clear_conversation_history()
        return {
            "message": "Conversation history cleared",
            "conversation_id": conversation_id,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error clearing conversation history: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear history: {str(e)}")


@router.get("/indices")
async def get_available_indices(mcp: MCPClient = Depends(get_mcp_client)):
    """
    Get available Elasticsearch indices
    """
    try:
        # Get index mappings to determine available indices
        customer_mapping = await mcp.get_index_mapping("customer_data_v2")
        transaction_mapping = await mcp.get_index_mapping("transactional_history_v2")
        
        indices = []
        if customer_mapping:
            indices.append({
                "name": "customer_data_v2",
                "type": "customer_data",
                "fields": list(customer_mapping.get("mappings", {}).get("properties", {}).keys())
            })
        
        if transaction_mapping:
            indices.append({
                "name": "transactional_history_v2", 
                "type": "transaction_data",
                "fields": list(transaction_mapping.get("mappings", {}).get("properties", {}).keys())
            })
        
        return {
            "indices": indices,
            "total_count": len(indices),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting indices: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get indices: {str(e)}")


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    """
    try:
        services_status = {}
        
        # Check MCP client
        if mcp_client:
            try:
                await mcp_client.get_index_stats("customer_data_v2")
                services_status["mcp_client"] = "healthy"
            except:
                services_status["mcp_client"] = "unhealthy"
        else:
            services_status["mcp_client"] = "not_initialized"
        
        # Check Ollama client
        if ollama_client:
            try:
                await ollama_client.test_connection()
                services_status["ollama_client"] = "healthy"
            except:
                services_status["ollama_client"] = "unhealthy"
        else:
            services_status["ollama_client"] = "not_initialized"
        
        # Check agent service
        services_status["agent_service"] = "healthy" if agent_service else "not_initialized"
        
        overall_status = "healthy" if all(
            status == "healthy" for status in services_status.values()
        ) else "degraded"
        
        return HealthResponse(
            status=overall_status,
            timestamp=datetime.now().isoformat(),
            services=services_status
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now().isoformat(),
            services={"error": str(e)}
        )


# WebSocket endpoint
@router.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """
    WebSocket endpoint for real-time chat
    """
    await manager.connect(websocket, client_id)
    
    try:
        # Send welcome message
        await manager.send_personal_message({
            "type": "system",
            "content": "Connected to Intelligent Search Assistant",
            "timestamp": datetime.now().isoformat()
        }, client_id)
        
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            logger.info(f"WebSocket message from {client_id}: {message_data}")
            
            # Update context
            if client_id in manager.conversation_contexts:
                manager.conversation_contexts[client_id]["message_count"] += 1
                manager.conversation_contexts[client_id]["last_message"] = datetime.now().isoformat()
            
            # Send typing indicator
            await manager.send_personal_message({
                "type": "typing",
                "content": "Assistant is thinking...",
                "timestamp": datetime.now().isoformat()
            }, client_id)
            
            try:
                # Process message through agent or banking RAG
                message_text = message_data.get("message", "")
                
                if message_text.startswith("[Banking RAG]") or message_text.startswith("[RAG Mode]"):
                    # Use banking RAG system
                    if banking_rag:
                        query = message_text.replace("[Banking RAG]", "").replace("[RAG Mode]", "").strip()
                        response = await banking_rag.process_query(query)
                        
                        await manager.send_personal_message({
                            "type": "response",
                            "content": response["answer"],
                            "sources": response.get("sources", []),
                            "reasoning": response.get("reasoning", ""),
                            "follow_up_suggestions": response.get("follow_up_suggestions", []),
                            "metadata": {
                                "mode": "banking_rag",
                                "confidence": response.get("confidence", 0.0),
                                "query_type": response.get("query_type", "unknown")
                            },
                            "timestamp": datetime.now().isoformat()
                        }, client_id)
                    else:
                        await manager.send_personal_message({
                            "type": "error",
                            "content": "Banking RAG system not available",
                            "timestamp": datetime.now().isoformat()
                        }, client_id)
                elif agent_service:
                    response = await agent_service.process_message(message_text)
                    
                    # Send response
                    await manager.send_personal_message({
                        "type": "response",
                        "content": response["content"],
                        "sources": response["sources"],
                        "reasoning": response.get("reasoning", ""),
                        "follow_up_suggestions": response["follow_up_suggestions"],
                        "metadata": response["metadata"],
                        "timestamp": datetime.now().isoformat()
                    }, client_id)
                else:
                    await manager.send_personal_message({
                        "type": "error",
                        "content": "Agent service not available",
                        "timestamp": datetime.now().isoformat()
                    }, client_id)
                    
            except Exception as e:
                logger.error(f"Error processing WebSocket message: {e}")
                await manager.send_personal_message({
                    "type": "error",
                    "content": "Sorry, I encountered an error processing your message.",
                    "timestamp": datetime.now().isoformat()
                }, client_id)
    
    except WebSocketDisconnect:
        manager.disconnect(client_id)
        logger.info(f"WebSocket client {client_id} disconnected")
    except Exception as e:
        logger.error(f"WebSocket error for client {client_id}: {e}")
        manager.disconnect(client_id)


# Streaming response endpoint
@router.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatMessage,
    agent: AgentService = Depends(get_agent_service)
):
    """
    Streaming chat endpoint for real-time responses
    """
    async def generate_stream():
        try:
            # Send initial response
            yield f"data: {json.dumps({'type': 'start', 'timestamp': datetime.now().isoformat()})}\n\n"
            
            # Process message
            response = await agent.process_message(request.message)
            
            # Stream the response content word by word
            words = response["content"].split()
            for i, word in enumerate(words):
                chunk = {
                    "type": "content",
                    "word": word,
                    "position": i,
                    "timestamp": datetime.now().isoformat()
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(0.05)  # Small delay for streaming effect
            
            # Send sources and metadata
            final_data = {
                "type": "complete",
                "sources": response["sources"],
                "reasoning": response.get("reasoning", ""),
                "follow_up_suggestions": response["follow_up_suggestions"],
                "metadata": response["metadata"],
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(final_data)}\n\n"
            
        except Exception as e:
            error_data = {
                "type": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )