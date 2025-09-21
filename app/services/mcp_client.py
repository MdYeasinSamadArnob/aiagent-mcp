"""
MCP (Model Context Protocol) Client for Elasticsearch
Handles communication with the Elasticsearch MCP server
"""

import asyncio
import json
import time
import uuid
from typing import Dict, List, Any, Optional
import httpx
from loguru import logger
from pydantic import BaseModel

from app.core.config import settings


class MCPRequest(BaseModel):
    """MCP request model"""
    method: str
    params: Dict[str, Any]
    id: Optional[str] = None


class MCPResponse(BaseModel):
    """MCP response model"""
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None
    id: Optional[str] = None


class SearchResult(BaseModel):
    """Search result model"""
    index: str
    document_id: str
    score: float
    source: Dict[str, Any]
    highlights: Optional[Dict[str, List[str]]] = None


class MCPClient:
    """MCP client for Elasticsearch operations"""
    
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.mcp_endpoint = f"{self.base_url}/mcp"
        self.sse_endpoint = f"{self.base_url}/mcp/sse"
        self.client = httpx.AsyncClient(timeout=30.0)
        self._connected = False
        self.client_id = str(uuid.uuid4())
        
        logger.info("🔌 MCP CLIENT INITIALIZED", extra={
            "mcp_client_id": self.client_id,
            "base_url": self.base_url,
            "mcp_endpoint": self.mcp_endpoint,
            "sse_endpoint": self.sse_endpoint,
            "timeout": 30.0,
            "phase": "initialization"
        })
        
    async def connect(self) -> bool:
        """Initialize connection to MCP server"""
        operation_id = str(uuid.uuid4())
        start_time = time.time()
        
        logger.info("🔗 MCP CONNECTION STARTING", extra={
            "mcp_client_id": self.client_id,
            "operation_id": operation_id,
            "base_url": self.base_url,
            "phase": "connection_start"
        })
        
        try:
            # Test connection
            logger.debug("🔍 MCP CONNECTION TEST", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "test_url": self.base_url,
                "phase": "connection_test"
            })
            
            response = await self.client.get(self.base_url)
            
            if response.status_code == 200:
                self._connected = True
                duration = time.time() - start_time
                
                logger.info("✅ MCP CONNECTION SUCCESSFUL", extra={
                    "mcp_client_id": self.client_id,
                    "operation_id": operation_id,
                    "base_url": self.base_url,
                    "status_code": response.status_code,
                    "duration_ms": round(duration * 1000, 2),
                    "phase": "connection_success"
                })
                return True
            else:
                duration = time.time() - start_time
                
                logger.error("❌ MCP CONNECTION FAILED", extra={
                    "mcp_client_id": self.client_id,
                    "operation_id": operation_id,
                    "base_url": self.base_url,
                    "status_code": response.status_code,
                    "response_text": response.text[:500] if hasattr(response, 'text') else None,
                    "duration_ms": round(duration * 1000, 2),
                    "phase": "connection_failed"
                })
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self._connected = False
            
            logger.error("💥 MCP CONNECTION ERROR", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "base_url": self.base_url,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_ms": round(duration * 1000, 2),
                "phase": "connection_error"
            })
            return False
    
    async def disconnect(self):
        """Close connection to MCP server"""
        operation_id = str(uuid.uuid4())
        
        logger.info("🔌 MCP DISCONNECTION STARTING", extra={
            "mcp_client_id": self.client_id,
            "operation_id": operation_id,
            "was_connected": self._connected,
            "phase": "disconnection_start"
        })
        
        try:
            await self.client.aclose()
            self._connected = False
            
            logger.info("✅ MCP DISCONNECTION SUCCESSFUL", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "phase": "disconnection_success"
            })
            
        except Exception as e:
            logger.error("💥 MCP DISCONNECTION ERROR", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "phase": "disconnection_error"
            })
            self._connected = False
    
    def is_connected(self) -> bool:
        """Check if connected to MCP server"""
        return self._connected
    
    async def _send_request(self, method: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Send request to MCP server"""
        operation_id = str(uuid.uuid4())
        start_time = time.time()
        
        logger.info("📤 MCP REQUEST STARTING", extra={
            "mcp_client_id": self.client_id,
            "operation_id": operation_id,
            "method": method,
            "params_keys": list(params.keys()) if params else [],
            "params_size": len(str(params)) if params else 0,
            "phase": "request_start"
        })
        
        if not self._connected:
            logger.warning("⚠️ MCP REQUEST ON DISCONNECTED CLIENT", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "method": method,
                "phase": "request_disconnected"
            })
            raise ConnectionError("MCP client not connected")
        
        request_data = {
            "jsonrpc": "2.0",
            "id": operation_id,
            "method": method,
            "params": params or {}
        }
        
        logger.debug("📋 MCP REQUEST PAYLOAD", extra={
            "mcp_client_id": self.client_id,
            "operation_id": operation_id,
            "method": method,
            "request_id": operation_id,
            "payload_size": len(json.dumps(request_data)),
            "phase": "request_payload"
        })
        
        try:
            response = await self.client.post(
                self.mcp_endpoint,
                json=request_data,
                headers={"Content-Type": "application/json"}
            )
            
            duration = time.time() - start_time
            
            logger.info("📥 MCP RESPONSE RECEIVED", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "method": method,
                "status_code": response.status_code,
                "response_size": len(response.content) if hasattr(response, 'content') else 0,
                "duration_ms": round(duration * 1000, 2),
                "phase": "response_received"
            })
            
            if response.status_code != 200:
                logger.error("❌ MCP REQUEST HTTP ERROR", extra={
                    "mcp_client_id": self.client_id,
                    "operation_id": operation_id,
                    "method": method,
                    "status_code": response.status_code,
                    "response_text": response.text[:500] if hasattr(response, 'text') else None,
                    "duration_ms": round(duration * 1000, 2),
                    "phase": "request_http_error"
                })
                raise Exception(f"HTTP {response.status_code}: {response.text}")
            
            result = response.json()
            
            if "error" in result:
                logger.error("❌ MCP REQUEST JSON-RPC ERROR", extra={
                    "mcp_client_id": self.client_id,
                    "operation_id": operation_id,
                    "method": method,
                    "error_code": result["error"].get("code"),
                    "error_message": result["error"].get("message"),
                    "duration_ms": round(duration * 1000, 2),
                    "phase": "request_jsonrpc_error"
                })
                raise Exception(f"MCP Error: {result['error']}")
            
            logger.info("✅ MCP REQUEST SUCCESSFUL", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "method": method,
                "result_keys": list(result.get("result", {}).keys()) if isinstance(result.get("result"), dict) else [],
                "result_size": len(str(result.get("result", {}))) if result.get("result") else 0,
                "duration_ms": round(duration * 1000, 2),
                "phase": "request_success"
            })
            
            return result.get("result", {})
            
        except Exception as e:
            duration = time.time() - start_time
            
            logger.error("💥 MCP REQUEST ERROR", extra={
                "mcp_client_id": self.client_id,
                "operation_id": operation_id,
                "method": method,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_ms": round(duration * 1000, 2),
                "phase": "request_error"
            })
            raise
    
    async def search_multi_index(
        self, 
        query: str, 
        indices: Optional[List[str]] = None,
        size: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search across multiple Elasticsearch indices
        
        Args:
            query: Search query string
            indices: List of indices to search (defaults to configured indices)
            size: Number of results to return
            filters: Additional filters to apply
            
        Returns:
            List of search results
        """
        if indices is None:
            indices = settings.elasticsearch_indices_list
        
        logger.info("MCP multi-index search started", extra={
            "mcp_operation": "search_multi_index",
            "query": query,
            "indices": indices,
            "size": size,
            "has_filters": bool(filters),
            "phase": "search_start"
        })
        
        params = {
            "query": query,
            "indices": indices,
            "size": size
        }
        
        if filters:
            params["filters"] = filters
            logger.debug("MCP search filters applied", extra={
                "mcp_operation": "search_multi_index",
                "filters": filters,
                "phase": "filters_applied"
            })
        
        logger.debug("MCP sending search request", extra={
            "mcp_operation": "search_multi_index",
            "params": params,
            "phase": "request_sending"
        })
        
        response = await self._send_request("search", params)
        
        if response.error:
            logger.error("MCP search failed", extra={
                "mcp_operation": "search_multi_index",
                "error": response.error,
                "query": query,
                "indices": indices,
                "phase": "search_error"
            })
            return []
        
        results = []
        if response.result and "hits" in response.result:
            hits_count = len(response.result["hits"])
            logger.info("MCP search processing results", extra={
                "mcp_operation": "search_multi_index",
                "hits_count": hits_count,
                "total_hits": response.result.get("total", {}).get("value", hits_count),
                "phase": "results_processing"
            })
            
            for i, hit in enumerate(response.result["hits"]):
                result = SearchResult(
                    index=hit.get("_index", ""),
                    document_id=hit.get("_id", ""),
                    score=hit.get("_score", 0.0),
                    source=hit.get("_source", {}),
                    highlights=hit.get("highlight")
                )
                results.append(result)
                
                logger.debug("MCP search result processed", extra={
                    "mcp_operation": "search_multi_index",
                    "result_index": i,
                    "document_id": result.document_id,
                    "index": result.index,
                    "score": result.score,
                    "phase": "result_processed"
                })
        else:
            logger.warning("MCP search returned no hits", extra={
                "mcp_operation": "search_multi_index",
                "query": query,
                "indices": indices,
                "phase": "no_results"
            })
        
        logger.info("🔍 MCP MULTI-INDEX SEARCH COMPLETED", extra={
            "mcp_client_id": self.client_id,
            "operation_id": operation_id,
            "method": "search_multi_index",
            "results_count": len(results),
            "query": query[:50] + "..." if len(query) > 50 else query,
            "indices": indices,
            "duration_ms": round((time.time() - start_time) * 1000, 2),
            "phase": "search_complete"
        })
        
        return results
    
    async def get_document(self, index: str, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific document by ID
        
        Args:
            index: Elasticsearch index name
            doc_id: Document ID
            
        Returns:
            Document data or None if not found
        """
        logger.info("MCP get document started", extra={
            "mcp_operation": "get_document",
            "index": index,
            "document_id": doc_id,
            "phase": "get_start"
        })
        
        params = {
            "index": index,
            "id": doc_id
        }
        
        logger.debug("MCP sending get document request", extra={
            "mcp_operation": "get_document",
            "params": params,
            "phase": "request_sending"
        })
        
        response = await self._send_request("get_document", params)
        
        if response.error:
            logger.error("MCP get document failed", extra={
                "mcp_operation": "get_document",
                "error": response.error,
                "index": index,
                "document_id": doc_id,
                "phase": "get_error"
            })
            return None
        
        result = response.result.get("_source") if response.result else None
        
        if result:
            logger.info("MCP document retrieved successfully", extra={
                "mcp_operation": "get_document",
                "index": index,
                "document_id": doc_id,
                "has_data": bool(result),
                "phase": "get_success"
            })
        else:
            logger.warning("MCP document not found", extra={
                "mcp_operation": "get_document",
                "index": index,
                "document_id": doc_id,
                "phase": "not_found"
            })
        
        return result
    
    async def aggregate_data(
        self, 
        index: str, 
        aggregations: Dict[str, Any],
        query: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Perform aggregations on Elasticsearch data
        
        Args:
            index: Elasticsearch index name
            aggregations: Aggregation configuration
            query: Optional query to filter data
            
        Returns:
            Aggregation results
        """
        params = {
            "index": index,
            "aggregations": aggregations
        }
        
        if query:
            params["query"] = query
        
        response = await self._send_request("aggregate", params)
        
        if response.error:
            logger.error(f"Aggregation error: {response.error}")
            return None
        
        return response.result.get("aggregations") if response.result else None
    
    async def semantic_search(
        self, 
        query: str, 
        indices: Optional[List[str]] = None,
        vector_field: str = "embedding",
        size: int = 10
    ) -> List[SearchResult]:
        """
        Perform semantic/vector search
        
        Args:
            query: Search query
            indices: List of indices to search
            vector_field: Name of the vector field
            size: Number of results
            
        Returns:
            List of search results
        """
        if indices is None:
            indices = settings.elasticsearch_indices_list
        
        logger.info("MCP semantic search started", extra={
            "mcp_operation": "semantic_search",
            "query": query,
            "indices": indices,
            "vector_field": vector_field,
            "size": size,
            "phase": "semantic_start"
        })
        
        params = {
            "query": query,
            "indices": indices,
            "vector_field": vector_field,
            "size": size,
            "search_type": "semantic"
        }
        
        logger.debug("MCP sending semantic search request", extra={
            "mcp_operation": "semantic_search",
            "params": params,
            "phase": "request_sending"
        })
        
        response = await self._send_request("semantic_search", params)
        
        if response.error:
            logger.error("MCP semantic search failed", extra={
                "mcp_operation": "semantic_search",
                "error": response.error,
                "query": query,
                "indices": indices,
                "vector_field": vector_field,
                "phase": "semantic_error"
            })
            return []
        
        results = []
        if response.result and "hits" in response.result:
            hits_count = len(response.result["hits"])
            logger.info("MCP semantic search processing results", extra={
                "mcp_operation": "semantic_search",
                "hits_count": hits_count,
                "total_hits": response.result.get("total", {}).get("value", hits_count),
                "phase": "results_processing"
            })
            
            for i, hit in enumerate(response.result["hits"]):
                result = SearchResult(
                    index=hit.get("_index", ""),
                    document_id=hit.get("_id", ""),
                    score=hit.get("_score", 0.0),
                    source=hit.get("_source", {}),
                    highlights=hit.get("highlight")
                )
                results.append(result)
                
                logger.debug("MCP semantic search result processed", extra={
                    "mcp_operation": "semantic_search",
                    "result_index": i,
                    "document_id": result.document_id,
                    "index": result.index,
                    "score": result.score,
                    "phase": "result_processed"
                })
        else:
            logger.warning("MCP semantic search returned no hits", extra={
                "mcp_operation": "semantic_search",
                "query": query,
                "indices": indices,
                "vector_field": vector_field,
                "phase": "no_results"
            })
        
        logger.info("MCP semantic search completed", extra={
            "mcp_operation": "semantic_search",
            "results_count": len(results),
            "query": query,
            "indices": indices,
            "vector_field": vector_field,
            "phase": "semantic_complete"
        })
        
        return results
    
    async def get_index_mapping(self, index: str) -> Optional[Dict[str, Any]]:
        """
        Get mapping for an Elasticsearch index
        
        Args:
            index: Index name
            
        Returns:
            Index mapping or None
        """
        params = {"index": index}
        
        response = await self._send_request("get_mapping", params)
        
        if response.error:
            logger.error(f"Get mapping error: {response.error}")
            return None
        
        return response.result
    
    async def get_index_stats(self, indices: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        """
        Get statistics for Elasticsearch indices
        
        Args:
            indices: List of indices (defaults to configured indices)
            
        Returns:
            Index statistics
        """
        if indices is None:
            indices = settings.elasticsearch_indices_list
        
        params = {"indices": indices}
        
        response = await self._send_request("get_stats", params)
        
        if response.error:
            logger.error(f"Get stats error: {response.error}")
            return None
        
        return response.result