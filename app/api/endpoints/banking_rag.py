"""
Banking RAG API endpoints with LangGraph orchestration
"""
import asyncio
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import json

from app.core.config import get_settings
from app.services.search_service import SearchPriority
from langgraph_orchestrator import get_orchestrator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/banking-rag", tags=["Banking RAG"])


class BankingQueryRequest(BaseModel):
    """Request model for banking queries"""
    query: str = Field(..., description="The banking query to process")
    session_id: Optional[str] = Field(None, description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier")
    priority: SearchPriority = Field(SearchPriority.MEDIUM, description="Query priority")
    context: Optional[Dict[str, Any]] = Field(None, description="Additional context")


class BankingQueryResponse(BaseModel):
    """Response model for banking queries"""
    success: bool
    query: str
    response: str
    confidence_score: float
    search_results: List[Dict[str, Any]]
    processing_time_seconds: float
    retry_count: int
    metadata: Dict[str, Any]
    error_message: Optional[str] = None


class HealthCheckResponse(BaseModel):
    """Health check response model"""
    status: str
    timestamp: str
    components: Dict[str, str]
    metrics: Dict[str, Any]


class MetricsResponse(BaseModel):
    """Metrics response model"""
    success_rate: float
    total_queries: int
    successful_queries: int
    failed_queries: int
    average_response_time: float
    average_confidence_score: float
    retry_rate: float
    banking_rag_usage: int
    timestamp: str


@router.post("/query", response_model=BankingQueryResponse)
async def process_banking_query(
    request: BankingQueryRequest,
    background_tasks: BackgroundTasks
) -> BankingQueryResponse:
    """
    Process a banking query using the complete RAG pipeline with LangGraph orchestration
    
    This endpoint provides:
    - Intelligent query analysis and processing
    - Banking-specific context extraction
    - Multi-query search execution
    - Result synthesis and quality validation
    - High success rate optimization (target: 90%+)
    """
    
    try:
        # Get orchestrator instance
        orchestrator = get_orchestrator()
        
        # Process query through LangGraph workflow
        result = await orchestrator.process_query(
            query=request.query,
            session_id=request.session_id,
            user_id=request.user_id,
            priority=request.priority
        )
        
        # Log query for analytics
        background_tasks.add_task(
            _log_query_analytics,
            request.query,
            result,
            request.session_id,
            request.user_id
        )
        
        return BankingQueryResponse(**result)
        
    except Exception as e:
        logger.error(f"Banking query processing failed: {e}", extra={
            "query": request.query,
            "session_id": request.session_id,
            "user_id": request.user_id
        })
        
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


@router.get("/stream-query")
async def stream_banking_query(
    query: str = Query(..., description="The banking query to process"),
    session_id: Optional[str] = Query(None, description="Session identifier"),
    user_id: Optional[str] = Query(None, description="User identifier"),
    priority: SearchPriority = Query(SearchPriority.MEDIUM, description="Query priority")
):
    """
    Stream banking query processing for real-time updates
    """
    
    async def generate_stream():
        try:
            orchestrator = get_orchestrator()
            
            # Send initial status
            yield f"data: {json.dumps({'status': 'started', 'message': 'Processing banking query...'})}\n\n"
            
            # Process query
            result = await orchestrator.process_query(
                query=query,
                session_id=session_id,
                user_id=user_id,
                priority=priority
            )
            
            # Send progress updates (simulated for demo)
            stages = [
                "Analyzing query intent...",
                "Extracting banking context...",
                "Generating search queries...",
                "Executing searches...",
                "Synthesizing results...",
                "Validating quality..."
            ]
            
            for i, stage in enumerate(stages):
                yield f"data: {json.dumps({'status': 'progress', 'stage': stage, 'progress': (i + 1) / len(stages) * 100})}\n\n"
                await asyncio.sleep(0.1)  # Small delay for demo
            
            # Send final result
            yield f"data: {json.dumps({'status': 'completed', 'result': result})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'status': 'error', 'error': str(e)})}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


@router.get("/health", response_model=HealthCheckResponse)
async def health_check() -> HealthCheckResponse:
    """
    Comprehensive health check for the banking RAG system
    """
    
    try:
        orchestrator = get_orchestrator()
        health_status = await orchestrator.health_check()
        
        return HealthCheckResponse(**health_status)
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        
        return HealthCheckResponse(
            status="unhealthy",
            timestamp=datetime.utcnow().isoformat(),
            components={"orchestrator": f"failed: {str(e)}"},
            metrics={}
        )


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    """
    Get performance metrics for the banking RAG system
    """
    
    try:
        orchestrator = get_orchestrator()
        metrics = await orchestrator.get_metrics()
        
        return MetricsResponse(**metrics)
        
    except Exception as e:
        logger.error(f"Metrics retrieval failed: {e}")
        
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve metrics: {str(e)}"
        )


@router.post("/validate-query")
async def validate_banking_query(
    query: str = Query(..., description="Query to validate"),
    check_banking_relevance: bool = Query(True, description="Check if query is banking-related")
) -> Dict[str, Any]:
    """
    Validate a banking query before processing
    """
    
    try:
        validation_result = {
            "valid": True,
            "query": query,
            "issues": [],
            "suggestions": [],
            "banking_relevance": 0.0,
            "estimated_complexity": "medium"
        }
        
        # Basic validation
        if not query or len(query.strip()) < 3:
            validation_result["valid"] = False
            validation_result["issues"].append("Query too short")
        
        if len(query) > 1000:
            validation_result["valid"] = False
            validation_result["issues"].append("Query too long")
        
        # Banking relevance check
        if check_banking_relevance:
            banking_terms = [
                "account", "balance", "transaction", "payment", "transfer",
                "deposit", "withdrawal", "loan", "credit", "debit",
                "customer", "bank", "financial", "money", "currency"
            ]
            
            query_lower = query.lower()
            relevance_score = sum(1 for term in banking_terms if term in query_lower) / len(banking_terms)
            validation_result["banking_relevance"] = relevance_score
            
            if relevance_score < 0.1:
                validation_result["suggestions"].append("Consider adding banking-specific terms for better results")
        
        # Complexity estimation
        if len(query.split()) > 20:
            validation_result["estimated_complexity"] = "high"
        elif len(query.split()) < 5:
            validation_result["estimated_complexity"] = "low"
        
        return validation_result
        
    except Exception as e:
        logger.error(f"Query validation failed: {e}")
        
        raise HTTPException(
            status_code=500,
            detail=f"Query validation failed: {str(e)}"
        )


@router.get("/query-suggestions")
async def get_query_suggestions(
    partial_query: str = Query(..., description="Partial query for suggestions"),
    limit: int = Query(5, description="Maximum number of suggestions")
) -> Dict[str, Any]:
    """
    Get query suggestions based on partial input
    """
    
    try:
        # Banking query templates and suggestions
        banking_suggestions = [
            "Show me my account balance",
            "Find transactions from last month",
            "What are my recent deposits?",
            "Search for payments to [merchant name]",
            "Show me all transfers above $1000",
            "Find my loan payment history",
            "What's my credit card balance?",
            "Show me pending transactions",
            "Find all international transfers",
            "What are my monthly fees?"
        ]
        
        # Filter suggestions based on partial query
        partial_lower = partial_query.lower()
        relevant_suggestions = [
            suggestion for suggestion in banking_suggestions
            if any(word in suggestion.lower() for word in partial_lower.split())
        ]
        
        # If no relevant suggestions, return popular ones
        if not relevant_suggestions:
            relevant_suggestions = banking_suggestions[:limit]
        
        return {
            "partial_query": partial_query,
            "suggestions": relevant_suggestions[:limit],
            "total_available": len(banking_suggestions)
        }
        
    except Exception as e:
        logger.error(f"Query suggestions failed: {e}")
        
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get query suggestions: {str(e)}"
        )


async def _log_query_analytics(
    query: str,
    result: Dict[str, Any],
    session_id: Optional[str],
    user_id: Optional[str]
):
    """
    Log query analytics for monitoring and improvement
    """
    
    try:
        analytics_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "query": query,
            "session_id": session_id,
            "user_id": user_id,
            "success": result.get("success", False),
            "confidence_score": result.get("confidence_score", 0.0),
            "processing_time": result.get("processing_time_seconds", 0.0),
            "retry_count": result.get("retry_count", 0),
            "result_count": len(result.get("search_results", [])),
            "error_message": result.get("error_message")
        }
        
        # Log to file or database (implement as needed)
        logger.info("Query analytics", extra=analytics_data)
        
    except Exception as e:
        logger.error(f"Failed to log analytics: {e}")


# Add router to main application
def include_router(app):
    """Include the banking RAG router in the main application"""
    app.include_router(router)