#!/usr/bin/env python3
"""
Ultra-Fast Search API Server
Provides REST endpoints for searching customer and transaction data across any fields
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, List, Optional, Union
import uvicorn
import json
from ultra_fast_search_engine import UltraFastSearchEngine, SearchResult

# Initialize FastAPI app
app = FastAPI(
    title="Ultra-Fast Search API",
    description="High-performance search API for customer and transaction data",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize search engine
search_engine = UltraFastSearchEngine()

# Pydantic models
class SearchRequest(BaseModel):
    query: str
    index_type: str = "both"  # "customer", "transaction", or "both"
    limit: int = 20

class FieldSearchRequest(BaseModel):
    field: str
    value: str
    index_type: str = "both"
    limit: int = 20

class AdvancedSearchRequest(BaseModel):
    filters: Dict[str, Any]
    limit: int = 20

class SearchResponse(BaseModel):
    success: bool
    operation: str
    count: int
    data: List[Dict[str, Any]]
    execution_time: float
    total_hits: Optional[int] = None
    error: Optional[str] = None

def convert_search_result(result: SearchResult) -> SearchResponse:
    """Convert SearchResult to SearchResponse"""
    return SearchResponse(
        success=result.success,
        operation=result.operation,
        count=result.count,
        data=result.data,
        execution_time=result.execution_time,
        total_hits=result.total_hits,
        error=result.error
    )

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Ultra-Fast Search API",
        "version": "1.0.0",
        "endpoints": {
            "universal_search": "/search",
            "quick_search": "/search/quick",
            "field_search": "/search/field",
            "advanced_search": "/search/advanced",
            "health_check": "/health"
        },
        "features": [
            "Universal search across all fields",
            "Intelligent query optimization",
            "Concurrent multi-index search",
            "Field-specific search",
            "Advanced filtering",
            "No timeout issues"
        ]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test a simple search to verify connectivity
        result = search_engine.quick_search("test", limit=1)
        return {
            "status": "healthy",
            "search_engine": "operational",
            "last_test_time": result.execution_time,
            "indices_accessible": result.success
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.post("/search", response_model=SearchResponse)
async def universal_search(request: SearchRequest):
    """
    Universal search across any field in customer and transaction data
    
    - **query**: Search term (can be name, ID, email, phone, amount, etc.)
    - **index_type**: "customer", "transaction", or "both" (default: "both")
    - **limit**: Maximum number of results (default: 20)
    """
    try:
        result = search_engine.universal_search(
            query=request.query,
            index_type=request.index_type,
            limit=request.limit
        )
        return convert_search_result(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search/quick", response_model=SearchResponse)
async def quick_search(
    q: str = Query(..., description="Search query"),
    limit: int = Query(10, description="Maximum number of results")
):
    """
    Ultra-quick search with minimal timeout
    
    - **q**: Search query
    - **limit**: Maximum number of results (default: 10)
    """
    try:
        result = search_engine.quick_search(query=q, limit=limit)
        return convert_search_result(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/field", response_model=SearchResponse)
async def field_search(request: FieldSearchRequest):
    """
    Search by specific field for maximum precision
    
    - **field**: Field name (e.g., "customer_name", "email", "amount")
    - **value**: Field value to search for
    - **index_type**: "customer", "transaction", or "both" (default: "both")
    - **limit**: Maximum number of results (default: 20)
    """
    try:
        result = search_engine.search_by_field(
            field=request.field,
            value=request.value,
            index_type=request.index_type,
            limit=request.limit
        )
        return convert_search_result(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/advanced", response_model=SearchResponse)
async def advanced_search(request: AdvancedSearchRequest):
    """
    Advanced search with multiple filters
    
    - **filters**: Dictionary of field-value pairs for filtering
    - **limit**: Maximum number of results (default: 20)
    
    Example filters:
    ```json
    {
        "customer_name": "john",
        "amount": {"gte": 1000, "lte": 5000},
        "email": "gmail.com"
    }
    ```
    """
    try:
        result = search_engine.advanced_search(
            filters=request.filters,
            limit=request.limit
        )
        return convert_search_result(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search/customers", response_model=SearchResponse)
async def search_customers(
    q: str = Query(..., description="Search query"),
    limit: int = Query(20, description="Maximum number of results")
):
    """
    Search only in customer data
    
    - **q**: Search query
    - **limit**: Maximum number of results (default: 20)
    """
    try:
        result = search_engine.universal_search(
            query=q,
            index_type="customer",
            limit=limit
        )
        return convert_search_result(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search/transactions", response_model=SearchResponse)
async def search_transactions(
    q: str = Query(..., description="Search query"),
    limit: int = Query(20, description="Maximum number of results")
):
    """
    Search only in transaction data
    
    - **q**: Search query
    - **limit**: Maximum number of results (default: 20)
    """
    try:
        result = search_engine.universal_search(
            query=q,
            index_type="transaction",
            limit=limit
        )
        return convert_search_result(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search/suggest")
async def search_suggestions(
    q: str = Query(..., description="Partial query for suggestions"),
    limit: int = Query(5, description="Maximum number of suggestions")
):
    """
    Get search suggestions based on partial query
    """
    try:
        # Get quick results and extract unique values for suggestions
        result = search_engine.quick_search(query=q, limit=limit * 2)
        
        suggestions = []
        if result.success and result.data:
            # Extract potential search terms from results
            for item in result.data[:limit]:
                if isinstance(item, dict):
                    # Look for text fields that might contain suggestions
                    for key, value in item.items():
                        if isinstance(value, str) and q.lower() in value.lower():
                            if value not in suggestions and len(suggestions) < limit:
                                suggestions.append(value)
        
        return {
            "query": q,
            "suggestions": suggestions,
            "count": len(suggestions)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/indices/info")
async def get_indices_info():
    """Get information about available indices"""
    return {
        "customer_index": search_engine.customer_index,
        "transaction_index": search_engine.transaction_index,
        "supported_patterns": [
            "customer_data*",
            "transactional_history*"
        ],
        "search_capabilities": [
            "Universal field search",
            "Pattern matching",
            "Exact matches",
            "Fuzzy search",
            "Range queries",
            "Multi-field search"
        ]
    }

if __name__ == "__main__":
    print("🚀 Starting Ultra-Fast Search API Server...")
    print("📊 Features:")
    print("   • Universal search across all fields")
    print("   • Intelligent query optimization")
    print("   • Concurrent multi-index search")
    print("   • Field-specific search")
    print("   • Advanced filtering")
    print("   • No timeout issues")
    print()
    print("🌐 API Endpoints:")
    print("   • POST /search - Universal search")
    print("   • GET /search/quick - Quick search")
    print("   • POST /search/field - Field-specific search")
    print("   • POST /search/advanced - Advanced filtering")
    print("   • GET /search/customers - Customer-only search")
    print("   • GET /search/transactions - Transaction-only search")
    print("   • GET /search/suggest - Search suggestions")
    print("   • GET /health - Health check")
    print()
    
    uvicorn.run(
        "search_api_server:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )