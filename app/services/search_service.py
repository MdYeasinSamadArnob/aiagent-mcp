"""Intelligent Multi-Index Search Service
Coordinates between MCP client and Ollama for smart search decisions
"""
import asyncio
import json
import time
import uuid
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import logging
import sys
import os

from ..core.config import get_settings
from ..utils.exceptions import (
    SearchError, InvalidQueryError, IndexNotFoundError, 
    SearchTimeoutError, SearchExecutionError, AIError
)
from .mcp_client import MCPClient, SearchResult
from .ollama_client import OllamaClient

# Add the parent directory to sys.path to import banking_rag_system
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from banking_rag_system import BankingRAGSystem


class SearchStrategy(Enum):
    """Search strategy types"""
    SINGLE_INDEX = "single_index"
    MULTI_INDEX = "multi_index"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    AGGREGATED = "aggregated"


class SearchPriority(Enum):
    """Search priority levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SearchContext:
    """Context for search operations"""
    user_query: str
    user_intent: str
    search_strategy: SearchStrategy
    target_indices: List[str]
    filters: Dict[str, Any]
    aggregations: Dict[str, Any]
    priority: SearchPriority
    timeout_seconds: float
    max_results: int
    include_metadata: bool
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()


@dataclass
class SearchInsight:
    """Insights from search analysis"""
    confidence_score: float
    suggested_indices: List[str]
    query_complexity: str  # simple, moderate, complex
    estimated_results: int
    search_tips: List[str]
    alternative_queries: List[str]
    data_quality_score: float
    relevance_factors: List[str]


@dataclass
class EnhancedSearchResult:
    """Enhanced search result with AI insights"""
    results: List[SearchResult]
    total_hits: int
    search_time_ms: float
    strategy_used: SearchStrategy
    indices_searched: List[str]
    insights: SearchInsight
    aggregations: Dict[str, Any]
    suggestions: List[str]
    metadata: Dict[str, Any]
    session_id: Optional[str] = None


class SearchService:
    """Intelligent multi-index search service with banking RAG integration"""
    
    def __init__(self, mcp_client: MCPClient, ollama_client: OllamaClient):
        self.mcp_client = mcp_client
        self.ollama_client = ollama_client
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Generate unique service ID for logging
        self.service_id = str(uuid.uuid4())[:8]
        
        # Log service initialization
        self.logger.info("Search service initializing", extra={
            'search_service_id': self.service_id,
            'phase': 'initialization',
            'component': 'search_service'
        })
        
        # Initialize Banking RAG System
        try:
            self.banking_rag = BankingRAGSystem()
            self.logger.info("Banking RAG System initialized successfully", extra={
                'search_service_id': self.service_id,
                'component': 'banking_rag',
                'status': 'success'
            })
        except Exception as e:
            self.logger.error(f"Failed to initialize Banking RAG System: {e}", extra={
                'search_service_id': self.service_id,
                'component': 'banking_rag',
                'status': 'failed',
                'error': str(e)
            })
            self.banking_rag = None
        
        # Search configuration
        self.default_indices = ["customer_data_v2", "transactional_history_v2"]
        self.max_concurrent_searches = 5
        self.default_timeout = 30.0
        self.cache_ttl = 300  # 5 minutes
        
        # Banking-specific configuration
        self.banking_keywords = [
            'account', 'transaction', 'balance', 'payment', 'transfer', 'loan', 
            'credit', 'debit', 'customer', 'banking', 'financial', 'money',
            'deposit', 'withdrawal', 'interest', 'mortgage', 'investment'
        ]
        
        # Performance tracking
        self.search_stats = {
            'total_searches': 0,
            'successful_searches': 0,
            'failed_searches': 0,
            'average_response_time': 0.0,
            'cache_hits': 0,
            'rag_queries': 0,
            'rag_success_rate': 0.0,
            'total_search_time': 0.0,
            'average_search_time': 0.0,
            'last_search_time': None
        }
        
        # Search cache (simple in-memory cache)
        self._search_cache: Dict[str, Tuple[EnhancedSearchResult, datetime]] = {}
    
    def _is_banking_query(self, query: str) -> bool:
        """Determine if query is banking-related"""
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.banking_keywords)
    
    async def intelligent_search(
        self,
        query: str,
        indices: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_results: int = 50,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        priority: SearchPriority = SearchPriority.MEDIUM
    ) -> EnhancedSearchResult:
        """
        Perform intelligent search with AI-driven strategy selection and banking RAG integration
        """
        operation_id = str(uuid.uuid4())[:8]
        start_time = datetime.utcnow()
        
        self.logger.info("Intelligent search starting", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'query': query,
            'indices': indices,
            'max_results': max_results,
            'priority': priority.value,
            'session_id': session_id,
            'user_id': user_id,
            'phase': 'start'
        })
        
        try:
            # Check if this is a banking query and RAG system is available
            is_banking_query = self._is_banking_query(query)
            self.logger.debug("Banking query check completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'is_banking_query': is_banking_query,
                'rag_available': self.banking_rag is not None
            })
            
            if self.banking_rag and is_banking_query:
                try:
                    self.logger.info("Processing banking query with RAG system", extra={
                        'search_service_id': self.service_id,
                        'operation_id': operation_id,
                        'phase': 'banking_rag_processing'
                    })
                    
                    # Use Banking RAG System for banking-specific queries
                    rag_result = await self._process_banking_query(
                        query, indices, filters, max_results, session_id, user_id
                    )
                    if rag_result:
                        self.search_stats['rag_queries'] += 1
                        search_time = (datetime.utcnow() - start_time).total_seconds() * 1000
                        self._update_search_stats(True, search_time)
                        
                        self.logger.info("Banking RAG search completed successfully", extra={
                            'search_service_id': self.service_id,
                            'operation_id': operation_id,
                            'results_count': rag_result.total_hits,
                            'search_time_ms': search_time,
                            'phase': 'completed'
                        })
                        
                        return rag_result
                except Exception as e:
                    self.logger.warning(f"Banking RAG processing failed, falling back to standard search: {e}", extra={
                        'search_service_id': self.service_id,
                        'operation_id': operation_id,
                        'error': str(e),
                        'phase': 'rag_fallback'
                    })
            
            # Standard search processing
            self.logger.info("Starting standard search processing", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'phase': 'standard_search'
            })
            
            # Analyze query and determine search strategy
            search_context = await self._analyze_search_context(
                query, indices, filters, max_results, session_id, user_id, priority
            )
            
            self.logger.debug("Search context analysis completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'strategy': search_context.search_strategy.value,
                'target_indices': search_context.target_indices,
                'timeout': search_context.timeout_seconds
            })
            
            # Check cache first
            cache_key = self._generate_cache_key(search_context)
            cached_result = self._get_cached_result(cache_key)
            if cached_result:
                self.search_stats['cache_hits'] += 1
                self.logger.info("Cache hit - returning cached result", extra={
                    'search_service_id': self.service_id,
                    'operation_id': operation_id,
                    'cache_key': cache_key,
                    'phase': 'cache_hit'
                })
                return cached_result
            
            # Execute search based on strategy
            self.logger.info("Executing search strategy", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'strategy': search_context.search_strategy.value,
                'phase': 'execution'
            })
            
            result = await self._execute_search_strategy(search_context)
            
            self.logger.debug("Search execution completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'raw_results_count': len(result)
            })
            
            # Enhance results with AI insights
            enhanced_result = await self._enhance_search_results(result, search_context)
            
            # Cache the result
            self._cache_result(cache_key, enhanced_result)
            
            # Update statistics
            search_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            self._update_search_stats(True, search_time)
            
            self.logger.info("Intelligent search completed successfully", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query': query,
                'strategy': search_context.search_strategy.value,
                'indices': search_context.target_indices,
                'results_count': enhanced_result.total_hits,
                'search_time_ms': search_time,
                'session_id': session_id,
                'phase': 'completed'
            })
            
            return enhanced_result
            
        except Exception as e:
            search_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            self._update_search_stats(False, search_time)
            
            self.logger.error("Intelligent search failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query': query,
                'error': str(e),
                'search_time_ms': search_time,
                'session_id': session_id,
                'phase': 'error'
            })
            
            if isinstance(e, SearchError):
                raise
            else:
                raise SearchExecutionError(
                    query=query,
                    indices=indices or self.default_indices,
                    message=f"Search execution failed: {str(e)}",
                    cause=e
                )
    
    async def _process_banking_query(
        self,
        query: str,
        indices: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        max_results: int,
        session_id: Optional[str],
        user_id: Optional[str]
    ) -> Optional[EnhancedSearchResult]:
        """Process banking query using RAG system"""
        try:
            # Generate optimized query using RAG system
            rag_response = await self.banking_rag.process_query(query)
            
            if not rag_response or not rag_response.get('search_queries'):
                return None
            
            # Execute searches with generated queries
            all_results = []
            search_metadata = {
                'rag_generated_queries': rag_response['search_queries'],
                'banking_context': rag_response.get('context', {}),
                'confidence_score': rag_response.get('confidence', 0.0)
            }
            
            for search_query in rag_response['search_queries'][:3]:  # Limit to top 3 queries
                try:
                    # Execute search with generated query
                    search_results = await self.mcp_client.search(
                        query=search_query,
                        indices=indices or self.default_indices,
                        filters=filters,
                        size=max_results // len(rag_response['search_queries'])
                    )
                    all_results.extend(search_results.results)
                except Exception as e:
                    self.logger.warning(f"RAG search query failed: {search_query}, error: {e}")
                    continue
            
            if not all_results:
                return None
            
            # Create enhanced result
            insights = SearchInsight(
                confidence_score=rag_response.get('confidence', 0.8),
                suggested_indices=indices or self.default_indices,
                query_complexity='banking_optimized',
                estimated_results=len(all_results),
                search_tips=rag_response.get('tips', []),
                alternative_queries=rag_response.get('alternative_queries', []),
                data_quality_score=0.9,
                relevance_factors=['banking_domain', 'rag_optimized']
            )
            
            return EnhancedSearchResult(
                results=all_results[:max_results],
                total_hits=len(all_results),
                search_time_ms=0.0,  # Will be calculated by caller
                strategy_used=SearchStrategy.HYBRID,
                indices_searched=indices or self.default_indices,
                insights=insights,
                aggregations={},
                suggestions=rag_response.get('suggestions', []),
                metadata=search_metadata,
                session_id=session_id
            )
            
        except Exception as e:
            self.logger.error(f"Banking RAG processing failed: {e}")
            return None

    async def _analyze_search_context(
        self,
        query: str,
        indices: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        max_results: int,
        session_id: Optional[str],
        user_id: Optional[str],
        priority: SearchPriority
    ) -> SearchContext:
        """Analyze search context and determine optimal strategy"""
        
        operation_id = str(uuid.uuid4())[:8]
        start_time = datetime.utcnow()
        
        self.logger.info("Starting search context analysis", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'query': query,
            'indices': indices,
            'priority': priority.value,
            'phase': 'analysis_start'
        })
        
        try:
            # Use Ollama to analyze the query
            analysis_result = await self.ollama_client.analyze_query(query)
            
            self.logger.debug("Query analysis completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query_type': analysis_result.get('query_type'),
                'complexity': analysis_result.get('complexity'),
                'entities': analysis_result.get('entities', [])
            })
            
            # Determine search strategy based on analysis
            search_strategy = self._determine_search_strategy(analysis_result, query)
            
            # Select target indices
            target_indices = await self._select_target_indices(
                query, analysis_result, indices
            )
            
            # Generate filters and aggregations
            enhanced_filters = self._enhance_filters(filters, analysis_result)
            aggregations = self._generate_aggregations(analysis_result, search_strategy)
            
            # Determine timeout based on priority and complexity
            timeout = self._calculate_timeout(priority, search_strategy)
            
            context = SearchContext(
                user_query=query,
                user_intent=analysis_result.get('intent', 'general_search'),
                search_strategy=search_strategy,
                target_indices=target_indices,
                filters=enhanced_filters,
                aggregations=aggregations,
                priority=priority,
                timeout_seconds=timeout,
                max_results=max_results,
                include_metadata=True,
                session_id=session_id,
                user_id=user_id
            )
            
            analysis_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            self.logger.info("Search context analysis completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query': query,
                'strategy': search_strategy.value,
                'target_indices': target_indices,
                'timeout_seconds': timeout,
                'analysis_time_ms': analysis_time,
                'phase': 'analysis_completed'
            })
            
            return context
            
        except Exception as e:
            analysis_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            self.logger.error("Search context analysis failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query': query,
                'error': str(e),
                'analysis_time_ms': analysis_time,
                'phase': 'analysis_error'
            })
            
            # Fallback to simple strategy
            self.logger.warning("Falling back to basic search strategy", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'phase': 'fallback'
            })
            
            return SearchContext(
                user_query=query,
                user_intent='general_search',
                search_strategy=SearchStrategy.MULTI_INDEX,
                target_indices=indices or self.default_indices,
                filters=filters or {},
                aggregations={},
                priority=priority,
                timeout_seconds=self.default_timeout,
                max_results=max_results,
                include_metadata=True,
                session_id=session_id,
                user_id=user_id
            )
    
    def _determine_search_strategy(self, analysis_result: Dict[str, Any], query: str) -> SearchStrategy:
        """Determine optimal search strategy based on query analysis"""
        
        query_type = analysis_result.get('query_type', 'general')
        complexity = analysis_result.get('complexity', 'moderate')
        entities = analysis_result.get('entities', [])
        
        # Strategy selection logic
        if query_type == 'semantic' or 'meaning' in query.lower():
            return SearchStrategy.SEMANTIC
        elif query_type == 'aggregation' or any(word in query.lower() for word in ['count', 'sum', 'average', 'total']):
            return SearchStrategy.AGGREGATED
        elif len(entities) > 3 or complexity == 'complex':
            return SearchStrategy.HYBRID
        elif analysis_result.get('single_index_sufficient', False):
            return SearchStrategy.SINGLE_INDEX
        else:
            return SearchStrategy.MULTI_INDEX
    
    async def _select_target_indices(
        self,
        query: str,
        analysis_result: Dict[str, Any],
        provided_indices: Optional[List[str]]
    ) -> List[str]:
        """Select optimal target indices for search"""
        
        if provided_indices:
            return provided_indices
        
        # Get available indices
        try:
            available_indices = await self.mcp_client.get_available_indices()
        except Exception as e:
            self.logger.warning(f"Failed to get available indices: {e}")
            available_indices = self.default_indices
        
        # Use AI to suggest best indices
        suggested_indices = analysis_result.get('suggested_indices', [])
        
        # Filter to only available indices
        target_indices = []
        for index in suggested_indices:
            if index in available_indices:
                target_indices.append(index)
        
        # Fallback to default indices if none suggested or available
        if not target_indices:
            target_indices = [idx for idx in self.default_indices if idx in available_indices]
        
        # Ensure we have at least one index
        if not target_indices and available_indices:
            target_indices = available_indices[:2]  # Use first two available
        
        return target_indices or self.default_indices
    
    def _enhance_filters(self, base_filters: Optional[Dict[str, Any]], analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """Enhance filters based on AI analysis"""
        
        filters = base_filters.copy() if base_filters else {}
        
        # Add time-based filters if temporal entities detected
        temporal_entities = analysis_result.get('temporal_entities', [])
        if temporal_entities:
            # Add date range filters based on detected time references
            for entity in temporal_entities:
                if entity.get('type') == 'date_range':
                    filters['date_range'] = {
                        'gte': entity.get('start_date'),
                        'lte': entity.get('end_date')
                    }
        
        # Add entity-based filters
        entities = analysis_result.get('entities', [])
        for entity in entities:
            entity_type = entity.get('type')
            entity_value = entity.get('value')
            
            if entity_type == 'customer_id':
                filters['customer_id'] = entity_value
            elif entity_type == 'product_category':
                filters['category'] = entity_value
            elif entity_type == 'status':
                filters['status'] = entity_value
        
        return filters
    
    def _generate_aggregations(self, analysis_result: Dict[str, Any], strategy: SearchStrategy) -> Dict[str, Any]:
        """Generate aggregations based on analysis and strategy"""
        
        aggregations = {}
        
        if strategy == SearchStrategy.AGGREGATED:
            # Add common aggregations for analytical queries
            aggregations.update({
                'total_count': {'value_count': {'field': '_id'}},
                'date_histogram': {
                    'date_histogram': {
                        'field': 'timestamp',
                        'calendar_interval': 'day'
                    }
                }
            })
        
        # Add aggregations based on detected entities
        entities = analysis_result.get('entities', [])
        for entity in entities:
            if entity.get('type') == 'category':
                aggregations['category_breakdown'] = {
                    'terms': {'field': 'category.keyword', 'size': 10}
                }
            elif entity.get('type') == 'status':
                aggregations['status_distribution'] = {
                    'terms': {'field': 'status.keyword', 'size': 5}
                }
        
        return aggregations
    
    def _calculate_timeout(self, priority: SearchPriority, strategy: SearchStrategy) -> float:
        """Calculate timeout based on priority and strategy complexity"""
        
        base_timeout = self.default_timeout
        
        # Adjust based on priority
        priority_multipliers = {
            SearchPriority.LOW: 0.5,
            SearchPriority.MEDIUM: 1.0,
            SearchPriority.HIGH: 1.5,
            SearchPriority.CRITICAL: 2.0
        }
        
        # Adjust based on strategy complexity
        strategy_multipliers = {
            SearchStrategy.SINGLE_INDEX: 0.7,
            SearchStrategy.MULTI_INDEX: 1.0,
            SearchStrategy.SEMANTIC: 1.3,
            SearchStrategy.HYBRID: 1.5,
            SearchStrategy.AGGREGATED: 1.2
        }
        
        timeout = base_timeout * priority_multipliers[priority] * strategy_multipliers[strategy]
        return min(timeout, 120.0)  # Cap at 2 minutes
    
    async def _execute_search_strategy(self, context: SearchContext) -> List[SearchResult]:
        """Execute search based on selected strategy"""
        
        operation_id = str(uuid.uuid4())[:8]
        start_time = datetime.utcnow()
        
        self.logger.info("Executing search strategy", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'strategy': context.search_strategy.value,
            'target_indices': context.target_indices,
            'query': context.user_query,
            'phase': 'strategy_execution_start'
        })
        
        try:
            if context.search_strategy == SearchStrategy.SINGLE_INDEX:
                results = await self._execute_single_index_search(context)
            elif context.search_strategy == SearchStrategy.MULTI_INDEX:
                results = await self._execute_multi_index_search(context)
            elif context.search_strategy == SearchStrategy.SEMANTIC:
                results = await self._execute_semantic_search(context)
            elif context.search_strategy == SearchStrategy.HYBRID:
                results = await self._execute_hybrid_search(context)
            elif context.search_strategy == SearchStrategy.AGGREGATED:
                results = await self._execute_aggregated_search(context)
            else:
                # Fallback to multi-index search
                self.logger.warning("Unknown search strategy, falling back to multi-index", extra={
                    'search_service_id': self.service_id,
                    'operation_id': operation_id,
                    'strategy': context.search_strategy.value,
                    'phase': 'strategy_fallback'
                })
                results = await self._execute_multi_index_search(context)
            
            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            self.logger.info("Search strategy execution completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'strategy': context.search_strategy.value,
                'results_count': len(results),
                'execution_time_ms': execution_time,
                'phase': 'strategy_execution_completed'
            })
            
            return results
            
        except Exception as e:
            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            self.logger.error("Search strategy execution failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'strategy': context.search_strategy.value,
                'error': str(e),
                'execution_time_ms': execution_time,
                'phase': 'strategy_execution_error'
            })
            
            raise SearchExecutionError(
                query=context.user_query,
                indices=context.target_indices,
                message=f"Strategy execution failed: {str(e)}",
                cause=e
            )
    
    async def _execute_single_index_search(self, context: SearchContext) -> List[SearchResult]:
        """Execute single index search"""
        
        target_index = context.target_indices[0] if context.target_indices else self.default_indices[0]
        
        return await self.mcp_client.search_documents(
            query=context.user_query,
            indices=[target_index],
            filters=context.filters,
            max_results=context.max_results,
            timeout=context.timeout_seconds
        )
    
    async def _execute_multi_index_search(self, context: SearchContext) -> List[SearchResult]:
        """Execute multi-index search"""
        
        return await self.mcp_client.search_multi_index(
            query=context.user_query,
            indices=context.target_indices,
            filters=context.filters,
            max_results=context.max_results,
            timeout=context.timeout_seconds
        )
    
    async def _execute_semantic_search(self, context: SearchContext) -> List[SearchResult]:
        """Execute semantic search"""
        
        return await self.mcp_client.semantic_search(
            query=context.user_query,
            indices=context.target_indices,
            filters=context.filters,
            max_results=context.max_results,
            timeout=context.timeout_seconds
        )
    
    async def _execute_hybrid_search(self, context: SearchContext) -> List[SearchResult]:
        """Execute hybrid search combining multiple strategies"""
        
        # Execute both keyword and semantic searches concurrently
        keyword_task = self._execute_multi_index_search(context)
        semantic_task = self._execute_semantic_search(context)
        
        keyword_results, semantic_results = await asyncio.gather(
            keyword_task, semantic_task, return_exceptions=True
        )
        
        # Handle exceptions
        if isinstance(keyword_results, Exception):
            keyword_results = []
        if isinstance(semantic_results, Exception):
            semantic_results = []
        
        # Merge and deduplicate results
        return self._merge_search_results(keyword_results, semantic_results, context.max_results)
    
    async def _execute_aggregated_search(self, context: SearchContext) -> List[SearchResult]:
        """Execute aggregated search"""
        
        return await self.mcp_client.aggregate_data(
            query=context.user_query,
            indices=context.target_indices,
            aggregations=context.aggregations,
            filters=context.filters,
            timeout=context.timeout_seconds
        )
    
    def _merge_search_results(self, results1: List[SearchResult], results2: List[SearchResult], max_results: int) -> List[SearchResult]:
        """Merge and deduplicate search results"""
        
        seen_ids = set()
        merged_results = []
        
        # Combine results with deduplication
        all_results = list(results1) + list(results2)
        
        for result in all_results:
            result_id = result.document.get('_id') or result.document.get('id')
            if result_id and result_id not in seen_ids:
                seen_ids.add(result_id)
                merged_results.append(result)
            elif not result_id:  # No ID available, include anyway
                merged_results.append(result)
            
            if len(merged_results) >= max_results:
                break
        
        # Sort by relevance score
        merged_results.sort(key=lambda x: x.score, reverse=True)
        
        return merged_results[:max_results]
    
    async def _enhance_search_results(self, results: List[SearchResult], context: SearchContext) -> EnhancedSearchResult:
        """Enhance search results with AI insights"""
        
        operation_id = str(uuid.uuid4())[:8]
        start_time = datetime.utcnow()
        
        self.logger.info("Starting search results enhancement", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'raw_results_count': len(results),
            'query': context.user_query,
            'phase': 'enhancement_start'
        })
        
        try:
            if not results:
                self.logger.info("No results to enhance", extra={
                    'search_service_id': self.service_id,
                    'operation_id': operation_id,
                    'phase': 'no_results'
                })
                
                # Fallback insights for empty results
                insights = SearchInsight(
                    confidence_score=0.0,
                    suggested_indices=context.target_indices,
                    query_complexity='simple',
                    estimated_results=0,
                    search_tips=['Try using different keywords', 'Check spelling', 'Use broader terms'],
                    alternative_queries=[],
                    data_quality_score=0.5,
                    relevance_factors=[]
                )
                
                return EnhancedSearchResult(
                    results=[],
                    total_hits=0,
                    search_time_ms=0.0,
                    strategy_used=context.search_strategy,
                    indices_searched=context.target_indices,
                    insights=insights,
                    aggregations=context.aggregations,
                    suggestions=['Try using different keywords', 'Check spelling', 'Use broader terms'],
                    metadata={
                        'query': context.user_query,
                        'filters': context.filters,
                        'priority': context.priority.value,
                        'timestamp': context.timestamp.isoformat()
                    },
                    session_id=context.session_id
                )
            
            self.logger.debug("Processing search results for enhancement", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'results_count': len(results)
            })
            
            # Generate insights using Ollama
            try:
                self.logger.debug("Generating AI insights", extra={
                    'search_service_id': self.service_id,
                    'operation_id': operation_id,
                    'phase': 'ai_insights_generation'
                })
                
                insights_data = await self.ollama_client.generate_search_insights(
                    query=context.user_query,
                    results=[r.document for r in results],
                    strategy=context.search_strategy.value
                )
                
                insights = SearchInsight(
                    confidence_score=insights_data.get('confidence_score', 0.8),
                    suggested_indices=insights_data.get('suggested_indices', context.target_indices),
                    query_complexity=insights_data.get('query_complexity', 'moderate'),
                    estimated_results=insights_data.get('estimated_results', len(results)),
                    search_tips=insights_data.get('search_tips', []),
                    alternative_queries=insights_data.get('alternative_queries', []),
                    data_quality_score=insights_data.get('data_quality_score', 0.85),
                    relevance_factors=insights_data.get('relevance_factors', [])
                )
                
                suggestions = insights_data.get('suggestions', [])
                
                self.logger.debug("AI insights generated successfully", extra={
                    'search_service_id': self.service_id,
                    'operation_id': operation_id,
                    'confidence_score': insights.confidence_score,
                    'query_complexity': insights.query_complexity
                })
                
            except Exception as e:
                self.logger.warning("AI insights generation failed, using fallback", extra={
                    'search_service_id': self.service_id,
                    'operation_id': operation_id,
                    'error': str(e),
                    'phase': 'ai_insights_fallback'
                })
                
                # Fallback insights
                insights = SearchInsight(
                    confidence_score=0.7,
                    suggested_indices=context.target_indices,
                    query_complexity='moderate',
                    estimated_results=len(results),
                    search_tips=['Try using more specific keywords'],
                    alternative_queries=[],
                    data_quality_score=0.8,
                    relevance_factors=['keyword_match', 'document_freshness']
                )
                suggestions = ['Refine your search terms', 'Try related keywords']
            
            # Calculate enhancement time
            enhancement_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            enhanced_result = EnhancedSearchResult(
                results=results,
                total_hits=len(results),
                search_time_ms=0.0,  # Will be calculated by caller
                strategy_used=context.search_strategy,
                indices_searched=context.target_indices,
                insights=insights,
                aggregations=context.aggregations,
                suggestions=suggestions,
                metadata={
                    'query': context.user_query,
                    'filters': context.filters,
                    'priority': context.priority.value,
                    'timestamp': context.timestamp.isoformat(),
                    'enhancement_time_ms': enhancement_time
                },
                session_id=context.session_id
            )
            
            self.logger.info("Search results enhancement completed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query': context.user_query,
                'results_count': len(results),
                'total_hits': enhanced_result.total_hits,
                'enhancement_time_ms': enhancement_time,
                'confidence_score': insights.confidence_score,
                'phase': 'enhancement_completed'
            })
            
            return enhanced_result
            
        except Exception as e:
            enhancement_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            self.logger.error("Search results enhancement failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'query': context.user_query,
                'error': str(e),
                'enhancement_time_ms': enhancement_time,
                'phase': 'enhancement_error'
            })
            
            # Return basic enhanced result on error
            fallback_insights = SearchInsight(
                confidence_score=0.5,
                suggested_indices=context.target_indices,
                query_complexity='unknown',
                estimated_results=len(results),
                search_tips=['Enhancement failed - basic results returned'],
                alternative_queries=[],
                data_quality_score=0.6,
                relevance_factors=['error_fallback']
            )
            
            return EnhancedSearchResult(
                results=results,
                total_hits=len(results),
                search_time_ms=enhancement_time,
                strategy_used=context.search_strategy,
                indices_searched=context.target_indices,
                insights=fallback_insights,
                aggregations=context.aggregations,
                suggestions=['Enhancement failed', 'Basic results returned'],
                metadata={
                    'query': context.user_query,
                    'filters': context.filters,
                    'priority': context.priority.value,
                    'timestamp': context.timestamp.isoformat(),
                    'error': str(e)
                },
                session_id=context.session_id
            )
    
    def _generate_cache_key(self, context: SearchContext) -> str:
        """Generate cache key for search context"""
        
        key_data = {
            'query': context.user_query,
            'indices': sorted(context.target_indices),
            'filters': json.dumps(context.filters, sort_keys=True),
            'strategy': context.search_strategy.value,
            'max_results': context.max_results
        }
        
        return f"search:{hash(json.dumps(key_data, sort_keys=True))}"
    
    def _get_cached_result(self, cache_key: str) -> Optional[EnhancedSearchResult]:
        """Get cached search result if still valid"""
        
        if cache_key in self._search_cache:
            result, timestamp = self._search_cache[cache_key]
            if datetime.utcnow() - timestamp < timedelta(seconds=self.cache_ttl):
                return result
            else:
                # Remove expired cache entry
                del self._search_cache[cache_key]
        
        return None
    
    def _cache_result(self, cache_key: str, result: EnhancedSearchResult) -> None:
        """Cache search result with logging"""
        operation_id = str(uuid.uuid4())[:8]
        
        self.logger.debug("Caching search result", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'cache_key': cache_key,
            'results_count': result.total_hits,
            'phase': 'cache_store'
        })
        
        try:
            # Simple cache size management
            if len(self._search_cache) > 100:
                # Remove oldest entries
                oldest_keys = sorted(
                    self._search_cache.keys(),
                    key=lambda k: self._search_cache[k][1]
                )[:20]
                for key in oldest_keys:
                    del self._search_cache[key]
            
            self._search_cache[cache_key] = (result, datetime.utcnow())
            
            self.logger.debug("Search result cached successfully", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'cache_key': cache_key,
                'cache_size': len(self._search_cache)
            })
                
        except Exception as e:
            self.logger.warning("Failed to cache search result", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'cache_key': cache_key,
                'error': str(e)
            })
    
    def _update_search_stats(self, success: bool, search_time_ms: float) -> None:
        """
        Update search statistics with logging
        """
        operation_id = str(uuid.uuid4())[:8]
        
        self.logger.debug("Updating search statistics", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'success': success,
            'search_time_ms': search_time_ms,
            'phase': 'stats_update'
        })
        
        try:
            if success:
                self.search_stats['successful_searches'] += 1
                self.search_stats['total_search_time'] += search_time_ms
                
                # Update average search time
                if self.search_stats['successful_searches'] > 0:
                    self.search_stats['average_search_time'] = (
                        self.search_stats['total_search_time'] / 
                        self.search_stats['successful_searches']
                    )
            else:
                self.search_stats['failed_searches'] += 1
            
            self.search_stats['total_searches'] += 1
            self.search_stats['last_search_time'] = datetime.utcnow().isoformat()
            
            self.logger.debug("Search statistics updated successfully", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'total_searches': self.search_stats['total_searches'],
                'successful_searches': self.search_stats['successful_searches'],
                'failed_searches': self.search_stats['failed_searches'],
                'average_search_time': self.search_stats.get('average_search_time', 0)
            })
            
        except Exception as e:
            self.logger.error("Failed to update search statistics", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'error': str(e)
            })
    
    async def get_search_statistics(self) -> Dict[str, Any]:
        """Get search service statistics with logging"""
        operation_id = str(uuid.uuid4())[:8]
        
        self.logger.debug("Retrieving search statistics", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'phase': 'stats_retrieval'
        })
        
        try:
            stats = {
                **self.search_stats,
                'cache_size': len(self._search_cache),
                'success_rate': (
                    self.search_stats['successful_searches'] / 
                    max(self.search_stats['total_searches'], 1)
                ) * 100,
                'available_indices': await self.mcp_client.get_available_indices()
            }
            
            self.logger.debug("Search statistics retrieved successfully", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'total_searches': stats.get('total_searches', 0),
                'successful_searches': stats.get('successful_searches', 0),
                'cache_hits': stats.get('cache_hits', 0)
            })
            
            return stats
            
        except Exception as e:
            self.logger.error("Failed to retrieve search statistics", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'error': str(e)
            })
            return {}
    
    async def clear_cache(self) -> None:
        """
        Clear search cache with logging
        """
        operation_id = str(uuid.uuid4())[:8]
        cache_size_before = len(self._search_cache)
        
        self.logger.info("Clearing search cache", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'cache_size_before': cache_size_before,
            'phase': 'cache_clear'
        })
        
        try:
            self._search_cache.clear()
            
            self.logger.info("Search cache cleared successfully", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'cache_size_before': cache_size_before,
                'cache_size_after': len(self._search_cache)
            })
            
        except Exception as e:
            self.logger.error("Failed to clear search cache", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'error': str(e)
            })
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on search service with logging"""
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        self.logger.info("Starting search service health check", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'phase': 'health_check_start'
        })
        
        health_status = {
            'status': 'healthy',
            'service_id': self.service_id,
            'timestamp': datetime.utcnow().isoformat(),
            'components': {}
        }
        
        # Check MCP client
        try:
            await self.mcp_client.health_check()
            health_status['components']['mcp_client'] = 'healthy'
            
            self.logger.debug("MCP client health check passed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'component': 'mcp_client'
            })
        except Exception as e:
            health_status['components']['mcp_client'] = f'unhealthy: {str(e)}'
            health_status['status'] = 'degraded'
            
            self.logger.warning("MCP client health check failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'component': 'mcp_client',
                'error': str(e)
            })
        
        # Check Ollama client
        try:
            await self.ollama_client.health_check()
            health_status['components']['ollama_client'] = 'healthy'
            
            self.logger.debug("Ollama client health check passed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'component': 'ollama_client'
            })
        except Exception as e:
            health_status['components']['ollama_client'] = f'unhealthy: {str(e)}'
            health_status['status'] = 'degraded'
            
            self.logger.warning("Ollama client health check failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'component': 'ollama_client',
                'error': str(e)
            })
        
        # Add statistics
        try:
            health_status['statistics'] = await self.get_search_statistics()
        except Exception as e:
            self.logger.warning("Failed to get statistics for health check", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'error': str(e)
            })
        
        duration_ms = (time.time() - start_time) * 1000
        
        self.logger.info("Health check completed", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'status': health_status['status'],
            'duration_ms': duration_ms,
            'components_checked': len(health_status['components'])
        })
        
        return health_status
    
    async def cleanup(self) -> None:
        """
        Cleanup search service resources with logging
        """
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        self.logger.info("Starting search service cleanup", extra={
            'search_service_id': self.service_id,
            'operation_id': operation_id,
            'phase': 'cleanup_start'
        })
        
        try:
            # Clear cache
            await self.clear_cache()
            
            # Additional cleanup if needed
            if hasattr(self, 'banking_rag') and self.banking_rag:
                try:
                    # Cleanup Banking RAG resources if it has cleanup method
                    if hasattr(self.banking_rag, 'cleanup'):
                        await self.banking_rag.cleanup()
                        
                    self.logger.debug("Banking RAG cleanup completed", extra={
                        'search_service_id': self.service_id,
                        'operation_id': operation_id,
                        'component': 'banking_rag'
                    })
                except Exception as e:
                    self.logger.warning("Banking RAG cleanup failed", extra={
                        'search_service_id': self.service_id,
                        'operation_id': operation_id,
                        'component': 'banking_rag',
                        'error': str(e)
                    })
            
            duration_ms = (time.time() - start_time) * 1000
            
            self.logger.info("Search service cleanup completed successfully", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'duration_ms': duration_ms
            })
            
        except Exception as e:
            self.logger.error("Search service cleanup failed", extra={
                'search_service_id': self.service_id,
                'operation_id': operation_id,
                'error': str(e),
                'duration_ms': (time.time() - start_time) * 1000
            })