"""
LangGraph Orchestrator for Banking RAG System
Manages the complete workflow from query processing to search execution
"""
import asyncio
import json
import logging
from typing import Dict, List, Optional, Any, Annotated
from typing_extensions import TypedDict
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum
import time
import uuid

from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from banking_rag_system import BankingRAGSystem
from app.services.search_service import SearchService, SearchPriority
from app.services.mcp_client import MCPClient
from app.services.ollama_client import OllamaClient
from app.core.config import get_settings


class WorkflowState(TypedDict):
    """State for the LangGraph workflow"""
    original_query: str
    processed_query: str
    banking_context: Dict[str, Any]
    search_queries: List[str]
    search_results: List[Dict[str, Any]]
    final_response: str
    confidence_score: float
    error_message: Optional[str]
    retry_count: int
    session_id: Optional[str]
    user_id: Optional[str]
    metadata: Dict[str, Any]


class WorkflowStage(Enum):
    """Workflow stages"""
    QUERY_ANALYSIS = "query_analysis"
    BANKING_CONTEXT = "banking_context"
    QUERY_GENERATION = "query_generation"
    SEARCH_EXECUTION = "search_execution"
    RESULT_SYNTHESIS = "result_synthesis"
    QUALITY_VALIDATION = "quality_validation"
    ERROR_HANDLING = "error_handling"


@dataclass
class WorkflowMetrics:
    """Metrics for workflow performance"""
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    average_response_time: float = 0.0
    average_confidence_score: float = 0.0
    retry_rate: float = 0.0
    banking_rag_usage: int = 0
    
    @property
    def success_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return (self.successful_queries / self.total_queries) * 100


class BankingRAGOrchestrator:
    """LangGraph orchestrator for banking RAG system"""
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = logging.getLogger(__name__)
        
        # Generate unique orchestrator ID for tracking
        self.orchestrator_id = str(uuid.uuid4())[:8]
        
        self.logger.info("🚀 ORCHESTRATOR STARTUP", extra={
            "orchestrator_id": self.orchestrator_id,
            "phase": "initialization",
            "action": "starting_orchestrator"
        })
        
        # Initialize components
        self.banking_rag = BankingRAGSystem()
        self.mcp_client = MCPClient()
        self.ollama_client = OllamaClient()
        self.search_service = SearchService(self.mcp_client, self.ollama_client)
        
        # Initialize LLM
        self.llm = ChatOllama(
            model="llama3.1:8b",
            temperature=0.1,
            base_url="http://localhost:11434"
        )
        
        self.logger.info("🔧 COMPONENTS INITIALIZED", extra={
            "orchestrator_id": self.orchestrator_id,
            "phase": "initialization",
            "components": ["banking_rag", "mcp_client", "ollama_client", "search_service", "llm"],
            "llm_model": "llama3.1:8b"
        })
        
        # Workflow configuration
        self.max_retries = 3
        self.confidence_threshold = 0.7
        self.quality_threshold = 0.8
        
        # Performance tracking
        self.metrics = WorkflowMetrics()
        
        # Build the workflow graph
        self.workflow = self._build_workflow()
        
        self.logger.info("✅ ORCHESTRATOR READY", extra={
            "orchestrator_id": self.orchestrator_id,
            "phase": "initialization",
            "status": "ready",
            "max_retries": self.max_retries,
            "confidence_threshold": self.confidence_threshold
        })
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        self.logger.info("🏗️ BUILDING WORKFLOW GRAPH", extra={
            "orchestrator_id": self.orchestrator_id,
            "phase": "workflow_construction",
            "action": "building_graph"
        })
        
        workflow = StateGraph(WorkflowState)
        
        # Add nodes
        nodes = [
            ("query_analysis", self._analyze_query),
            ("banking_context", self._extract_banking_context),
            ("query_generation", self._generate_search_queries),
            ("search_execution", self._execute_searches),
            ("result_synthesis", self._synthesize_results),
            ("quality_validation", self._validate_quality),
            ("error_handling", self._handle_errors)
        ]
        
        for node_name, node_func in nodes:
            workflow.add_node(node_name, node_func)
            self.logger.debug("📍 NODE ADDED", extra={
                "orchestrator_id": self.orchestrator_id,
                "phase": "workflow_construction",
                "node_name": node_name,
                "function": node_func.__name__
            })
        
        # Define edges
        workflow.set_entry_point("query_analysis")
        
        edges = [
            ("query_analysis", "banking_context"),
            ("banking_context", "query_generation"),
            ("query_generation", "search_execution"),
            ("search_execution", "result_synthesis"),
            ("result_synthesis", "quality_validation"),
            ("error_handling", END)
        ]
        
        for source, target in edges:
            workflow.add_edge(source, target)
            self.logger.debug("🔗 EDGE ADDED", extra={
                "orchestrator_id": self.orchestrator_id,
                "phase": "workflow_construction",
                "source": source,
                "target": target
            })
        
        # Conditional edges for quality validation
        workflow.add_conditional_edges(
            "quality_validation",
            self._should_retry,
            {
                "retry": "query_generation",
                "error": "error_handling",
                "success": END
            }
        )
        
        self.logger.info("✅ WORKFLOW GRAPH BUILT", extra={
            "orchestrator_id": self.orchestrator_id,
            "phase": "workflow_construction",
            "total_nodes": len(nodes),
            "total_edges": len(edges) + 1,  # +1 for conditional edge
            "entry_point": "query_analysis"
        })
        
        return workflow.compile()
    
    async def process_query(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        priority: SearchPriority = SearchPriority.MEDIUM
    ) -> Dict[str, Any]:
        """Process a query through the complete workflow"""
        
        start_time = datetime.utcnow()
        query_id = str(uuid.uuid4())[:8]
        
        self.logger.info("🎯 QUERY PROCESSING STARTED", extra={
            "orchestrator_id": self.orchestrator_id,
            "query_id": query_id,
            "phase": "query_processing",
            "action": "starting_workflow",
            "query": query,
            "session_id": session_id,
            "user_id": user_id,
            "priority": priority.value
        })
        
        # Initialize state
        initial_state = WorkflowState(
            original_query=query,
            processed_query="",
            banking_context={},
            search_queries=[],
            search_results=[],
            final_response="",
            confidence_score=0.0,
            error_message=None,
            retry_count=0,
            session_id=session_id,
            user_id=user_id,
            metadata={
                "start_time": start_time.isoformat(),
                "priority": priority.value,
                "workflow_version": "1.0",
                "query_id": query_id,
                "orchestrator_id": self.orchestrator_id
            }
        )
        
        self.logger.debug("📋 INITIAL STATE CREATED", extra={
            "orchestrator_id": self.orchestrator_id,
            "query_id": query_id,
            "phase": "query_processing",
            "state_keys": list(initial_state.keys()),
            "metadata": initial_state["metadata"]
        })
        
        try:
            # Execute workflow
            self.logger.info("🚀 EXECUTING WORKFLOW", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "phase": "workflow_execution",
                "action": "invoking_workflow"
            })
            
            final_state = await self.workflow.ainvoke(initial_state)
            
            # Calculate metrics
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            
            self.logger.info("⏱️ WORKFLOW COMPLETED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "phase": "workflow_execution",
                "processing_time_seconds": processing_time,
                "retry_count": final_state.get("retry_count", 0),
                "confidence_score": final_state.get("confidence_score", 0.0),
                "has_error": final_state.get("error_message") is not None
            })
            
            # Update metrics
            self.metrics.total_queries += 1
            if final_state.get("error_message") is None:
                self.metrics.successful_queries += 1
            else:
                self.metrics.failed_queries += 1
            
            # Update average metrics
            self._update_average_metrics(processing_time, final_state.get("confidence_score", 0.0))
            
            # Prepare response
            response = {
                "success": final_state.get("error_message") is None,
                "query": query,
                "response": final_state.get("final_response", ""),
                "confidence_score": final_state.get("confidence_score", 0.0),
                "search_results": final_state.get("search_results", []),
                "processing_time_seconds": processing_time,
                "retry_count": final_state.get("retry_count", 0),
                "metadata": final_state.get("metadata", {}),
                "error_message": final_state.get("error_message")
            }
            
            self.logger.info("✅ QUERY PROCESSING SUCCESS", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "phase": "query_processing",
                "success": response["success"],
                "confidence_score": response["confidence_score"],
                "processing_time": processing_time,
                "session_id": session_id,
                "results_count": len(response["search_results"])
            })
            
            return response
            
        except Exception as e:
            self.metrics.total_queries += 1
            self.metrics.failed_queries += 1
            
            error_response = {
                "success": False,
                "query": query,
                "response": "",
                "confidence_score": 0.0,
                "search_results": [],
                "processing_time_seconds": (datetime.utcnow() - start_time).total_seconds(),
                "retry_count": 0,
                "metadata": initial_state["metadata"],
                "error_message": f"Workflow execution failed: {str(e)}"
            }
            
            self.logger.error("❌ QUERY PROCESSING FAILED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "phase": "query_processing",
                "error": str(e),
                "error_type": type(e).__name__,
                "session_id": session_id,
                "processing_time": error_response["processing_time_seconds"]
            })
            
            return error_response
    
    async def _analyze_query(self, state: WorkflowState) -> WorkflowState:
        """Analyze the input query"""
        
        query_id = state["metadata"].get("query_id", "unknown")
        
        self.logger.info("🔍 NODE: ANALYZE_QUERY STARTED", extra={
            "orchestrator_id": self.orchestrator_id,
            "query_id": query_id,
            "node": "analyze_query",
            "phase": "query_analysis",
            "action": "starting_analysis",
            "query": state["original_query"]
        })
        
        try:
            # Use Ollama to analyze query intent and complexity
            analysis_prompt = ChatPromptTemplate.from_template("""
            Analyze the following banking query and provide structured analysis:
            
            Query: {query}
            
            Please provide:
            1. Query intent (account_inquiry, transaction_search, balance_check, etc.)
            2. Complexity level (simple, moderate, complex)
            3. Key entities mentioned (account numbers, dates, amounts, etc.)
            4. Banking domain relevance (0-1 score)
            5. Suggested processing approach
            
            Respond in JSON format.
            """)

            self.logger.debug("🤖 LLM REQUEST: Query Analysis", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "analyze_query",
                "llm_action": "sending_analysis_request",
                "prompt_template": "query_analysis",
                "query": state["original_query"]
            })
            
            messages = analysis_prompt.format_messages(query=state["original_query"])
            response = await self.llm.ainvoke(messages)
            
            self.logger.debug("🤖 LLM RESPONSE: Query Analysis", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "analyze_query",
                "llm_action": "received_analysis_response",
                "response_length": len(response.content),
                "response_preview": response.content[:200] + "..." if len(response.content) > 200 else response.content
            })
            
            # Parse response
            try:
                analysis = json.loads(response.content)
                
                self.logger.debug("✅ ANALYSIS PARSED", extra={
                    "orchestrator_id": self.orchestrator_id,
                    "query_id": query_id,
                    "node": "analyze_query",
                    "analysis_result": analysis
                })
                
            except json.JSONDecodeError as e:
                # Fallback analysis
                analysis = {
                    "intent": "general_inquiry",
                    "complexity": "moderate",
                    "entities": [],
                    "banking_relevance": 0.8,
                    "approach": "standard_search"
                }
                
                self.logger.warning("⚠️ JSON PARSE FAILED - Using Fallback", extra={
                    "orchestrator_id": self.orchestrator_id,
                    "query_id": query_id,
                    "node": "analyze_query",
                    "parse_error": str(e),
                    "fallback_analysis": analysis,
                    "raw_response": response.content
                })
            
            # Update state
            state["processed_query"] = state["original_query"]
            state["metadata"]["query_analysis"] = analysis
            
            self.logger.info("✅ NODE: ANALYZE_QUERY COMPLETED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "analyze_query",
                "phase": "query_analysis",
                "intent": analysis.get("intent"),
                "complexity": analysis.get("complexity"),
                "banking_relevance": analysis.get("banking_relevance"),
                "entities_count": len(analysis.get("entities", []))
            })
            
            return state
            
        except Exception as e:
            self.logger.error("❌ NODE: ANALYZE_QUERY FAILED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "analyze_query",
                "error": str(e),
                "error_type": type(e).__name__
            })
            
            state["error_message"] = f"Query analysis failed: {str(e)}"
            return state
    
    async def _extract_banking_context(self, state: WorkflowState) -> WorkflowState:
        """Extract banking-specific context"""
        
        query_id = state["metadata"].get("query_id", "unknown")
        
        self.logger.info("🏦 NODE: EXTRACT_BANKING_CONTEXT STARTED", extra={
            "orchestrator_id": self.orchestrator_id,
            "query_id": query_id,
            "node": "extract_banking_context",
            "phase": "context_extraction",
            "action": "starting_context_extraction"
        })
        
        try:
            # Use banking RAG system to extract context
            self.logger.debug("🔍 BANKING RAG REQUEST", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "extract_banking_context",
                "rag_action": "processing_query",
                "query": state["processed_query"]
            })
            
            rag_response = await self.banking_rag.process_query(state["processed_query"])
            
            if rag_response:
                state["banking_context"] = rag_response.get("context", {})
                state["metadata"]["banking_rag_used"] = True
                self.metrics.banking_rag_usage += 1
                
                self.logger.info("✅ NODE: EXTRACT_BANKING_CONTEXT COMPLETED", extra={
                    "orchestrator_id": self.orchestrator_id,
                    "query_id": query_id,
                    "node": "extract_banking_context",
                    "phase": "context_extraction",
                    "rag_used": True,
                    "context_keys": list(rag_response.get("context", {}).keys()),
                    "context_size": len(str(rag_response.get("context", {})))
                })
            else:
                state["banking_context"] = {}
                state["metadata"]["banking_rag_used"] = False
                
                self.logger.warning("⚠️ NO BANKING CONTEXT FOUND", extra={
                    "orchestrator_id": self.orchestrator_id,
                    "query_id": query_id,
                    "node": "extract_banking_context",
                    "rag_used": False,
                    "reason": "no_rag_response"
                })
            
            return state
            
        except Exception as e:
            self.logger.error("❌ NODE: EXTRACT_BANKING_CONTEXT FAILED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "extract_banking_context",
                "error": str(e),
                "error_type": type(e).__name__
            })
            
            # Fallback context extraction
            state["banking_context"] = {
                "domain": "banking",
                "entities": [],
                "intent": "general_inquiry"
            }
            state["metadata"]["banking_rag_used"] = False
            
            self.logger.info("📋 FALLBACK CONTEXT USED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "extract_banking_context",
                "fallback_context": state["banking_context"]
            })
            
            return state
            
        except Exception as e:
            self.logger.error("❌ CONTEXT EXTRACTION ERROR", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "extract_banking_context",
                "error": str(e),
                "error_type": type(e).__name__
            })
            
            state["error_message"] = f"Context extraction failed: {str(e)}"
            return state
    
    async def _generate_search_queries(self, state: WorkflowState) -> WorkflowState:
        """Generate optimized search queries"""
        
        query_id = state["metadata"].get("query_id", "unknown")
        
        self.logger.info("🔍 NODE: GENERATE_SEARCH_QUERIES STARTED", extra={
            "orchestrator_id": self.orchestrator_id,
            "query_id": query_id,
            "node": "generate_search_queries",
            "phase": "query_generation",
            "action": "starting_query_generation"
        })
        
        try:
            # Generate multiple search queries for better coverage
            query_generation_prompt = ChatPromptTemplate.from_template("""
            Based on the original query and banking context, generate 3-5 optimized search queries
            that will maximize the chance of finding relevant information.
            
            Original Query: {query}
            Banking Context: {context}
            
            Generate queries that:
            1. Use specific banking terminology
            2. Include relevant filters and conditions
            3. Cover different aspects of the query
            4. Are optimized for Elasticsearch
            
            Return as JSON array of query strings.
            """)

            self.logger.debug("🤖 LLM REQUEST: Query Generation", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "generate_search_queries",
                "llm_action": "sending_generation_request",
                "original_query": state["processed_query"],
                "banking_context_keys": list(state["banking_context"].keys())
            })
            
            messages = query_generation_prompt.format_messages(
                query=state["processed_query"],
                context=json.dumps(state["banking_context"])
            )
            
            response = await self.llm.ainvoke(messages)
            
            self.logger.debug("🤖 LLM RESPONSE: Query Generation", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "generate_search_queries",
                "llm_action": "received_generation_response",
                "response_length": len(response.content),
                "response_preview": response.content[:200] + "..." if len(response.content) > 200 else response.content
            })
            
            try:
                search_queries = json.loads(response.content)
                if not isinstance(search_queries, list):
                    search_queries = [state["processed_query"]]
                    
                self.logger.debug("✅ QUERIES PARSED", extra={
                    "orchestrator_id": self.orchestrator_id,
                    "query_id": query_id,
                    "node": "generate_search_queries",
                    "parsed_queries": search_queries,
                    "queries_count": len(search_queries)
                })
                    
            except json.JSONDecodeError as e:
                search_queries = [state["processed_query"]]
                
                self.logger.warning("⚠️ QUERY PARSE FAILED - Using Fallback", extra={
                    "orchestrator_id": self.orchestrator_id,
                    "query_id": query_id,
                    "node": "generate_search_queries",
                    "parse_error": str(e),
                    "fallback_query": state["processed_query"],
                    "raw_response": response.content
                })
            
            # Ensure we have at least the original query
            if not search_queries:
                search_queries = [state["processed_query"]]
            
            state["search_queries"] = search_queries[:5]  # Limit to 5 queries
            
            self.logger.info("✅ NODE: GENERATE_SEARCH_QUERIES COMPLETED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "generate_search_queries",
                "phase": "query_generation",
                "final_queries": state["search_queries"],
                "queries_count": len(state["search_queries"])
            })
            
            return state
            
        except Exception as e:
            self.logger.error("❌ NODE: GENERATE_SEARCH_QUERIES FAILED", extra={
                "orchestrator_id": self.orchestrator_id,
                "query_id": query_id,
                "node": "generate_search_queries",
                "error": str(e),
                "error_type": type(e).__name__
            })
            
            state["search_queries"] = [state["processed_query"]]  # Fallback
            return state
    
    async def _execute_searches(self, state: WorkflowState) -> WorkflowState:
        """Execute search queries"""
        
        try:
            all_results = []
            
            # Execute searches concurrently
            search_tasks = []
            for query in state["search_queries"]:
                task = self.search_service.intelligent_search(
                    query=query,
                    session_id=state["session_id"],
                    user_id=state["user_id"],
                    priority=SearchPriority.HIGH
                )
                search_tasks.append(task)
            
            # Wait for all searches to complete
            search_results = await asyncio.gather(*search_tasks, return_exceptions=True)
            
            # Process results
            for i, result in enumerate(search_results):
                if isinstance(result, Exception):
                    self.logger.warning(f"Search query {i} failed: {result}")
                    continue
                
                # Add results to collection
                for search_result in result.results:
                    all_results.append({
                        "document": search_result.document,
                        "score": search_result.score,
                        "index": search_result.index,
                        "query_index": i
                    })
            
            # Deduplicate and rank results
            unique_results = self._deduplicate_results(all_results)
            ranked_results = sorted(unique_results, key=lambda x: x["score"], reverse=True)
            
            state["search_results"] = ranked_results[:50]  # Top 50 results
            
            return state
            
        except Exception as e:
            self.logger.error(f"Search execution failed: {e}")
            state["error_message"] = f"Search execution failed: {str(e)}"
            return state
    
    async def _synthesize_results(self, state: WorkflowState) -> WorkflowState:
        """Synthesize search results into a coherent response"""
        
        try:
            if not state["search_results"]:
                state["final_response"] = "No relevant information found for your query."
                state["confidence_score"] = 0.1
                return state
            
            # Prepare context from search results
            context_docs = []
            for result in state["search_results"][:10]:  # Top 10 for context
                doc = result["document"]
                context_docs.append({
                    "content": str(doc),
                    "score": result["score"]
                })
            
            # Generate response using LLM
            synthesis_prompt = ChatPromptTemplate.from_template("""
            Based on the search results, provide a comprehensive answer to the user's banking query.
            
            Original Query: {query}
            
            Search Results:
            {context}
            
            Please provide:
            1. A clear, accurate answer based on the search results
            2. Specific details and data points when available
            3. Any relevant recommendations or next steps
            4. Confidence level in the response (0-1)
            
            Format as JSON with 'response' and 'confidence' fields.
            """)
            
            messages = synthesis_prompt.format_messages(
                query=state["original_query"],
                context=json.dumps(context_docs, indent=2)
            )
            
            response = await self.llm.ainvoke(messages)
            
            try:
                synthesis_result = json.loads(response.content)
                state["final_response"] = synthesis_result.get("response", "Unable to generate response")
                state["confidence_score"] = float(synthesis_result.get("confidence", 0.5))
            except (json.JSONDecodeError, ValueError):
                # Fallback to raw response
                state["final_response"] = response.content
                state["confidence_score"] = 0.6
            
            return state
            
        except Exception as e:
            self.logger.error(f"Result synthesis failed: {e}")
            state["error_message"] = f"Result synthesis failed: {str(e)}"
            return state
    
    async def _validate_quality(self, state: WorkflowState) -> WorkflowState:
        """Validate the quality of the response"""
        
        try:
            # Quality checks
            quality_score = 0.0
            quality_factors = []
            
            # Check confidence score
            if state["confidence_score"] >= self.confidence_threshold:
                quality_score += 0.4
                quality_factors.append("high_confidence")
            
            # Check response length and content
            response_length = len(state["final_response"])
            if 50 <= response_length <= 2000:
                quality_score += 0.3
                quality_factors.append("appropriate_length")
            
            # Check if we have search results
            if len(state["search_results"]) > 0:
                quality_score += 0.2
                quality_factors.append("has_results")
            
            # Check for banking-specific content
            banking_terms = ["account", "transaction", "balance", "payment", "customer"]
            if any(term in state["final_response"].lower() for term in banking_terms):
                quality_score += 0.1
                quality_factors.append("banking_relevant")
            
            state["metadata"]["quality_score"] = quality_score
            state["metadata"]["quality_factors"] = quality_factors
            
            return state
            
        except Exception as e:
            self.logger.error(f"Quality validation failed: {e}")
            state["metadata"]["quality_score"] = 0.0
            return state
    
    def _should_retry(self, state: WorkflowState) -> str:
        """Determine if we should retry the workflow"""
        
        # Check for errors
        if state.get("error_message"):
            if state["retry_count"] < self.max_retries:
                state["retry_count"] += 1
                return "retry"
            else:
                return "error"
        
        # Check quality
        quality_score = state["metadata"].get("quality_score", 0.0)
        if quality_score < self.quality_threshold and state["retry_count"] < self.max_retries:
            state["retry_count"] += 1
            return "retry"
        
        return "success"
    
    async def _handle_errors(self, state: WorkflowState) -> WorkflowState:
        """Handle errors and provide fallback response"""
        
        try:
            # Generate fallback response
            fallback_response = f"""
            I apologize, but I encountered difficulties processing your banking query: "{state['original_query']}"
            
            This could be due to:
            - Temporary system issues
            - Complex query requirements
            - Limited data availability
            
            Please try:
            - Rephrasing your question with more specific terms
            - Breaking complex queries into simpler parts
            - Contacting customer support for immediate assistance
            
            Error details: {state.get('error_message', 'Unknown error')}
            """
            
            state["final_response"] = fallback_response.strip()
            state["confidence_score"] = 0.2
            
            return state
            
        except Exception as e:
            self.logger.error(f"Error handling failed: {e}")
            state["final_response"] = "System error occurred. Please try again later."
            state["confidence_score"] = 0.1
            return state
    
    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate results based on document ID or content"""
        
        seen_ids = set()
        seen_content = set()
        unique_results = []
        
        for result in results:
            doc = result["document"]
            doc_id = doc.get("_id") or doc.get("id")
            
            # Check by ID first
            if doc_id and doc_id in seen_ids:
                continue
            
            # Check by content hash
            content_str = str(doc)
            content_hash = hash(content_str)
            if content_hash in seen_content:
                continue
            
            # Add to unique results
            if doc_id:
                seen_ids.add(doc_id)
            seen_content.add(content_hash)
            unique_results.append(result)
        
        return unique_results
    
    def _update_average_metrics(self, processing_time: float, confidence_score: float):
        """Update average metrics"""
        
        total = self.metrics.total_queries
        
        # Update average response time
        self.metrics.average_response_time = (
            (self.metrics.average_response_time * (total - 1) + processing_time) / total
        )
        
        # Update average confidence score
        self.metrics.average_confidence_score = (
            (self.metrics.average_confidence_score * (total - 1) + confidence_score) / total
        )
        
        # Update retry rate
        if total > 0:
            self.metrics.retry_rate = (self.metrics.failed_queries / total) * 100
    
    async def get_metrics(self) -> Dict[str, Any]:
        """Get workflow performance metrics"""
        
        return {
            "success_rate": self.metrics.success_rate,
            "total_queries": self.metrics.total_queries,
            "successful_queries": self.metrics.successful_queries,
            "failed_queries": self.metrics.failed_queries,
            "average_response_time": self.metrics.average_response_time,
            "average_confidence_score": self.metrics.average_confidence_score,
            "retry_rate": self.metrics.retry_rate,
            "banking_rag_usage": self.metrics.banking_rag_usage,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on all components"""
        
        health_status = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "components": {}
        }
        
        # Check banking RAG system
        try:
            await self.banking_rag.health_check()
            health_status["components"]["banking_rag"] = "healthy"
        except Exception as e:
            health_status["components"]["banking_rag"] = f"unhealthy: {str(e)}"
            health_status["status"] = "degraded"
        
        # Check search service
        try:
            search_health = await self.search_service.health_check()
            health_status["components"]["search_service"] = search_health["status"]
        except Exception as e:
            health_status["components"]["search_service"] = f"unhealthy: {str(e)}"
            health_status["status"] = "degraded"
        
        # Add metrics
        health_status["metrics"] = await self.get_metrics()
        
        return health_status


# Global orchestrator instance
orchestrator = None

def get_orchestrator() -> BankingRAGOrchestrator:
    """Get or create the global orchestrator instance"""
    global orchestrator
    if orchestrator is None:
        orchestrator = BankingRAGOrchestrator()
    return orchestrator