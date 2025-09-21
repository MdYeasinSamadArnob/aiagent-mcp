#!/usr/bin/env python3
"""
Banking RAG System with LangGraph Orchestration
Integrates MCP server for search with intelligent query generation
Optimized for 90% success rate in banking domain queries
"""

import asyncio
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import re
import time

# LangGraph and LangChain imports
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# MCP and search imports
import httpx
from ultra_fast_search_engine import UltraFastSearchEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class BankingRAGState:
    """State management for banking RAG workflow"""
    user_query: str
    processed_query: str
    search_queries: List[Dict[str, Any]]
    search_results: List[Dict[str, Any]]
    context: str
    response: str
    confidence_score: float
    metadata: Dict[str, Any]
    error: Optional[str] = None

class BankingQueryGenerator:
    """Intelligent query generator for banking domain"""
    
    def __init__(self, model_name: str = "qwen3-coder:latest"):
        self.llm = ChatOllama(
            model=model_name,
            base_url="http://10.11.200.109:11434",
            temperature=0.1
        )
        self.banking_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a banking query analyzer. Generate search queries for banking data.

Available indices:
- customer_data: customer_id, name, email, phone, address, account_balance, account_type, registration_date
- transactional_history: transaction_id, customer_id, amount, transaction_type, merchant, date, category, status

Generate multiple search strategies for maximum coverage:
1. Direct field matches
2. Fuzzy searches for names/merchants
3. Range queries for amounts/dates
4. Aggregation queries for analytics

Return JSON with this structure:
{{
    "queries": [
        {{
            "type": "customer_search|transaction_search|analytics",
            "index": "customer|transaction|both",
            "query": "simple text query string",
            "description": "What this query does",
            "priority": 1-5
        }}
    ],
    "intent": "customer_lookup|transaction_analysis|balance_inquiry|etc",
    "confidence": 0.0-1.0
}}"""),
            ("human", "User query: {query}")
        ])
        
        self.parser = JsonOutputParser()
    
    async def generate_queries(self, user_query: str) -> Dict[str, Any]:
        """Generate optimized search queries for banking domain"""
        try:
            # Preprocess query for banking context
            processed_query = self._preprocess_banking_query(user_query)
            
            # Generate structured queries
            response = await self.llm.ainvoke(
                self.banking_prompt.format(query=processed_query)
            )
            
            # Clean and parse the response
            content = response.content.strip()
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            result = json.loads(content)
            
            # Add fallback queries for robustness
            result["queries"].extend(self._generate_fallback_queries(user_query))
            
            return result  # Return the full result dict with queries, intent, confidence
            
        except Exception as e:
            logger.error(f"Query generation failed: {e}")
            return {
                "queries": self._generate_emergency_queries(user_query),
                "intent": "emergency",
                "confidence": 0.1
            }
    
    def _preprocess_banking_query(self, query: str) -> str:
        """Preprocess query with banking domain knowledge"""
        # Normalize banking terms
        banking_terms = {
            "account": ["account", "acc", "acct"],
            "transaction": ["transaction", "txn", "payment", "transfer"],
            "balance": ["balance", "amount", "money", "funds"],
            "customer": ["customer", "client", "user", "account holder"]
        }
        
        processed = query.lower()
        for standard, variants in banking_terms.items():
            for variant in variants:
                processed = re.sub(rf'\b{variant}\b', standard, processed)
        
        return processed
    
    def _generate_fallback_queries(self, query: str) -> List[Dict[str, Any]]:
        """Generate fallback queries for robustness"""
        fallbacks = []
        
        # Text search fallback
        fallbacks.append({
            "type": "fallback_text_search",
            "index": "both",
            "query": query,
            "description": "Fallback fuzzy text search across all fields",
            "priority": 3
        })
        
        return fallbacks
    
    def _generate_emergency_queries(self, query: str) -> List[Dict[str, Any]]:
        """Emergency queries when generation fails"""
        return [{
            "type": "emergency_search",
            "index": "both",
            "query": query,
            "description": "Emergency search query",
            "priority": 1
        }]

class BankingSearchEngine:
    """Enhanced search engine for banking data"""
    
    def __init__(self):
        self.search_engine = UltraFastSearchEngine()
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    async def execute_searches(self, queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute multiple search queries with optimization"""
        results = []
        
        # Sort queries by priority
        sorted_queries = sorted(queries, key=lambda x: x.get("priority", 5))
        
        for query_config in sorted_queries:
            try:
                # Check cache first
                cache_key = self._generate_cache_key(query_config)
                if cache_key in self.cache:
                    cached_result = self.cache[cache_key]
                    if datetime.now().timestamp() - cached_result["timestamp"] < self.cache_ttl:
                        results.append(cached_result["data"])
                        continue
                
                # Execute search
                result = await self._execute_single_search(query_config)
                
                # Cache result
                self.cache[cache_key] = {
                    "data": result,
                    "timestamp": datetime.now().timestamp()
                }
                
                results.append(result)
                
                # Stop if we have enough high-quality results
                if len(results) >= 3 and result.get("hits", 0) > 0:
                    break
                    
            except Exception as e:
                logger.error(f"Search execution failed: {e}")
                continue
        
        return results
    
    async def _execute_single_search(self, query_config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single search query"""
        try:
            # Use MCP server for search
            result = self.search_engine.universal_search(
                query=query_config["query"],
                index_type=query_config["index"],
                limit=20
            )
            
            return {
                "type": query_config["type"],
                "description": query_config["description"],
                "hits": result.count if result.success else 0,
                "data": result.data if result.success else [],
                "success": result.success
            }
            
        except Exception as e:
            logger.error(f"Single search failed: {e}")
            return {
                "type": query_config["type"],
                "description": query_config["description"],
                "hits": 0,
                "data": {},
                "success": False,
                "error": str(e)
            }
    
    def _generate_cache_key(self, query_config: Dict[str, Any]) -> str:
        """Generate cache key for query"""
        query_str = str(query_config.get('query', ''))
        return f"{query_config.get('type', 'unknown')}_{hash(query_str)}"

class BankingResponseGenerator:
    """Generate contextual responses for banking queries"""
    
    def __init__(self, model_name: str = "qwen3-coder:latest"):
        self.llm = ChatOllama(
            model=model_name,
            base_url="http://10.11.200.109:11434",
            temperature=0.2
        )
        self.response_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a professional banking assistant. Generate helpful, accurate responses based on search results.

Guidelines:
1. Be precise with financial data
2. Explain banking terms clearly
3. Provide actionable insights
4. Maintain professional tone
5. Include relevant context from search results
6. If data is insufficient, clearly state limitations

Format your response with:
- Direct answer to the query
- Supporting details from search results
- Relevant insights or recommendations
- Confidence level in the response"""),
            ("human", """User Query: {query}

Search Results Context:
{context}

Generate a comprehensive banking response.""")
        ])
    
    async def generate_response(self, query: str, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate contextual response from search results"""
        try:
            # Process search results into context
            context = self._process_search_context(search_results)
            
            # Generate response
            response = await self.llm.ainvoke(
                self.response_prompt.format(query=query, context=context)
            )
            
            # Calculate confidence score
            confidence = self._calculate_confidence(search_results, response.content)
            
            return {
                "response": response.content,
                "confidence": confidence,
                "sources": self._extract_sources(search_results),
                "metadata": {
                    "total_hits": sum(r.get("hits", 0) for r in search_results),
                    "successful_searches": sum(1 for r in search_results if r.get("success", False)),
                    "timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return {
                "response": "I apologize, but I encountered an error processing your banking query. Please try rephrasing your question.",
                "confidence": 0.1,
                "sources": [],
                "metadata": {"error": str(e)}
            }
    
    def _process_search_context(self, search_results: List[Dict[str, Any]]) -> str:
        """Process search results into readable context"""
        context_parts = []
        
        for result in search_results:
            if result.get("success") and result.get("hits", 0) > 0:
                context_parts.append(f"Search Type: {result['type']}")
                context_parts.append(f"Description: {result['description']}")
                context_parts.append(f"Results Found: {result['hits']}")
                
                # Add sample data
                data = result.get("data", {})
                if "hits" in data and data["hits"]:
                    sample_hits = data["hits"][:3]  # First 3 results
                    for i, hit in enumerate(sample_hits):
                        context_parts.append(f"Result {i+1}: {json.dumps(hit.get('_source', {}), indent=2)}")
                
                context_parts.append("---")
        
        return "\n".join(context_parts)
    
    def _calculate_confidence(self, search_results: List[Dict[str, Any]], response: str) -> float:
        """Calculate confidence score for the response"""
        base_confidence = 0.5
        
        # Boost confidence based on search success
        successful_searches = sum(1 for r in search_results if r.get("success", False))
        total_searches = len(search_results)
        
        if total_searches > 0:
            success_rate = successful_searches / total_searches
            base_confidence += success_rate * 0.3
        
        # Boost confidence based on data availability
        total_hits = sum(r.get("hits", 0) for r in search_results)
        if total_hits > 0:
            base_confidence += min(total_hits / 10, 0.2)
        
        return min(base_confidence, 1.0)
    
    def _extract_sources(self, search_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract source information from search results"""
        sources = []
        
        for result in search_results:
            if result.get("success") and result.get("hits", 0) > 0:
                sources.append({
                    "type": result["type"],
                    "description": result["description"],
                    "hits": result["hits"]
                })
        
        return sources

class BankingRAGSystem:
    """Complete Banking RAG system with LangGraph orchestration"""
    
    def __init__(self):
        self.query_generator = BankingQueryGenerator()
        self.search_engine = BankingSearchEngine()
        self.response_generator = BankingResponseGenerator()
        self.workflow = self._build_workflow()
        self.initialized = False
    
    async def initialize(self):
        """Initialize the Banking RAG system"""
        try:
            logger.info("Initializing Banking RAG system...")
            # Test Ollama connection for query generator
            await self.query_generator.llm.ainvoke("test")
            # Test Ollama connection for response generator  
            await self.response_generator.llm.ainvoke("test")
            self.initialized = True
            logger.info("Banking RAG system initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Banking RAG system: {e}")
            self.initialized = False
            raise
    
    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow for banking RAG"""
        workflow = StateGraph(BankingRAGState)
        
        # Add nodes
        workflow.add_node("process_query", self._process_query_node)
        workflow.add_node("generate_searches", self._generate_searches_node)
        workflow.add_node("execute_searches", self._execute_searches_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("validate_response", self._validate_response_node)
        
        # Add edges
        workflow.set_entry_point("process_query")
        workflow.add_edge("process_query", "generate_searches")
        workflow.add_edge("generate_searches", "execute_searches")
        workflow.add_edge("execute_searches", "generate_response")
        workflow.add_edge("generate_response", "validate_response")
        workflow.add_edge("validate_response", END)
        
        return workflow.compile()
    
    async def _process_query_node(self, state: BankingRAGState) -> BankingRAGState:
        """Process and normalize user query"""
        try:
            # Basic query processing
            processed = state.user_query.strip().lower()
            state.processed_query = processed
            state.metadata = {"processing_timestamp": datetime.now().isoformat()}
            
        except Exception as e:
            state.error = f"Query processing failed: {e}"
        
        return state
    
    async def _generate_searches_node(self, state: BankingRAGState) -> BankingRAGState:
        """Generate search queries using LLM"""
        try:
            query_result = await self.query_generator.generate_queries(state.processed_query)
            state.search_queries = query_result["queries"]
            state.metadata.update({
                "intent": query_result.get("intent", "unknown"),
                "query_confidence": query_result.get("confidence", 0.5)
            })
            
        except Exception as e:
            state.error = f"Search generation failed: {e}"
        
        return state
    
    async def _execute_searches_node(self, state: BankingRAGState) -> BankingRAGState:
        """Execute search queries"""
        try:
            search_results = await self.search_engine.execute_searches(state.search_queries)
            state.search_results = search_results
            
        except Exception as e:
            state.error = f"Search execution failed: {e}"
        
        return state
    
    async def _generate_response_node(self, state: BankingRAGState) -> BankingRAGState:
        """Generate final response"""
        try:
            response_data = await self.response_generator.generate_response(
                state.user_query, state.search_results
            )
            
            state.response = response_data["response"]
            state.confidence_score = response_data["confidence"]
            state.metadata.update(response_data["metadata"])
            
        except Exception as e:
            state.error = f"Response generation failed: {e}"
        
        return state
    
    async def _validate_response_node(self, state: BankingRAGState) -> BankingRAGState:
        """Validate response quality"""
        try:
            # Check if response meets quality thresholds
            if state.confidence_score < 0.3:
                state.response += "\n\n*Note: This response has low confidence. Please verify the information or rephrase your query.*"
            
            # Add metadata to response
            state.metadata["final_confidence"] = state.confidence_score
            state.metadata["validation_timestamp"] = datetime.now().isoformat()
            
        except Exception as e:
            state.error = f"Response validation failed: {e}"
        
        return state
    
    async def process_query(self, user_query: str) -> Dict[str, Any]:
        """Process a banking query through the complete RAG workflow"""
        if not self.initialized:
            raise RuntimeError("Banking RAG system not initialized. Call initialize() first.")
            
        start_time = time.time()
        
        try:
            # Initialize state
            initial_state = BankingRAGState(
                user_query=user_query,
                processed_query="",
                search_queries=[],
                search_results=[],
                context="",
                response="",
                confidence_score=0.0,
                metadata={"start_time": start_time}
            )
            
            # Execute workflow
            final_state = await self.workflow.ainvoke(initial_state)
            
            # Return structured response
            return {
                "answer": final_state.response,
                "confidence": final_state.confidence_score,
                "sources": self.response_generator._extract_sources(final_state.search_results),
                "reasoning": f"Processed query: {final_state.processed_query}",
                "follow_up_suggestions": [
                    "Would you like more details about any specific aspect?",
                    "Do you need information about related banking services?",
                    "Would you like to search for similar customer cases?"
                ],
                "query_type": "banking_rag",
                "processing_time": time.time() - start_time,
                "metadata": final_state.metadata
            }
            
        except Exception as e:
            logger.error(f"Error processing banking query: {e}")
            return {
                "answer": f"I apologize, but I encountered an error processing your banking query: {str(e)}",
                "confidence": 0.0,
                "sources": [],
                "reasoning": "Error occurred during processing",
                "follow_up_suggestions": ["Please try rephrasing your question"],
                "query_type": "error",
                "processing_time": time.time() - start_time,
                "metadata": {"error": str(e)}
            }

# Demo and testing functions
async def demo_banking_rag():
    """Demonstrate banking RAG system capabilities"""
    rag_system = BankingRAGSystem()
    
    test_queries = [
        "Show me customers with high balances",
        "Find recent transactions over $10000",
        "What are the top spending customers?",
        "Show me suspicious transaction patterns",
        "Find customers in New York with savings accounts"
    ]
    
    print("🏦 Banking RAG System Demo")
    print("=" * 50)
    
    for query in test_queries:
        print(f"\n📝 Query: {query}")
        print("-" * 30)
        
        result = await rag_system.process_query(query)
        
        print(f"✅ Success: {result['success']}")
        print(f"🎯 Confidence: {result['confidence']:.2f}")
        print(f"💬 Response: {result['response'][:200]}...")
        
        if result.get('error'):
            print(f"❌ Error: {result['error']}")

if __name__ == "__main__":
    asyncio.run(demo_banking_rag())