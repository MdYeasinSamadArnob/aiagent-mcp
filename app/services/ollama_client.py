"""
Ollama Client for AI-powered decision making and query processing
"""

import asyncio
import json
import time
import uuid
from typing import Dict, List, Any, Optional, AsyncGenerator
import httpx
from loguru import logger
from pydantic import BaseModel

from app.core.config import settings


class OllamaMessage(BaseModel):
    """Ollama message model"""
    role: str  # "system", "user", "assistant"
    content: str


class OllamaRequest(BaseModel):
    """Ollama request model"""
    model: str
    messages: List[OllamaMessage]
    stream: bool = False
    options: Optional[Dict[str, Any]] = None


class OllamaResponse(BaseModel):
    """Ollama response model"""
    message: OllamaMessage
    done: bool
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None


class SearchDecision(BaseModel):
    """Search decision model"""
    search_type: str  # "keyword", "semantic", "hybrid", "aggregation"
    indices: List[str]
    query: str
    filters: Optional[Dict[str, Any]] = None
    reasoning: str
    confidence: float


class QueryAnalysis(BaseModel):
    """Query analysis model"""
    intent: str  # "search", "analytics", "comparison", "summary"
    entities: List[str]
    keywords: List[str]
    temporal_context: Optional[str] = None
    complexity: str  # "simple", "medium", "complex"


class OllamaClient:
    """Ollama client for AI-powered operations"""
    
    def __init__(self, base_url: str = None, model: str = None):
        """Initialize Ollama client"""
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip('/')
        self.model = model or settings.OLLAMA_DEFAULT_MODEL
        self.client = httpx.AsyncClient(timeout=30.0)
        self._available = False
        
        # Generate unique client ID for logging
        self.client_id = str(uuid.uuid4())[:8]
        
        logger.info("Ollama client initialized", extra={
            "ollama_client_id": self.client_id,
            "base_url": self.base_url,
            "model": self.model,
            "phase": "client_init"
        })
        
        # System prompts for different tasks
        self.search_decision_prompt = """You are an expert search analyst for an Elasticsearch system with customer and transactional data.

Available indices:
- customer_data_v2: Contains customer information, profiles, demographics
- transactional_history_v2: Contains transaction records, payments, financial data

Your task is to analyze user queries and decide the best search strategy. Consider:
1. What type of search is most appropriate (keyword, semantic, hybrid, aggregation)
2. Which indices to search based on the query content
3. What filters might be helpful
4. Provide clear reasoning for your decisions

Respond with a JSON object containing:
{
    "search_type": "keyword|semantic|hybrid|aggregation",
    "indices": ["index1", "index2"],
    "query": "optimized search query",
    "filters": {"field": "value"} or null,
    "reasoning": "explanation of decision",
    "confidence": 0.0-1.0
}"""

        self.query_analysis_prompt = """You are an expert query analyzer. Analyze user queries to understand:
1. Intent (search, analytics, comparison, summary)
2. Key entities mentioned
3. Important keywords
4. Temporal context if any
5. Query complexity level

Respond with a JSON object:
{
    "intent": "search|analytics|comparison|summary",
    "entities": ["entity1", "entity2"],
    "keywords": ["keyword1", "keyword2"],
    "temporal_context": "time period mentioned or null",
    "complexity": "simple|medium|complex"
}"""

        self.response_generation_prompt = """You are a helpful AI assistant that provides clear, accurate responses based on search results from customer and transactional data.

Guidelines:
1. Be concise but comprehensive
2. Highlight key insights
3. Use data to support your responses
4. Maintain professional tone
5. If data is limited, acknowledge it
6. Suggest follow-up questions when appropriate

Format your response in a clear, structured manner."""
    
    async def initialize(self):
        """Initialize connection to Ollama server"""
        try:
            # Test connection and model availability
            response = await self.client.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model.get("name", "") for model in models]
                
                if any(self.model in name for name in model_names):
                    self._available = True
                    logger.info(f"Connected to Ollama server, model {self.model} available")
                else:
                    logger.warning(f"Model {self.model} not found. Available models: {model_names}")
                    # Try to pull the model
                    await self._pull_model()
            else:
                logger.error(f"Failed to connect to Ollama server: {response.status_code}")
        except Exception as e:
            logger.error(f"Error connecting to Ollama server: {e}")
            self._available = False
    
    async def _pull_model(self):
        """Pull the required model if not available"""
        try:
            logger.info(f"Pulling model {self.model}...")
            response = await self.client.post(
                f"{self.base_url}/api/pull",
                json={"name": self.model},
                timeout=300.0  # 5 minutes for model download
            )
            if response.status_code == 200:
                self._available = True
                logger.info(f"Successfully pulled model {self.model}")
            else:
                logger.error(f"Failed to pull model {self.model}: {response.status_code}")
        except Exception as e:
            logger.error(f"Error pulling model {self.model}: {e}")
    
    async def close(self):
        """Close connection to Ollama server"""
        await self.client.aclose()
        self._available = False
        logger.info("Disconnected from Ollama server")
    
    async def is_available(self) -> bool:
        """Check if Ollama server and model are available"""
        return self._available
    
    async def _generate_response(
        self, 
        messages: List[OllamaMessage], 
        stream: bool = False,
        options: Optional[Dict[str, Any]] = None
    ) -> OllamaResponse:
        """Generate response from Ollama"""
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info("Ollama LLM request started", extra={
            "ollama_client_id": self.client_id,
            "request_id": request_id,
            "model": self.model,
            "messages_count": len(messages),
            "stream": stream,
            "phase": "llm_request_start"
        })
        
        logger.debug("Ollama LLM request details", extra={
            "ollama_client_id": self.client_id,
            "request_id": request_id,
            "messages": [{"role": msg.role, "content": msg.content[:100] + "..." if len(msg.content) > 100 else msg.content} for msg in messages],
            "options": options,
            "phase": "llm_request_details"
        })
        
        request = OllamaRequest(
            model=self.model,
            messages=messages,
            stream=stream,
            options=options or {}
        )
        
        try:
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json=request.dict(),
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            
            # Debug: Log raw response
            raw_text = response.text
            logger.debug("Ollama raw response received", extra={
                "ollama_client_id": self.client_id,
                "request_id": request_id,
                "response_length": len(raw_text),
                "response_preview": raw_text[:200] + "..." if len(raw_text) > 200 else raw_text,
                "phase": "llm_raw_response"
            })
            
            result = response.json()
            ollama_response = OllamaResponse(**result)
            
            duration = time.time() - start_time
            logger.info("Ollama LLM request completed", extra={
                "ollama_client_id": self.client_id,
                "request_id": request_id,
                "duration_seconds": round(duration, 3),
                "response_length": len(ollama_response.message.content),
                "success": True,
                "phase": "llm_request_complete"
            })
            
            return ollama_response
            
        except httpx.HTTPError as e:
            duration = time.time() - start_time
            logger.error("Ollama HTTP error", extra={
                "ollama_client_id": self.client_id,
                "request_id": request_id,
                "error": str(e),
                "error_type": "HTTPError",
                "duration_seconds": round(duration, 3),
                "phase": "llm_http_error"
            })
            raise
        except json.JSONDecodeError as e:
            duration = time.time() - start_time
            logger.error("Ollama JSON decode error", extra={
                "ollama_client_id": self.client_id,
                "request_id": request_id,
                "error": str(e),
                "error_type": "JSONDecodeError",
                "raw_response": response.text if 'response' in locals() else "No response",
                "duration_seconds": round(duration, 3),
                "phase": "llm_json_error"
            })
            raise
        except Exception as e:
            duration = time.time() - start_time
            logger.error("Ollama general error", extra={
                "ollama_client_id": self.client_id,
                "request_id": request_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_seconds": round(duration, 3),
                "phase": "llm_general_error"
            })
            raise
    
    async def analyze_query(self, user_query: str) -> 'QueryAnalysis':
        """
        Analyze user query to understand intent and extract key information
        
        Args:
            user_query: The user's search query
            
        Returns:
            Query analysis with intent, entities, keywords, etc.
        """
        from ..models.schemas import QueryAnalysis, SearchType
        
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info("Query analysis started", extra={
            "ollama_client_id": self.client_id,
            "operation_id": operation_id,
            "query": user_query,
            "operation": "analyze_query",
            "phase": "analysis_start"
        })
        
        messages = [
            OllamaMessage(role="system", content=self.query_analysis_prompt),
            OllamaMessage(role="user", content=f"Analyze this query: {user_query}")
        ]
        
        try:
            response = await self._generate_response(messages)
            content = response.message.content.strip()
            
            logger.debug("Query analysis LLM response received", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "response_content": content[:200] + "..." if len(content) > 200 else content,
                "phase": "analysis_llm_response"
            })
            
            # Try to extract JSON from the response
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            # If content doesn't look like JSON, try to find JSON block
            if not content.startswith('{'):
                import re
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    content = json_match.group()
            
            result = json.loads(content)
            query_analysis = QueryAnalysis(**result)
            
            duration = time.time() - start_time
            logger.info("Query analysis completed successfully", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "duration_seconds": round(duration, 3),
                "intent": query_analysis.intent,
                "entities_count": len(query_analysis.entities),
                "success": True,
                "phase": "analysis_complete"
            })
            
            return query_analysis
            
        except json.JSONDecodeError as e:
            logger.warning("Query analysis JSON parse failed, using fallback", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "json_error": str(e),
                "raw_response": content if 'content' in locals() else response.message.content if 'response' in locals() else "No response",
                "phase": "analysis_json_fallback"
            })
            
            # Return default analysis
            fallback_result = QueryAnalysis(
                intent="search",
                entities=[],
                keywords=user_query.split(),
                complexity="simple"
            )
            
            duration = time.time() - start_time
            logger.info("Query analysis completed with fallback", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "duration_seconds": round(duration, 3),
                "success": False,
                "fallback_used": True,
                "phase": "analysis_fallback_complete"
            })
            
            return fallback_result
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error("Query analysis failed", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_seconds": round(duration, 3),
                "phase": "analysis_error"
            })
            
            logger.error(f"Error analyzing query: {e}")
            logger.error(f"Raw content: {response.message.content if 'response' in locals() else 'No response'}")
            # Return default analysis
            return QueryAnalysis(
                intent="search",
                entities=[],
                keywords=user_query.split(),
                complexity="simple"
            )
    
    async def make_search_decision(self, query: str, context: Dict[str, Any] = None) -> 'SearchDecision':
        """Make intelligent search decisions based on query analysis"""
        from ..models.schemas import SearchDecision, SearchType
        
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info("Search decision started", extra={
            "ollama_client_id": self.client_id,
            "operation_id": operation_id,
            "query": query,
            "has_context": context is not None,
            "operation": "make_search_decision",
            "phase": "decision_start"
        })
        
        # Build the prompt with context
        prompt = self.search_decision_prompt
        if context:
            prompt += f"\n\nAdditional Context:\n{json.dumps(context, indent=2)}"
        
        messages = [
            OllamaMessage(role="system", content=prompt),
            OllamaMessage(role="user", content=f"Query: {query}")
        ]
        
        try:
            response = await self._generate_response(messages)
            
            logger.debug("Search decision LLM response received", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "response_content": response.message.content[:200] + "..." if len(response.message.content) > 200 else response.message.content,
                "phase": "decision_llm_response"
            })
            
            # Try to parse JSON response
            try:
                result_dict = json.loads(response.message.content)
                
                # Convert dict to SearchDecision object
                search_decision = SearchDecision(
                    search_type=SearchType(result_dict.get("search_strategy", "keyword")),
                    query=query,
                    indices=result_dict.get("indices", ["customers", "transactions"]),
                    filters=result_dict.get("filters", {}),
                    confidence=result_dict.get("confidence", 0.5),
                    reasoning=result_dict.get("reasoning", "LLM decision")
                )
                
                duration = time.time() - start_time
                logger.info("Search decision completed successfully", extra={
                    "ollama_client_id": self.client_id,
                    "operation_id": operation_id,
                    "duration_seconds": round(duration, 3),
                    "search_strategy": search_decision.search_type,
                    "indices": search_decision.indices,
                    "success": True,
                    "phase": "decision_complete"
                })
                
                return search_decision
                
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning("Search decision JSON parse failed, using fallback", extra={
                    "ollama_client_id": self.client_id,
                    "operation_id": operation_id,
                    "json_error": str(e),
                    "raw_response": response.message.content,
                    "phase": "decision_json_fallback"
                })
                
                # Fallback decision
                fallback_decision = SearchDecision(
                    search_type=SearchType.KEYWORD,
                    query=query,
                    indices=["customers", "transactions"],
                    filters={},
                    confidence=0.5,
                    reasoning="Fallback due to JSON parse error"
                )
                
                duration = time.time() - start_time
                logger.info("Search decision completed with fallback", extra={
                    "ollama_client_id": self.client_id,
                    "operation_id": operation_id,
                    "duration_seconds": round(duration, 3),
                    "success": False,
                    "fallback_used": True,
                    "phase": "decision_fallback_complete"
                })
                
                return fallback_decision
                
        except Exception as e:
            duration = time.time() - start_time
            logger.error("Search decision failed", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_seconds": round(duration, 3),
                "phase": "decision_error"
            })
            raise
    
    async def generate_response(
        self, 
        query: str, 
        search_results: List[Dict[str, Any]], 
        context: str = None
    ) -> str:
        """Generate natural language response from search results"""
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info("Response generation started", extra={
            "ollama_client_id": self.client_id,
            "operation_id": operation_id,
            "query": query,
            "search_results_count": len(search_results),
            "has_context": context is not None,
            "operation": "generate_response",
            "phase": "response_start"
        })
        
        # Prepare search results summary
        results_summary = []
        for i, result in enumerate(search_results[:10]):  # Limit to top 10 results
            summary = {
                "rank": i + 1,
                "score": result.get("_score", 0),
                "source": result.get("_source", {}),
                "index": result.get("_index", "unknown")
            }
            results_summary.append(summary)
        
        logger.debug("Search results prepared for response generation", extra={
            "ollama_client_id": self.client_id,
            "operation_id": operation_id,
            "results_processed": len(results_summary),
            "top_score": results_summary[0]["score"] if results_summary else 0,
            "indices_involved": list(set(r["index"] for r in results_summary)),
            "phase": "response_results_prepared"
        })
        
        # Build context for response generation
        context_text = f"Query: {query}\n\n"
        if context:
            context_text += f"Additional Context: {context}\n\n"
        
        context_text += "Search Results:\n"
        for result in results_summary:
            context_text += f"Result {result['rank']} (Score: {result['score']:.2f}, Index: {result['index']}):\n"
            context_text += f"{json.dumps(result['source'], indent=2)}\n\n"
        
        messages = [
            OllamaMessage(role="system", content=self.response_generation_prompt),
            OllamaMessage(role="user", content=context_text)
        ]
        
        try:
            response = await self._generate_response(messages)
            
            duration = time.time() - start_time
            logger.info("Response generation completed successfully", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "duration_seconds": round(duration, 3),
                "response_length": len(response.message.content),
                "success": True,
                "phase": "response_complete"
            })
            
            return response.message.content
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error("Response generation failed", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_seconds": round(duration, 3),
                "phase": "response_error"
            })
            raise
    
    async def suggest_follow_up(self, user_query: str, response: str) -> List[str]:
        """Generate follow-up questions based on query and response"""
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info("Follow-up suggestion started", extra={
            "ollama_client_id": self.client_id,
            "operation_id": operation_id,
            "query": user_query,
            "response_length": len(response),
            "operation": "suggest_follow_up",
            "phase": "followup_start"
        })
        
        messages = [
            OllamaMessage(
                role="system", 
                content="Generate 3 relevant follow-up questions based on the user's query and the response provided. Return as a JSON array of strings."
            ),
            OllamaMessage(
                role="user", 
                content=f"Original Query: {user_query}\n\nResponse: {response}\n\nSuggest follow-up questions:"
            )
        ]
        
        try:
            response_obj = await self._generate_response(messages)
            content = response_obj.message.content.strip()
            
            logger.debug("Follow-up LLM response received", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "response_content": content[:200] + "..." if len(content) > 200 else content,
                "phase": "followup_llm_response"
            })
            
            # Try to extract JSON from the response
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            # If content doesn't look like JSON array, try to find JSON block
            if not content.startswith('['):
                import re
                json_match = re.search(r'\[.*\]', content, re.DOTALL)
                if json_match:
                    content = json_match.group()
            
            suggestions = json.loads(content)
            follow_up_questions = suggestions if isinstance(suggestions, list) else []
            
            duration = time.time() - start_time
            logger.info("Follow-up suggestion completed successfully", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "duration_seconds": round(duration, 3),
                "questions_generated": len(follow_up_questions),
                "success": True,
                "phase": "followup_complete"
            })
            
            return follow_up_questions
            
        except json.JSONDecodeError as e:
            duration = time.time() - start_time
            logger.warning("Follow-up JSON parse failed, returning empty list", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "json_error": str(e),
                "raw_response": content if 'content' in locals() else response_obj.message.content if 'response_obj' in locals() else "No response",
                "duration_seconds": round(duration, 3),
                "phase": "followup_json_error"
            })
            return []
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error("Follow-up suggestion failed", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_seconds": round(duration, 3),
                "phase": "followup_error"
            })
            return []
    
    async def explain_reasoning(self, decision: SearchDecision) -> str:
        """Provide detailed explanation of search decision reasoning"""
        operation_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info("Reasoning explanation started", extra={
            "ollama_client_id": self.client_id,
            "operation_id": operation_id,
            "search_type": decision.search_type,
            "indices": decision.indices,
            "confidence": decision.confidence,
            "operation": "explain_reasoning",
            "phase": "reasoning_start"
        })
        
        messages = [
            OllamaMessage(
                role="system",
                content="Explain search decisions in simple terms for users to understand why certain search strategies were chosen."
            ),
            OllamaMessage(
                role="user",
                content=f"Explain this search decision:\nType: {decision.search_type}\nIndices: {decision.indices}\nQuery: {decision.query}\nReasoning: {decision.reasoning}"
            )
        ]
        
        try:
            response = await self._generate_response(messages)
            
            duration = time.time() - start_time
            logger.info("Reasoning explanation completed successfully", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "duration_seconds": round(duration, 3),
                "explanation_length": len(response.message.content),
                "success": True,
                "phase": "reasoning_complete"
            })
            
            return response.message.content
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error("Reasoning explanation failed", extra={
                "ollama_client_id": self.client_id,
                "operation_id": operation_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_seconds": round(duration, 3),
                "phase": "reasoning_error"
            })
            
            logger.error(f"Error explaining reasoning: {e}")
            return decision.reasoning