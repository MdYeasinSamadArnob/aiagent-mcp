"""LangGraph Agent Service for intelligent search decision making"""

import asyncio
import logging
from typing import Dict, Any, List, Optional, Annotated
from typing_extensions import TypedDict
from datetime import datetime

# Use langgraph.graph instead of langgraph directly
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

def replace_value(left: Any, right: Any) -> Any:
    """Reducer that replaces the left value with the right value"""
    return right

from app.services.mcp_client import MCPClient, SearchResult
from app.services.ollama_client import OllamaClient, SearchDecision, QueryAnalysis
from app.utils.exceptions import AgentError, SearchError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class AgentState(TypedDict):
    """State for the LangGraph agent"""
    messages: Annotated[List[BaseMessage], add_messages]
    user_query: Annotated[str, replace_value]
    query_analysis: Annotated[Optional[QueryAnalysis], replace_value]
    search_decision: Annotated[Optional[SearchDecision], replace_value]
    search_results: Annotated[List[SearchResult], replace_value]
    context: Annotated[Optional[str], replace_value]
    response: Annotated[Optional[str], replace_value]
    follow_up_suggestions: Annotated[List[str], replace_value]
    reasoning: Annotated[Optional[str], replace_value]
    error: Annotated[Optional[str], replace_value]
    metadata: Annotated[Dict[str, Any], replace_value]


class AgentService:
    """LangGraph-based agent service for intelligent search operations"""
    
    def __init__(self, mcp_client: MCPClient, ollama_client: OllamaClient):
        self.mcp_client = mcp_client
        self.ollama_client = ollama_client
        self.graph = self._build_graph()
        self.conversation_history: List[Dict[str, Any]] = []
        
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_query", self._analyze_query)
        workflow.add_node("make_search_decision", self._make_search_decision)
        workflow.add_node("execute_search", self._execute_search)
        workflow.add_node("generate_response", self._generate_response)
        workflow.add_node("suggest_follow_up", self._suggest_follow_up)
        workflow.add_node("handle_error", self._handle_error)
        
        # Define the workflow
        workflow.set_entry_point("analyze_query")
        
        # Add edges
        workflow.add_edge("analyze_query", "make_search_decision")
        workflow.add_edge("make_search_decision", "execute_search")
        workflow.add_edge("execute_search", "generate_response")
        workflow.add_edge("generate_response", "suggest_follow_up")
        workflow.add_edge("suggest_follow_up", END)
        workflow.add_edge("handle_error", END)
        
        # Add conditional edges for error handling
        workflow.add_conditional_edges(
            "analyze_query",
            self._should_handle_error,
            {
                "error": "handle_error",
                "continue": "make_search_decision"
            }
        )
        
        workflow.add_conditional_edges(
            "make_search_decision",
            self._should_handle_error,
            {
                "error": "handle_error",
                "continue": "execute_search"
            }
        )
        
        workflow.add_conditional_edges(
            "execute_search",
            self._should_handle_error,
            {
                "error": "handle_error",
                "continue": "generate_response"
            }
        )
        
        return workflow.compile()
    
    def _should_handle_error(self, state: AgentState) -> str:
        """Determine if we should handle an error"""
        return "error" if state.get("error") else "continue"
    
    async def _analyze_query(self, state: AgentState) -> AgentState:
        """Analyze the user query to understand intent and extract information"""
        try:
            logger.info(f"Analyzing query: {state['user_query']}")
            
            query_analysis = await self.ollama_client.analyze_query(state["user_query"])
            
            state["query_analysis"] = query_analysis
            state["metadata"]["analysis_timestamp"] = datetime.now().isoformat()
            
            logger.info(f"Query analysis completed: {query_analysis.intent}")
            
        except Exception as e:
            logger.error(f"Error in query analysis: {e}")
            state["error"] = f"Failed to analyze query: {str(e)}"
        
        return state
    
    async def _make_search_decision(self, state: AgentState) -> AgentState:
        """Make intelligent decision about search strategy"""
        try:
            logger.info("Making search decision...")
            
            # Get conversation context
            context = self._get_conversation_context()
            
            search_decision = await self.ollama_client.make_search_decision(
                state["user_query"], 
                context
            )
            
            state["search_decision"] = search_decision
            state["context"] = context
            state["metadata"]["decision_timestamp"] = datetime.now().isoformat()
            
            logger.info(f"Search decision made: {search_decision.search_type} on {search_decision.indices}")
            
        except Exception as e:
            logger.error(f"Error in search decision: {e}")
            state["error"] = f"Failed to make search decision: {str(e)}"
        
        return state
    
    async def _execute_search(self, state: AgentState) -> AgentState:
        """Execute the search based on the decision"""
        try:
            logger.info("Executing search...")
            
            decision = state["search_decision"]
            if not decision:
                raise ValueError("No search decision available")
            
            # Execute appropriate search type
            if decision.search_type == "semantic":
                results = await self.mcp_client.semantic_search(
                    query=decision.query,
                    indices=decision.indices,
                    size=10
                )
            elif decision.search_type == "aggregation":
                # For aggregation, we need to define aggregation structure
                agg_config = self._build_aggregation_config(decision.query, state["query_analysis"])
                if agg_config and decision.indices:
                    agg_results = await self.mcp_client.aggregate_data(
                        index=decision.indices[0],  # Use first index for aggregation
                        aggregations=agg_config,
                        query=decision.query
                    )
                    # Convert aggregation results to SearchResult format
                    results = self._convert_aggregation_to_results(agg_results, decision.indices[0])
                else:
                    # Fallback to regular search
                    results = await self.mcp_client.search_multi_index(
                        query=decision.query,
                        indices=decision.indices,
                        filters=decision.filters
                    )
            else:
                # Default to multi-index search (keyword or hybrid)
                results = await self.mcp_client.search_multi_index(
                    query=decision.query,
                    indices=decision.indices,
                    filters=decision.filters,
                    size=10
                )
            
            state["search_results"] = results
            state["metadata"]["search_timestamp"] = datetime.now().isoformat()
            state["metadata"]["results_count"] = len(results)
            
            logger.info(f"Search executed, found {len(results)} results")
            
        except Exception as e:
            logger.error(f"Error in search execution: {e}")
            state["error"] = f"Failed to execute search: {str(e)}"
        
        return state
    
    async def _generate_response(self, state: AgentState) -> AgentState:
        """Generate natural language response based on search results"""
        try:
            logger.info("Generating response...")
            
            # Convert SearchResult objects to dictionaries for Ollama
            results_dict = []
            for result in state["search_results"]:
                results_dict.append({
                    "index": result.index,
                    "document_id": result.document_id,
                    "score": result.score,
                    "source": result.source,
                    "highlights": result.highlights
                })
            
            response = await self.ollama_client.generate_response(
                query=state["user_query"],
                search_results=results_dict,
                context=state.get("context")
            )
            
            # Generate reasoning explanation
            if state["search_decision"]:
                reasoning = await self.ollama_client.explain_reasoning(state["search_decision"])
                state["reasoning"] = reasoning
            
            state["response"] = response
            state["metadata"]["response_timestamp"] = datetime.now().isoformat()
            
            logger.info("Response generated successfully")
            
        except Exception as e:
            logger.error(f"Error in response generation: {e}")
            state["error"] = f"Failed to generate response: {str(e)}"
        
        return state
    
    async def _suggest_follow_up(self, state: AgentState) -> AgentState:
        """Generate follow-up question suggestions"""
        try:
            logger.info("Generating follow-up suggestions...")
            
            if state.get("response"):
                suggestions = await self.ollama_client.suggest_follow_up(
                    user_query=state["user_query"],
                    response=state["response"]
                )
                state["follow_up_suggestions"] = suggestions
            else:
                state["follow_up_suggestions"] = []
            
            state["metadata"]["suggestions_timestamp"] = datetime.now().isoformat()
            
            logger.info(f"Generated {len(state['follow_up_suggestions'])} follow-up suggestions")
            
        except Exception as e:
            logger.error(f"Error generating follow-up suggestions: {e}")
            # Don't fail the entire process for follow-up suggestions
            state["follow_up_suggestions"] = []
        
        return state
    
    async def _handle_error(self, state: AgentState) -> AgentState:
        """Handle errors gracefully"""
        error_msg = state.get("error", "Unknown error occurred")
        logger.error(f"Handling error: {error_msg}")
        
        state["response"] = "I apologize, but I encountered an issue while processing your request. Please try rephrasing your question or try again later."
        state["follow_up_suggestions"] = [
            "Can you rephrase your question?",
            "Would you like to try a different search?",
            "Do you need help with something else?"
        ]
        state["metadata"]["error_handled"] = True
        state["metadata"]["error_timestamp"] = datetime.now().isoformat()
        
        return state
    
    def _get_conversation_context(self, max_messages: int = 5) -> Optional[str]:
        """Get recent conversation context"""
        if not self.conversation_history:
            return None
        
        recent_messages = self.conversation_history[-max_messages:]
        context_parts = []
        
        for msg in recent_messages:
            role = "User" if msg["role"] == "user" else "Assistant"
            context_parts.append(f"{role}: {msg['content'][:200]}...")  # Limit length
        
        return "\n".join(context_parts)
    
    def _build_aggregation_config(self, query: str, analysis: Optional[QueryAnalysis]) -> Optional[Dict[str, Any]]:
        """Build aggregation configuration based on query analysis"""
        if not analysis or analysis.intent != "analytics":
            return None
        
        # Simple aggregation examples - can be expanded
        if "count" in query.lower() or "total" in query.lower():
            return {
                "total_count": {
                    "value_count": {
                        "field": "_id"
                    }
                }
            }
        elif "average" in query.lower() or "avg" in query.lower():
            # Look for numeric fields to average
            return {
                "average_value": {
                    "avg": {
                        "field": "amount"  # Assuming amount field exists
                    }
                }
            }
        
        return None
    
    def _convert_aggregation_to_results(self, agg_results: Optional[Dict[str, Any]], index: str) -> List[SearchResult]:
        """Convert aggregation results to SearchResult format"""
        if not agg_results:
            return []
        
        results = []
        for agg_name, agg_data in agg_results.items():
            result = SearchResult(
                index=index,
                document_id=f"aggregation_{agg_name}",
                score=1.0,
                source={
                    "aggregation_name": agg_name,
                    "aggregation_result": agg_data,
                    "type": "aggregation"
                }
            )
            results.append(result)
        
        return results
    
    async def process_message(self, message: str) -> Dict[str, Any]:
        """
        Process a user message through the LangGraph agent
        
        Args:
            message: User's message/query
            
        Returns:
            Response dictionary with content, sources, and reasoning
        """
        logger.info(f"Processing message: {message}")
        
        # Initialize state
        initial_state: AgentState = {
            "messages": [HumanMessage(content=message)],
            "user_query": message,
            "query_analysis": None,
            "search_decision": None,
            "search_results": [],
            "context": None,
            "response": None,
            "follow_up_suggestions": [],
            "reasoning": None,
            "error": None,
            "metadata": {
                "start_timestamp": datetime.now().isoformat(),
                "user_query": message
            }
        }
        
        try:
            # Run the graph
            final_state = await self.graph.ainvoke(initial_state)
            
            # Store in conversation history
            self.conversation_history.append({
                "role": "user",
                "content": message,
                "timestamp": datetime.now().isoformat()
            })
            
            if final_state.get("response"):
                self.conversation_history.append({
                    "role": "assistant",
                    "content": final_state["response"],
                    "timestamp": datetime.now().isoformat()
                })
            
            # Prepare response
            response = {
                "content": final_state.get("response", "I couldn't process your request."),
                "sources": [
                    {
                        "index": result.index,
                        "document_id": result.document_id,
                        "score": result.score,
                        "preview": str(result.source)[:200] + "..." if len(str(result.source)) > 200 else str(result.source)
                    }
                    for result in final_state.get("search_results", [])[:5]  # Limit to top 5
                ],
                "reasoning": final_state.get("reasoning", ""),
                "follow_up_suggestions": final_state.get("follow_up_suggestions", []),
                "metadata": final_state.get("metadata", {}),
                "error": final_state.get("error")
            }
            
            logger.info("Message processed successfully")
            return response
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            return {
                "content": "I apologize, but I encountered an error while processing your request. Please try again.",
                "sources": [],
                "reasoning": "",
                "follow_up_suggestions": ["Can you try rephrasing your question?"],
                "metadata": {"error": str(e)},
                "error": str(e)
            }
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get the conversation history"""
        return self.conversation_history.copy()
    
    def clear_conversation_history(self):
        """Clear the conversation history"""
        self.conversation_history.clear()
        logger.info("Conversation history cleared")