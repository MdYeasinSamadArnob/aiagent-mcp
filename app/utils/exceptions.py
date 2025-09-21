"""
Custom exception classes for comprehensive error handling
"""
from typing import Optional, Dict, Any, List
from datetime import datetime


class BaseAppException(Exception):
    """Base exception class for all application exceptions"""
    
    def __init__(self, 
                 message: str,
                 error_code: Optional[str] = None,
                 details: Optional[Dict[str, Any]] = None,
                 cause: Optional[Exception] = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code or self.__class__.__name__
        self.details = details or {}
        self.cause = cause
        self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for JSON serialization"""
        return {
            'error_type': self.__class__.__name__,
            'error_code': self.error_code,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp.isoformat(),
            'cause': str(self.cause) if self.cause else None
        }
    
    def __str__(self) -> str:
        return f"{self.error_code}: {self.message}"


# Configuration Exceptions
class ConfigurationError(BaseAppException):
    """Raised when there's a configuration error"""
    pass


class MissingConfigurationError(ConfigurationError):
    """Raised when required configuration is missing"""
    
    def __init__(self, config_key: str, message: Optional[str] = None):
        super().__init__(
            message or f"Missing required configuration: {config_key}",
            error_code="MISSING_CONFIG",
            details={'config_key': config_key}
        )


class InvalidConfigurationError(ConfigurationError):
    """Raised when configuration is invalid"""
    
    def __init__(self, config_key: str, value: Any, expected: str, message: Optional[str] = None):
        super().__init__(
            message or f"Invalid configuration for {config_key}: expected {expected}, got {type(value).__name__}",
            error_code="INVALID_CONFIG",
            details={
                'config_key': config_key,
                'value': str(value),
                'expected': expected
            }
        )


# Connection Exceptions
class ConnectionError(BaseAppException):
    """Base class for connection-related errors"""
    pass


class MCPConnectionError(ConnectionError):
    """Raised when MCP server connection fails"""
    
    def __init__(self, server_url: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Failed to connect to MCP server at {server_url}",
            error_code="MCP_CONNECTION_ERROR",
            details={'server_url': server_url},
            cause=cause
        )


class OllamaConnectionError(ConnectionError):
    """Raised when Ollama connection fails"""
    
    def __init__(self, server_url: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Failed to connect to Ollama server at {server_url}",
            error_code="OLLAMA_CONNECTION_ERROR",
            details={'server_url': server_url},
            cause=cause
        )


class ElasticsearchConnectionError(ConnectionError):
    """Raised when Elasticsearch connection fails"""
    
    def __init__(self, server_url: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Failed to connect to Elasticsearch at {server_url}",
            error_code="ELASTICSEARCH_CONNECTION_ERROR",
            details={'server_url': server_url},
            cause=cause
        )


# Search Exceptions
class SearchError(BaseAppException):
    """Base class for search-related errors"""
    pass


class InvalidQueryError(SearchError):
    """Raised when search query is invalid"""
    
    def __init__(self, query: str, reason: str, message: Optional[str] = None):
        super().__init__(
            message or f"Invalid search query: {reason}",
            error_code="INVALID_QUERY",
            details={'query': query, 'reason': reason}
        )


class IndexNotFoundError(SearchError):
    """Raised when specified index is not found"""
    
    def __init__(self, index_name: str, available_indices: Optional[List[str]] = None):
        super().__init__(
            f"Index '{index_name}' not found",
            error_code="INDEX_NOT_FOUND",
            details={
                'index_name': index_name,
                'available_indices': available_indices or []
            }
        )


class SearchTimeoutError(SearchError):
    """Raised when search operation times out"""
    
    def __init__(self, timeout_seconds: float, query: str, message: Optional[str] = None):
        super().__init__(
            message or f"Search operation timed out after {timeout_seconds} seconds",
            error_code="SEARCH_TIMEOUT",
            details={'timeout_seconds': timeout_seconds, 'query': query}
        )


class SearchExecutionError(SearchError):
    """Raised when search execution fails"""
    
    def __init__(self, query: str, indices: List[str], message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or "Search execution failed",
            error_code="SEARCH_EXECUTION_ERROR",
            details={'query': query, 'indices': indices},
            cause=cause
        )


# AI/LLM Exceptions
class AIError(BaseAppException):
    """Base class for AI-related errors"""
    pass


class ModelNotAvailableError(AIError):
    """Raised when AI model is not available"""
    
    def __init__(self, model_name: str, available_models: Optional[List[str]] = None):
        super().__init__(
            f"Model '{model_name}' is not available",
            error_code="MODEL_NOT_AVAILABLE",
            details={
                'model_name': model_name,
                'available_models': available_models or []
            }
        )


class ModelResponseError(AIError):
    """Raised when AI model response is invalid or unexpected"""
    
    def __init__(self, model_name: str, response: str, expected_format: str, message: Optional[str] = None):
        super().__init__(
            message or f"Invalid response from model {model_name}",
            error_code="MODEL_RESPONSE_ERROR",
            details={
                'model_name': model_name,
                'response': response[:500],  # Truncate long responses
                'expected_format': expected_format
            }
        )


class TokenLimitExceededError(AIError):
    """Raised when token limit is exceeded"""
    
    def __init__(self, token_count: int, limit: int, model_name: str):
        super().__init__(
            f"Token limit exceeded: {token_count} > {limit} for model {model_name}",
            error_code="TOKEN_LIMIT_EXCEEDED",
            details={
                'token_count': token_count,
                'limit': limit,
                'model_name': model_name
            }
        )


# Agent Exceptions
class AgentError(BaseAppException):
    """Base class for agent-related errors"""
    pass


class AgentInitializationError(AgentError):
    """Raised when agent initialization fails"""
    
    def __init__(self, agent_type: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Failed to initialize {agent_type} agent",
            error_code="AGENT_INITIALIZATION_ERROR",
            details={'agent_type': agent_type},
            cause=cause
        )


class AgentExecutionError(AgentError):
    """Raised when agent execution fails"""
    
    def __init__(self, agent_type: str, task: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Agent execution failed for task: {task}",
            error_code="AGENT_EXECUTION_ERROR",
            details={'agent_type': agent_type, 'task': task},
            cause=cause
        )


class WorkflowError(AgentError):
    """Raised when workflow execution fails"""
    
    def __init__(self, workflow_name: str, step: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Workflow '{workflow_name}' failed at step: {step}",
            error_code="WORKFLOW_ERROR",
            details={'workflow_name': workflow_name, 'step': step},
            cause=cause
        )


# API Exceptions
class APIError(BaseAppException):
    """Base class for API-related errors"""
    pass


class ValidationError(APIError):
    """Raised when request validation fails"""
    
    def __init__(self, field: str, value: Any, constraint: str, message: Optional[str] = None):
        super().__init__(
            message or f"Validation failed for field '{field}': {constraint}",
            error_code="VALIDATION_ERROR",
            details={
                'field': field,
                'value': str(value),
                'constraint': constraint
            }
        )


class AuthenticationError(APIError):
    """Raised when authentication fails"""
    
    def __init__(self, message: Optional[str] = None):
        super().__init__(
            message or "Authentication failed",
            error_code="AUTHENTICATION_ERROR"
        )


class AuthorizationError(APIError):
    """Raised when authorization fails"""
    
    def __init__(self, resource: str, action: str, message: Optional[str] = None):
        super().__init__(
            message or f"Not authorized to {action} {resource}",
            error_code="AUTHORIZATION_ERROR",
            details={'resource': resource, 'action': action}
        )


class RateLimitExceededError(APIError):
    """Raised when rate limit is exceeded"""
    
    def __init__(self, limit: int, window_seconds: int, message: Optional[str] = None):
        super().__init__(
            message or f"Rate limit exceeded: {limit} requests per {window_seconds} seconds",
            error_code="RATE_LIMIT_EXCEEDED",
            details={'limit': limit, 'window_seconds': window_seconds}
        )


# WebSocket Exceptions
class WebSocketError(BaseAppException):
    """Base class for WebSocket-related errors"""
    pass


class WebSocketConnectionError(WebSocketError):
    """Raised when WebSocket connection fails"""
    
    def __init__(self, client_id: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"WebSocket connection failed for client {client_id}",
            error_code="WEBSOCKET_CONNECTION_ERROR",
            details={'client_id': client_id},
            cause=cause
        )


class WebSocketMessageError(WebSocketError):
    """Raised when WebSocket message processing fails"""
    
    def __init__(self, client_id: str, message_type: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Failed to process WebSocket message of type '{message_type}'",
            error_code="WEBSOCKET_MESSAGE_ERROR",
            details={'client_id': client_id, 'message_type': message_type},
            cause=cause
        )


# Data Exceptions
class DataError(BaseAppException):
    """Base class for data-related errors"""
    pass


class DataValidationError(DataError):
    """Raised when data validation fails"""
    
    def __init__(self, data_type: str, validation_rule: str, message: Optional[str] = None):
        super().__init__(
            message or f"Data validation failed for {data_type}: {validation_rule}",
            error_code="DATA_VALIDATION_ERROR",
            details={'data_type': data_type, 'validation_rule': validation_rule}
        )


class DataTransformationError(DataError):
    """Raised when data transformation fails"""
    
    def __init__(self, source_format: str, target_format: str, message: Optional[str] = None, cause: Optional[Exception] = None):
        super().__init__(
            message or f"Failed to transform data from {source_format} to {target_format}",
            error_code="DATA_TRANSFORMATION_ERROR",
            details={'source_format': source_format, 'target_format': target_format},
            cause=cause
        )


# Resource Exceptions
class ResourceError(BaseAppException):
    """Base class for resource-related errors"""
    pass


class ResourceNotFoundError(ResourceError):
    """Raised when a resource is not found"""
    
    def __init__(self, resource_type: str, resource_id: str, message: Optional[str] = None):
        super().__init__(
            message or f"{resource_type} with ID '{resource_id}' not found",
            error_code="RESOURCE_NOT_FOUND",
            details={'resource_type': resource_type, 'resource_id': resource_id}
        )


class ResourceUnavailableError(ResourceError):
    """Raised when a resource is temporarily unavailable"""
    
    def __init__(self, resource_type: str, reason: str, retry_after: Optional[int] = None):
        super().__init__(
            f"{resource_type} is temporarily unavailable: {reason}",
            error_code="RESOURCE_UNAVAILABLE",
            details={
                'resource_type': resource_type,
                'reason': reason,
                'retry_after': retry_after
            }
        )


class ResourceExhaustedError(ResourceError):
    """Raised when resources are exhausted"""
    
    def __init__(self, resource_type: str, limit: int, current: int, message: Optional[str] = None):
        super().__init__(
            message or f"{resource_type} limit exceeded: {current}/{limit}",
            error_code="RESOURCE_EXHAUSTED",
            details={
                'resource_type': resource_type,
                'limit': limit,
                'current': current
            }
        )


# Utility functions for exception handling
def handle_exception(exception: Exception) -> BaseAppException:
    """Convert standard exceptions to application exceptions"""
    if isinstance(exception, BaseAppException):
        return exception
    
    # Map common exceptions
    exception_mapping = {
        ConnectionRefusedError: lambda e: ConnectionError("Connection refused", cause=e),
        TimeoutError: lambda e: SearchTimeoutError(30.0, "unknown", cause=e),
        ValueError: lambda e: ValidationError("unknown", str(e), "valid value", cause=e),
        KeyError: lambda e: ResourceNotFoundError("key", str(e), cause=e),
        FileNotFoundError: lambda e: ResourceNotFoundError("file", str(e), cause=e),
    }
    
    exception_type = type(exception)
    if exception_type in exception_mapping:
        return exception_mapping[exception_type](exception)
    
    # Default to generic application exception
    return BaseAppException(
        message=str(exception),
        error_code="UNKNOWN_ERROR",
        cause=exception
    )


def format_exception_for_response(exception: BaseAppException) -> Dict[str, Any]:
    """Format exception for API response"""
    return {
        'error': exception.error_code,
        'message': exception.message,
        'details': exception.details,
        'timestamp': exception.timestamp.isoformat()
    }