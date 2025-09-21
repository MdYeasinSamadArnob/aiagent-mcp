"""
Comprehensive Error Handling Middleware for FastAPI
"""
import traceback
import json
from typing import Dict, Any, Optional, Union
from datetime import datetime
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from fastapi import HTTPException, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..utils.exceptions import (
    BaseAppException, ConfigurationError, ConnectionError, SearchError,
    AIError, AgentError, APIError, WebSocketError, DataError, ResourceError
)
from ..utils.logging import get_logger


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """Middleware for comprehensive error handling"""
    
    def __init__(self, app, debug: bool = False):
        super().__init__(app)
        self.debug = debug
        self.logger = get_logger(__name__)
        
        # Error statistics
        self.error_stats = {
            'total_errors': 0,
            'error_types': {},
            'error_rates': {},
            'last_error': None
        }
    
    async def dispatch(self, request: Request, call_next):
        """Process request and handle any errors"""
        
        start_time = datetime.utcnow()
        
        try:
            # Process the request
            response = await call_next(request)
            return response
            
        except Exception as exc:
            # Handle the exception
            return await self._handle_exception(request, exc, start_time)
    
    async def _handle_exception(self, request: Request, exc: Exception, start_time: datetime) -> JSONResponse:
        """Handle different types of exceptions"""
        
        # Calculate request duration
        duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        
        # Update error statistics
        self._update_error_stats(exc)
        
        # Log the error
        await self._log_error(request, exc, duration_ms)
        
        # Handle specific exception types
        if isinstance(exc, BaseAppException):
            return await self._handle_app_exception(request, exc)
        elif isinstance(exc, HTTPException):
            return await self._handle_http_exception(request, exc)
        elif isinstance(exc, RequestValidationError):
            return await self._handle_validation_exception(request, exc)
        else:
            return await self._handle_generic_exception(request, exc)
    
    async def _handle_app_exception(self, request: Request, exc: BaseAppException) -> JSONResponse:
        """Handle application-specific exceptions"""
        
        # Determine status code based on exception type
        status_code = self._get_status_code_for_exception(exc)
        
        # Create error response
        error_response = {
            'error': {
                'type': exc.__class__.__name__,
                'code': exc.error_code,
                'message': exc.message,
                'timestamp': exc.timestamp.isoformat(),
                'request_id': self._get_request_id(request)
            }
        }
        
        # Add details in debug mode or for certain error types
        if self.debug or isinstance(exc, (ValidationError, ConfigurationError)):
            error_response['error']['details'] = exc.details
        
        # Add cause information if available
        if exc.cause and self.debug:
            error_response['error']['cause'] = str(exc.cause)
        
        # Add suggestions for certain error types
        if isinstance(exc, SearchError):
            error_response['error']['suggestions'] = self._get_search_error_suggestions(exc)
        elif isinstance(exc, ConfigurationError):
            error_response['error']['suggestions'] = self._get_config_error_suggestions(exc)
        
        return JSONResponse(
            status_code=status_code,
            content=error_response,
            headers={'X-Error-Type': exc.__class__.__name__}
        )
    
    async def _handle_http_exception(self, request: Request, exc: HTTPException) -> JSONResponse:
        """Handle FastAPI HTTP exceptions"""
        
        error_response = {
            'error': {
                'type': 'HTTPException',
                'code': f'HTTP_{exc.status_code}',
                'message': exc.detail,
                'timestamp': datetime.utcnow().isoformat(),
                'request_id': self._get_request_id(request)
            }
        }
        
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response,
            headers=getattr(exc, 'headers', None) or {}
        )
    
    async def _handle_validation_exception(self, request: Request, exc: RequestValidationError) -> JSONResponse:
        """Handle request validation exceptions"""
        
        # Format validation errors
        validation_errors = []
        for error in exc.errors():
            validation_errors.append({
                'field': '.'.join(str(loc) for loc in error['loc']),
                'message': error['msg'],
                'type': error['type'],
                'input': error.get('input')
            })
        
        error_response = {
            'error': {
                'type': 'ValidationError',
                'code': 'VALIDATION_FAILED',
                'message': 'Request validation failed',
                'timestamp': datetime.utcnow().isoformat(),
                'request_id': self._get_request_id(request),
                'validation_errors': validation_errors
            }
        }
        
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=error_response
        )
    
    async def _handle_generic_exception(self, request: Request, exc: Exception) -> JSONResponse:
        """Handle generic exceptions"""
        
        error_response = {
            'error': {
                'type': 'InternalServerError',
                'code': 'INTERNAL_ERROR',
                'message': 'An internal server error occurred',
                'timestamp': datetime.utcnow().isoformat(),
                'request_id': self._get_request_id(request)
            }
        }
        
        # Add exception details in debug mode
        if self.debug:
            error_response['error']['details'] = {
                'exception_type': exc.__class__.__name__,
                'exception_message': str(exc),
                'traceback': traceback.format_exc()
            }
        
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=error_response
        )
    
    def _get_status_code_for_exception(self, exc: BaseAppException) -> int:
        """Get appropriate HTTP status code for application exception"""
        
        status_code_mapping = {
            # Configuration errors
            ConfigurationError: status.HTTP_500_INTERNAL_SERVER_ERROR,
            
            # Connection errors
            ConnectionError: status.HTTP_503_SERVICE_UNAVAILABLE,
            
            # Search errors
            SearchError: status.HTTP_400_BAD_REQUEST,
            InvalidQueryError: status.HTTP_400_BAD_REQUEST,
            IndexNotFoundError: status.HTTP_404_NOT_FOUND,
            SearchTimeoutError: status.HTTP_408_REQUEST_TIMEOUT,
            SearchExecutionError: status.HTTP_500_INTERNAL_SERVER_ERROR,
            
            # AI errors
            AIError: status.HTTP_503_SERVICE_UNAVAILABLE,
            ModelNotAvailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
            ModelResponseError: status.HTTP_502_BAD_GATEWAY,
            TokenLimitExceededError: status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            
            # Agent errors
            AgentError: status.HTTP_500_INTERNAL_SERVER_ERROR,
            
            # API errors
            APIError: status.HTTP_400_BAD_REQUEST,
            ValidationError: status.HTTP_422_UNPROCESSABLE_ENTITY,
            AuthenticationError: status.HTTP_401_UNAUTHORIZED,
            AuthorizationError: status.HTTP_403_FORBIDDEN,
            RateLimitExceededError: status.HTTP_429_TOO_MANY_REQUESTS,
            
            # WebSocket errors
            WebSocketError: status.HTTP_400_BAD_REQUEST,
            
            # Data errors
            DataError: status.HTTP_400_BAD_REQUEST,
            
            # Resource errors
            ResourceError: status.HTTP_404_NOT_FOUND,
            ResourceNotFoundError: status.HTTP_404_NOT_FOUND,
            ResourceUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
            ResourceExhaustedError: status.HTTP_507_INSUFFICIENT_STORAGE,
        }
        
        # Get status code for exception type or its parent classes
        for exc_type, status_code in status_code_mapping.items():
            if isinstance(exc, exc_type):
                return status_code
        
        # Default to 500 for unknown application exceptions
        return status.HTTP_500_INTERNAL_SERVER_ERROR
    
    def _get_search_error_suggestions(self, exc: SearchError) -> list:
        """Get suggestions for search errors"""
        
        suggestions = []
        
        if isinstance(exc, InvalidQueryError):
            suggestions.extend([
                "Check your query syntax",
                "Try using simpler search terms",
                "Ensure special characters are properly escaped"
            ])
        elif isinstance(exc, IndexNotFoundError):
            suggestions.extend([
                "Verify the index name is correct",
                "Check available indices using the /indices endpoint",
                "Contact administrator if the index should exist"
            ])
        elif isinstance(exc, SearchTimeoutError):
            suggestions.extend([
                "Try a more specific query to reduce search scope",
                "Consider breaking complex queries into smaller parts",
                "Check system load and try again later"
            ])
        else:
            suggestions.extend([
                "Try rephrasing your search query",
                "Check the search documentation for query examples"
            ])
        
        return suggestions
    
    def _get_config_error_suggestions(self, exc: ConfigurationError) -> list:
        """Get suggestions for configuration errors"""
        
        suggestions = [
            "Check your environment variables",
            "Verify configuration file syntax",
            "Ensure all required settings are provided",
            "Contact administrator for configuration assistance"
        ]
        
        return suggestions
    
    def _get_request_id(self, request: Request) -> str:
        """Get or generate request ID"""
        
        # Try to get request ID from headers
        request_id = request.headers.get('X-Request-ID')
        if not request_id:
            # Generate a simple request ID
            request_id = f"req_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}"
        
        return request_id
    
    async def _log_error(self, request: Request, exc: Exception, duration_ms: float):
        """Log error with context information"""
        
        # Prepare log context
        log_context = {
            'request_id': self._get_request_id(request),
            'method': request.method,
            'url': str(request.url),
            'user_agent': request.headers.get('User-Agent'),
            'client_ip': self._get_client_ip(request),
            'duration_ms': duration_ms,
            'exception_type': exc.__class__.__name__,
            'exception_message': str(exc)
        }
        
        # Add application exception details
        if isinstance(exc, BaseAppException):
            log_context.update({
                'error_code': exc.error_code,
                'error_details': exc.details
            })
        
        # Log at appropriate level
        if isinstance(exc, (ValidationError, InvalidQueryError)):
            self.logger.warning("Request validation error", extra=log_context)
        elif isinstance(exc, (ConnectionError, ResourceUnavailableError)):
            self.logger.error("Service unavailable error", extra=log_context)
        elif isinstance(exc, BaseAppException):
            self.logger.error("Application error", extra=log_context)
        else:
            self.logger.error("Unhandled exception", extra=log_context, exc_info=True)
    
    def _get_client_ip(self, request: Request) -> str:
        """Get client IP address"""
        
        # Check for forwarded headers
        forwarded_for = request.headers.get('X-Forwarded-For')
        if forwarded_for:
            return forwarded_for.split(',')[0].strip()
        
        real_ip = request.headers.get('X-Real-IP')
        if real_ip:
            return real_ip
        
        # Fallback to client host
        if hasattr(request, 'client') and request.client:
            return request.client.host
        
        return 'unknown'
    
    def _update_error_stats(self, exc: Exception):
        """Update error statistics"""
        
        self.error_stats['total_errors'] += 1
        
        # Update error type counts
        exc_type = exc.__class__.__name__
        if exc_type not in self.error_stats['error_types']:
            self.error_stats['error_types'][exc_type] = 0
        self.error_stats['error_types'][exc_type] += 1
        
        # Update last error
        self.error_stats['last_error'] = {
            'type': exc_type,
            'message': str(exc),
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get error statistics"""
        return self.error_stats.copy()
    
    def reset_error_statistics(self):
        """Reset error statistics"""
        self.error_stats = {
            'total_errors': 0,
            'error_types': {},
            'error_rates': {},
            'last_error': None
        }


# Exception handlers for specific cases
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Custom validation exception handler"""
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            'error': {
                'type': 'ValidationError',
                'code': 'VALIDATION_FAILED',
                'message': 'Request validation failed',
                'details': [
                    {
                        'field': '.'.join(str(loc) for loc in error['loc']),
                        'message': error['msg'],
                        'type': error['type']
                    }
                    for error in exc.errors()
                ]
            }
        }
    )


async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler"""
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            'error': {
                'type': 'HTTPException',
                'code': f'HTTP_{exc.status_code}',
                'message': exc.detail,
                'timestamp': datetime.utcnow().isoformat()
            }
        }
    )


async def app_exception_handler(request: Request, exc: BaseAppException):
    """Custom application exception handler"""
    
    return JSONResponse(
        status_code=500,  # Will be overridden by middleware
        content=exc.to_dict()
    )