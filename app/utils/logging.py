"""
Comprehensive logging configuration with structured logging and monitoring
"""
import logging
import logging.handlers
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from contextlib import contextmanager
import asyncio
from functools import wraps


class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured JSON logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        # Create base log entry
        log_entry = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        # Add exception information if present
        if record.exc_info:
            log_entry['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname', 
                          'filename', 'module', 'lineno', 'funcName', 'created', 
                          'msecs', 'relativeCreated', 'thread', 'threadName', 
                          'processName', 'process', 'getMessage', 'exc_info', 
                          'exc_text', 'stack_info']:
                log_entry[key] = value
        
        return json.dumps(log_entry, default=str, ensure_ascii=False)


class AsyncFileHandler(logging.handlers.RotatingFileHandler):
    """Async-safe file handler for high-performance logging"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._write_queue = asyncio.Queue() if asyncio.get_event_loop().is_running() else None
        self._writer_task = None
    
    async def _async_writer(self):
        """Async writer coroutine"""
        while True:
            try:
                record = await self._write_queue.get()
                if record is None:  # Shutdown signal
                    break
                super().emit(record)
                self._write_queue.task_done()
            except Exception as e:
                print(f"Logging error: {e}", file=sys.stderr)
    
    def emit(self, record):
        """Emit log record asynchronously if possible"""
        if self._write_queue and not self._write_queue.full():
            try:
                self._write_queue.put_nowait(record)
                if not self._writer_task or self._writer_task.done():
                    self._writer_task = asyncio.create_task(self._async_writer())
            except asyncio.QueueFull:
                # Fallback to synchronous logging
                super().emit(record)
        else:
            super().emit(record)


class LoggerManager:
    """Centralized logger management with configuration"""
    
    def __init__(self):
        self.loggers: Dict[str, logging.Logger] = {}
        self.handlers: Dict[str, logging.Handler] = {}
        self.configured = False
    
    def setup_logging(self, 
                     log_level: str = "INFO",
                     log_dir: Optional[str] = None,
                     enable_console: bool = True,
                     enable_file: bool = True,
                     enable_structured: bool = True,
                     max_file_size: int = 10 * 1024 * 1024,  # 10MB
                     backup_count: int = 5):
        """Setup comprehensive logging configuration"""
        
        if self.configured:
            return
        
        # Create log directory if specified
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        root_logger.handlers.clear()
        
        # Console handler
        if enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            if enable_structured:
                console_handler.setFormatter(StructuredFormatter())
            else:
                console_handler.setFormatter(
                    logging.Formatter(
                        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                    )
                )
            root_logger.addHandler(console_handler)
            self.handlers['console'] = console_handler
        
        # File handlers
        if enable_file and log_dir:
            # Main application log
            app_handler = AsyncFileHandler(
                filename=Path(log_dir) / 'app.log',
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding='utf-8'
            )
            app_handler.setFormatter(StructuredFormatter() if enable_structured 
                                   else logging.Formatter(
                                       '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                                   ))
            root_logger.addHandler(app_handler)
            self.handlers['app_file'] = app_handler
            
            # Error log (ERROR and CRITICAL only)
            error_handler = AsyncFileHandler(
                filename=Path(log_dir) / 'error.log',
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding='utf-8'
            )
            error_handler.setLevel(logging.ERROR)
            error_handler.setFormatter(StructuredFormatter() if enable_structured 
                                     else logging.Formatter(
                                         '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                                     ))
            root_logger.addHandler(error_handler)
            self.handlers['error_file'] = error_handler
            
            # Access log for API requests
            access_handler = AsyncFileHandler(
                filename=Path(log_dir) / 'access.log',
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding='utf-8'
            )
            access_handler.setFormatter(StructuredFormatter())
            access_logger = logging.getLogger('access')
            access_logger.addHandler(access_handler)
            access_logger.setLevel(logging.INFO)
            access_logger.propagate = False
            self.handlers['access_file'] = access_handler
        
        self.configured = True
    
    def get_logger(self, name: str) -> logging.Logger:
        """Get or create a logger with the given name"""
        if name not in self.loggers:
            self.loggers[name] = logging.getLogger(name)
        return self.loggers[name]
    
    def shutdown(self):
        """Shutdown all handlers gracefully"""
        for handler in self.handlers.values():
            handler.close()
        self.handlers.clear()
        self.loggers.clear()
        self.configured = False


# Global logger manager instance
logger_manager = LoggerManager()


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance"""
    return logger_manager.get_logger(name)


def setup_logging(**kwargs):
    """Setup logging configuration"""
    logger_manager.setup_logging(**kwargs)


@contextmanager
def log_context(**context):
    """Context manager for adding context to log messages"""
    logger = get_logger(__name__)
    old_factory = logging.getLogRecordFactory()
    
    def record_factory(*args, **kwargs):
        record = old_factory(*args, **kwargs)
        for key, value in context.items():
            setattr(record, key, value)
        return record
    
    logging.setLogRecordFactory(record_factory)
    try:
        yield logger
    finally:
        logging.setLogRecordFactory(old_factory)


def log_execution_time(logger: Optional[logging.Logger] = None):
    """Decorator to log function execution time"""
    def decorator(func):
        nonlocal logger
        if logger is None:
            logger = get_logger(func.__module__)
        
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = datetime.utcnow()
            try:
                result = await func(*args, **kwargs)
                execution_time = (datetime.utcnow() - start_time).total_seconds()
                logger.info(
                    f"Function {func.__name__} completed",
                    extra={
                        'function': func.__name__,
                        'execution_time': execution_time,
                        'status': 'success'
                    }
                )
                return result
            except Exception as e:
                execution_time = (datetime.utcnow() - start_time).total_seconds()
                logger.error(
                    f"Function {func.__name__} failed",
                    extra={
                        'function': func.__name__,
                        'execution_time': execution_time,
                        'status': 'error',
                        'error': str(e)
                    },
                    exc_info=True
                )
                raise
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            start_time = datetime.utcnow()
            try:
                result = func(*args, **kwargs)
                execution_time = (datetime.utcnow() - start_time).total_seconds()
                logger.info(
                    f"Function {func.__name__} completed",
                    extra={
                        'function': func.__name__,
                        'execution_time': execution_time,
                        'status': 'success'
                    }
                )
                return result
            except Exception as e:
                execution_time = (datetime.utcnow() - start_time).total_seconds()
                logger.error(
                    f"Function {func.__name__} failed",
                    extra={
                        'function': func.__name__,
                        'execution_time': execution_time,
                        'status': 'error',
                        'error': str(e)
                    },
                    exc_info=True
                )
                raise
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    return decorator


def log_api_request(logger: Optional[logging.Logger] = None):
    """Decorator to log API requests and responses"""
    def decorator(func):
        nonlocal logger
        if logger is None:
            logger = get_logger('access')
        
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = datetime.utcnow()
            request_id = f"req_{int(start_time.timestamp() * 1000000)}"
            
            # Extract request information
            request_info = {
                'request_id': request_id,
                'function': func.__name__,
                'start_time': start_time.isoformat()
            }
            
            # Try to extract FastAPI request info if available
            for arg in args:
                if hasattr(arg, 'method') and hasattr(arg, 'url'):
                    request_info.update({
                        'method': arg.method,
                        'url': str(arg.url),
                        'client_ip': getattr(arg.client, 'host', None) if hasattr(arg, 'client') else None,
                        'user_agent': arg.headers.get('user-agent', None) if hasattr(arg, 'headers') else None
                    })
                    break
            
            logger.info("API request started", extra=request_info)
            
            try:
                result = await func(*args, **kwargs)
                execution_time = (datetime.utcnow() - start_time).total_seconds()
                
                response_info = request_info.copy()
                response_info.update({
                    'status': 'success',
                    'execution_time': execution_time,
                    'end_time': datetime.utcnow().isoformat()
                })
                
                logger.info("API request completed", extra=response_info)
                return result
                
            except Exception as e:
                execution_time = (datetime.utcnow() - start_time).total_seconds()
                
                error_info = request_info.copy()
                error_info.update({
                    'status': 'error',
                    'execution_time': execution_time,
                    'error': str(e),
                    'error_type': type(e).__name__,
                    'end_time': datetime.utcnow().isoformat()
                })
                
                logger.error("API request failed", extra=error_info, exc_info=True)
                raise
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else func
    return decorator


class MetricsLogger:
    """Logger for application metrics and monitoring"""
    
    def __init__(self, logger_name: str = 'metrics'):
        self.logger = get_logger(logger_name)
    
    def log_search_metrics(self, 
                          query: str,
                          indices: list,
                          result_count: int,
                          processing_time: float,
                          success: bool = True,
                          error: Optional[str] = None):
        """Log search operation metrics"""
        metrics = {
            'metric_type': 'search',
            'query': query,
            'indices': indices,
            'result_count': result_count,
            'processing_time': processing_time,
            'success': success
        }
        
        if error:
            metrics['error'] = error
        
        level = logging.INFO if success else logging.ERROR
        self.logger.log(level, "Search operation completed", extra=metrics)
    
    def log_connection_metrics(self, 
                             connection_type: str,
                             status: str,
                             response_time: Optional[float] = None,
                             error: Optional[str] = None):
        """Log connection metrics"""
        metrics = {
            'metric_type': 'connection',
            'connection_type': connection_type,
            'status': status
        }
        
        if response_time is not None:
            metrics['response_time'] = response_time
        
        if error:
            metrics['error'] = error
        
        level = logging.INFO if status == 'success' else logging.ERROR
        self.logger.log(level, f"{connection_type} connection {status}", extra=metrics)
    
    def log_system_metrics(self, 
                          active_connections: int,
                          memory_usage: Optional[float] = None,
                          cpu_usage: Optional[float] = None):
        """Log system performance metrics"""
        metrics = {
            'metric_type': 'system',
            'active_connections': active_connections
        }
        
        if memory_usage is not None:
            metrics['memory_usage'] = memory_usage
        
        if cpu_usage is not None:
            metrics['cpu_usage'] = cpu_usage
        
        self.logger.info("System metrics", extra=metrics)


# Global metrics logger instance
metrics_logger = MetricsLogger()


def log_search_metrics(**kwargs):
    """Log search metrics"""
    metrics_logger.log_search_metrics(**kwargs)


def log_connection_metrics(**kwargs):
    """Log connection metrics"""
    metrics_logger.log_connection_metrics(**kwargs)


def log_system_metrics(**kwargs):
    """Log system metrics"""
    metrics_logger.log_system_metrics(**kwargs)