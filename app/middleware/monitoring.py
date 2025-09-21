"""
Monitoring and Metrics Middleware for FastAPI
"""
import time
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from collections import defaultdict, deque
import psutil
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from ..utils.logging import get_logger


class MonitoringMiddleware(BaseHTTPMiddleware):
    """Middleware for monitoring and metrics collection"""
    
    def __init__(self, app, enable_detailed_metrics: bool = True):
        super().__init__(app)
        self.enable_detailed_metrics = enable_detailed_metrics
        self.logger = get_logger(__name__)
        
        # Metrics storage
        self.metrics = {
            'requests': {
                'total': 0,
                'by_method': defaultdict(int),
                'by_endpoint': defaultdict(int),
                'by_status': defaultdict(int),
                'response_times': deque(maxlen=1000),  # Last 1000 requests
                'errors': 0,
                'active_requests': 0
            },
            'system': {
                'cpu_percent': 0.0,
                'memory_percent': 0.0,
                'memory_used_mb': 0.0,
                'disk_usage_percent': 0.0,
                'network_io': {'bytes_sent': 0, 'bytes_recv': 0}
            },
            'performance': {
                'avg_response_time': 0.0,
                'p95_response_time': 0.0,
                'p99_response_time': 0.0,
                'requests_per_second': 0.0,
                'error_rate': 0.0
            },
            'health': {
                'status': 'healthy',
                'last_check': datetime.utcnow(),
                'uptime_seconds': 0,
                'checks': {
                    'database': 'unknown',
                    'elasticsearch': 'unknown',
                    'ollama': 'unknown',
                    'mcp_server': 'unknown'
                }
            }
        }
        
        # Time-based metrics
        self.start_time = datetime.utcnow()
        self.request_times = deque(maxlen=100)  # For RPS calculation
        
        # Background monitoring task will be started later
        self.monitoring_task = None
    
    async def dispatch(self, request: Request, call_next):
        """Process request and collect metrics"""
        
        # Start background monitoring task if not already started
        if self.enable_detailed_metrics and self.monitoring_task is None:
            self.monitoring_task = asyncio.create_task(self._background_monitoring())
        
        start_time = time.time()
        
        # Increment active requests
        self.metrics['requests']['active_requests'] += 1
        
        try:
            # Process the request
            response = await call_next(request)
            
            # Calculate response time
            response_time = time.time() - start_time
            
            # Update metrics
            await self._update_request_metrics(request, response, response_time)
            
            # Add response headers
            response.headers['X-Response-Time'] = f"{response_time:.3f}s"
            response.headers['X-Request-ID'] = self._get_request_id(request)
            
            return response
            
        except Exception as exc:
            # Handle errors
            response_time = time.time() - start_time
            await self._update_error_metrics(request, exc, response_time)
            raise
        
        finally:
            # Decrement active requests
            self.metrics['requests']['active_requests'] -= 1
    
    async def _update_request_metrics(self, request: Request, response: Response, response_time: float):
        """Update request metrics"""
        
        # Basic metrics
        self.metrics['requests']['total'] += 1
        self.metrics['requests']['by_method'][request.method] += 1
        self.metrics['requests']['by_status'][response.status_code] += 1
        self.metrics['requests']['response_times'].append(response_time)
        
        # Endpoint metrics
        endpoint = self._get_endpoint_name(request)
        self.metrics['requests']['by_endpoint'][endpoint] += 1
        
        # Error tracking
        if response.status_code >= 400:
            self.metrics['requests']['errors'] += 1
        
        # Time-based metrics for RPS calculation
        self.request_times.append(datetime.utcnow())
        
        # Update performance metrics
        await self._update_performance_metrics()
    
    async def _update_error_metrics(self, request: Request, exc: Exception, response_time: float):
        """Update error metrics"""
        
        self.metrics['requests']['total'] += 1
        self.metrics['requests']['errors'] += 1
        self.metrics['requests']['by_method'][request.method] += 1
        self.metrics['requests']['by_status'][500] += 1  # Assume 500 for unhandled exceptions
        self.metrics['requests']['response_times'].append(response_time)
        
        # Endpoint metrics
        endpoint = self._get_endpoint_name(request)
        self.metrics['requests']['by_endpoint'][endpoint] += 1
        
        # Time-based metrics
        self.request_times.append(datetime.utcnow())
        
        # Update performance metrics
        await self._update_performance_metrics()
    
    async def _update_performance_metrics(self):
        """Update performance metrics"""
        
        response_times = list(self.metrics['requests']['response_times'])
        
        if response_times:
            # Average response time
            self.metrics['performance']['avg_response_time'] = sum(response_times) / len(response_times)
            
            # Percentiles
            sorted_times = sorted(response_times)
            n = len(sorted_times)
            
            if n > 0:
                p95_index = int(0.95 * n)
                p99_index = int(0.99 * n)
                
                self.metrics['performance']['p95_response_time'] = sorted_times[min(p95_index, n-1)]
                self.metrics['performance']['p99_response_time'] = sorted_times[min(p99_index, n-1)]
        
        # Requests per second
        now = datetime.utcnow()
        recent_requests = [t for t in self.request_times if (now - t).total_seconds() <= 60]
        self.metrics['performance']['requests_per_second'] = len(recent_requests) / 60.0
        
        # Error rate
        total_requests = self.metrics['requests']['total']
        if total_requests > 0:
            self.metrics['performance']['error_rate'] = (
                self.metrics['requests']['errors'] / total_requests * 100
            )
    
    async def _background_monitoring(self):
        """Background task for system monitoring"""
        
        while True:
            try:
                await self._update_system_metrics()
                await self._update_health_metrics()
                await asyncio.sleep(30)  # Update every 30 seconds
            except Exception as exc:
                self.logger.error(f"Error in background monitoring: {exc}")
                await asyncio.sleep(60)  # Wait longer on error
    
    async def _update_system_metrics(self):
        """Update system metrics"""
        
        try:
            # CPU usage
            self.metrics['system']['cpu_percent'] = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            self.metrics['system']['memory_percent'] = memory.percent
            self.metrics['system']['memory_used_mb'] = memory.used / (1024 * 1024)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            self.metrics['system']['disk_usage_percent'] = (disk.used / disk.total) * 100
            
            # Network I/O
            network = psutil.net_io_counters()
            self.metrics['system']['network_io'] = {
                'bytes_sent': network.bytes_sent,
                'bytes_recv': network.bytes_recv
            }
            
        except Exception as exc:
            self.logger.warning(f"Failed to update system metrics: {exc}")
    
    async def _update_health_metrics(self):
        """Update health metrics"""
        
        # Update uptime
        uptime = datetime.utcnow() - self.start_time
        self.metrics['health']['uptime_seconds'] = uptime.total_seconds()
        self.metrics['health']['last_check'] = datetime.utcnow()
        
        # Determine overall health status
        error_rate = self.metrics['performance']['error_rate']
        cpu_percent = self.metrics['system']['cpu_percent']
        memory_percent = self.metrics['system']['memory_percent']
        
        if error_rate > 10 or cpu_percent > 90 or memory_percent > 90:
            self.metrics['health']['status'] = 'unhealthy'
        elif error_rate > 5 or cpu_percent > 70 or memory_percent > 70:
            self.metrics['health']['status'] = 'degraded'
        else:
            self.metrics['health']['status'] = 'healthy'
    
    def _get_endpoint_name(self, request: Request) -> str:
        """Get normalized endpoint name"""
        
        path = request.url.path
        
        # Normalize common patterns
        if path.startswith('/api/'):
            path = path[4:]  # Remove /api prefix
        
        # Replace path parameters with placeholders
        path_parts = path.split('/')
        normalized_parts = []
        
        for part in path_parts:
            if part.isdigit():
                normalized_parts.append('{id}')
            elif len(part) > 20:  # Likely a UUID or long identifier
                normalized_parts.append('{uuid}')
            else:
                normalized_parts.append(part)
        
        return '/'.join(normalized_parts) or '/'
    
    def _get_request_id(self, request: Request) -> str:
        """Get or generate request ID"""
        
        request_id = request.headers.get('X-Request-ID')
        if not request_id:
            request_id = f"req_{int(time.time() * 1000)}"
        
        return request_id
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get all metrics"""
        
        # Create a copy of metrics with additional computed values
        metrics_copy = {
            'requests': dict(self.metrics['requests']),
            'system': dict(self.metrics['system']),
            'performance': dict(self.metrics['performance']),
            'health': dict(self.metrics['health'])
        }
        
        # Convert deque to list for JSON serialization
        metrics_copy['requests']['response_times'] = list(self.metrics['requests']['response_times'])
        
        # Add computed metrics
        metrics_copy['computed'] = {
            'uptime_formatted': self._format_uptime(self.metrics['health']['uptime_seconds']),
            'memory_used_gb': self.metrics['system']['memory_used_mb'] / 1024,
            'requests_per_minute': self.metrics['performance']['requests_per_second'] * 60,
            'success_rate': 100 - self.metrics['performance']['error_rate']
        }
        
        return metrics_copy
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get health status"""
        
        return {
            'status': self.metrics['health']['status'],
            'timestamp': self.metrics['health']['last_check'].isoformat(),
            'uptime_seconds': self.metrics['health']['uptime_seconds'],
            'checks': dict(self.metrics['health']['checks']),
            'metrics': {
                'error_rate': self.metrics['performance']['error_rate'],
                'avg_response_time': self.metrics['performance']['avg_response_time'],
                'requests_per_second': self.metrics['performance']['requests_per_second'],
                'active_requests': self.metrics['requests']['active_requests'],
                'cpu_percent': self.metrics['system']['cpu_percent'],
                'memory_percent': self.metrics['system']['memory_percent']
            }
        }
    
    def _format_uptime(self, seconds: float) -> str:
        """Format uptime in human-readable format"""
        
        uptime = timedelta(seconds=int(seconds))
        days = uptime.days
        hours, remainder = divmod(uptime.seconds, 3600)
        minutes, _ = divmod(remainder, 60)
        
        if days > 0:
            return f"{days}d {hours}h {minutes}m"
        elif hours > 0:
            return f"{hours}h {minutes}m"
        else:
            return f"{minutes}m"
    
    def reset_metrics(self):
        """Reset all metrics"""
        
        self.metrics['requests'] = {
            'total': 0,
            'by_method': defaultdict(int),
            'by_endpoint': defaultdict(int),
            'by_status': defaultdict(int),
            'response_times': deque(maxlen=1000),
            'errors': 0,
            'active_requests': 0
        }
        
        self.metrics['performance'] = {
            'avg_response_time': 0.0,
            'p95_response_time': 0.0,
            'p99_response_time': 0.0,
            'requests_per_second': 0.0,
            'error_rate': 0.0
        }
        
        self.request_times.clear()
        self.start_time = datetime.utcnow()


class HealthCheckService:
    """Service for health checks"""
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self.checks = {}
    
    def register_check(self, name: str, check_func):
        """Register a health check function"""
        self.checks[name] = check_func
    
    async def run_checks(self) -> Dict[str, Any]:
        """Run all health checks"""
        
        results = {}
        overall_status = 'healthy'
        
        for name, check_func in self.checks.items():
            try:
                result = await check_func()
                results[name] = result
                
                if result.get('status') != 'healthy':
                    overall_status = 'unhealthy'
                    
            except Exception as exc:
                self.logger.error(f"Health check '{name}' failed: {exc}")
                results[name] = {
                    'status': 'unhealthy',
                    'error': str(exc),
                    'timestamp': datetime.utcnow().isoformat()
                }
                overall_status = 'unhealthy'
        
        return {
            'status': overall_status,
            'timestamp': datetime.utcnow().isoformat(),
            'checks': results
        }