"""
Security Module - API Access Control for Error Pattern Analyzer.

This module provides:
- API Key authentication middleware
- Rate limiting (rate limit)
- Request logging and auditing
"""

import os
import re
import time
import json
import hmac
import hashlib
import threading
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Optional, Dict, Any, Callable, Tuple
from functools import wraps

# Logger import with fallback for direct execution
try:
    from .logger import get_module_logger, log_exception
except ImportError:
    from logger import get_module_logger, log_exception

# Use the module logger with rotation
logger = get_module_logger(__name__)

# API Key configuration
API_KEY_ENV_VAR = "API_KEY"
API_KEYS_FILE = os.getenv("API_KEYS_FILE", "data/api_keys.json")


class SecurityError(Exception):
    """Base exception for security-related errors."""
    pass


class AuthenticationError(SecurityError):
    """Exception raised when authentication fails."""
    pass


class RateLimitError(SecurityError):
    """Exception raised when rate limit is exceeded."""
    pass


class AuthorizationError(SecurityError):
    """Exception raised when authorization fails."""
    pass


# ==================== API Key Management ====================

class APIKeyManager:
    """Manage API keys for authentication."""

    def __init__(self):
        self._api_keys: Dict[str, Dict[str, Any]] = {}
        self._key_lookup: Dict[str, str] = {}  # key -> name mapping
        self._lock = threading.Lock()
        self._load_api_keys()

    def _load_api_keys(self) -> None:
        """Load API keys from environment or file."""
        # Load from environment variable first
        env_api_key = os.getenv(API_KEY_ENV_VAR)
        if env_api_key:
            self._api_keys["ENV_API_KEY"] = {
                "name": "Environment API Key",
                "key": env_api_key,
                "created_at": datetime.now().isoformat(),
                "permissions": ["full_access"],
                "rate_limit": {"requests_per_minute": 60, "requests_per_hour": 1000}
            }
            self._key_lookup[env_api_key] = "ENV_API_KEY"
            logger.info("Loaded API key from environment variable")

        # Load from file if it exists
        if os.path.exists(API_KEYS_FILE):
            try:
                with open(API_KEYS_FILE, 'r', encoding='utf-8') as f:
                    keys_data = json.load(f)
                    for name, key_data in keys_data.items():
                        key = key_data.get("key")
                        if key and key not in self._key_lookup:
                            self._api_keys[name] = key_data
                            self._key_lookup[key] = name
                logger.info(f"Loaded {len(self._api_keys)} API keys from file")
            except Exception as e:
                logger.error(f"Failed to load API keys from file: {e}")

    def validate_api_key(self, api_key: str) -> Tuple[bool, Optional[str]]:
        """
        Validate an API key.

        Args:
            api_key: The API key to validate

        Returns:
            Tuple of (is_valid, key_name if valid)
        """
        with self._lock:
            key_name = self._key_lookup.get(api_key)
            if key_name and key_name in self._api_keys:
                return True, key_name
            return False, None

    def get_key_info(self, api_key: str) -> Optional[Dict[str, Any]]:
        """Get information about an API key."""
        with self._lock:
            key_name = self._key_lookup.get(api_key)
            if key_name and key_name in self._api_keys:
                key_data = self._api_keys[key_name].copy()
                # Remove the actual key from returned info
                key_data.pop("key", None)
                return key_data
            return None

    def list_api_keys(self) -> Dict[str, Any]:
        """List all API keys (without exposing actual keys)."""
        with self._lock:
            result = {}
            for name, data in self._api_keys.items():
                result[name] = {
                    "name": name,
                    "permissions": data.get("permissions", []),
                    "created_at": data.get("created_at"),
                    "rate_limit": data.get("rate_limit")
                }
            return result

    def add_api_key(self, name: str, permissions: Optional[list] = None,
                   rate_limit: Optional[Dict[str, int]] = None) -> Tuple[str, Dict[str, Any]]:
        """
        Generate a new API key.

        Args:
            name: Name/identifier for the key
            permissions: List of permissions (default: ["full_access"])
            rate_limit: Rate limit configuration

        Returns:
            Tuple of (generated_key, key_info)
        """
        with self._lock:
            # Generate secure key using HMAC
            timestamp = str(time.time())
            secret = os.getenv("API_KEY_SECRET", "default-secret-change-in-production")
            key_material = f"{name}:{timestamp}:{secret}"
            generated_key = hashlib.sha256(key_material.encode()).hexdigest()

            key_data = {
                "key": generated_key,
                "name": name,
                "created_at": datetime.now().isoformat(),
                "permissions": permissions or ["full_access"],
                "rate_limit": rate_limit or {"requests_per_minute": 60, "requests_per_hour": 1000}
            }

            self._api_keys[name] = key_data
            self._key_lookup[generated_key] = name

            # Save to file
            self._save_api_keys()

            logger.info(f"Created new API key: {name}")
            return generated_key, key_data

    def _save_api_keys(self) -> None:
        """Save API keys to file."""
        try:
            os.makedirs(os.path.dirname(API_KEYS_FILE), exist_ok=True)
            with open(API_KEYS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self._api_keys, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save API keys: {e}")


# Global API key manager instance
_api_key_manager = APIKeyManager()


def get_api_key_manager() -> APIKeyManager:
    """Get or create the global API key manager."""
    return _api_key_manager


# ==================== Rate Limiting ====================

class RateLimiter:
    """Rate limiter using sliding window algorithm."""

    def __init__(self, requests_per_minute: int = 60, requests_per_hour: int = 1000):
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour
        self._requests: Dict[str, list] = defaultdict(list)
        self._lock = threading.Lock()

    def _clean_old_requests(self, client_id: str) -> None:
        """Remove requests outside the time window."""
        now = time.time()
        one_minute_ago = now - 60
        one_hour_ago = now - 3600

        with self._lock:
            self._requests[client_id] = [
                ts for ts in self._requests[client_id]
                if ts > one_minute_ago
            ]
            self._requests[f"{client_id}:hour"] = [
                ts for ts in self._requests.get(f"{client_id}:hour", [])
                if ts > one_hour_ago
            ]

    def is_allowed(self, client_id: str) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if a request is allowed under rate limits.

        Args:
            client_id: Unique identifier for the client

        Returns:
            Tuple of (is_allowed, info_dict)
        """
        self._clean_old_requests(client_id)

        with self._lock:
            current_minute_count = len(self._requests[client_id])
            current_hour_count = len(self._requests.get(f"{client_id}:hour", []))

            if current_minute_count >= self.requests_per_minute:
                return False, {
                    "allowed": False,
                    "reason": "Rate limit exceeded (per minute)",
                    "retry_after": 60,
                    "current_minute_count": current_minute_count,
                    "limit_per_minute": self.requests_per_minute
                }

            if current_hour_count >= self.requests_per_hour:
                return False, {
                    "allowed": False,
                    "reason": "Rate limit exceeded (per hour)",
                    "retry_after": 3600,
                    "current_hour_count": current_hour_count,
                    "limit_per_hour": self.requests_per_hour
                }

            # Record this request
            now = time.time()
            self._requests[client_id].append(now)
            if f"{client_id}:hour" not in self._requests:
                self._requests[f"{client_id}:hour"] = []
            self._requests[f"{client_id}:hour"].append(now)

            return True, {
                "allowed": True,
                "remaining_minute": self.requests_per_minute - current_minute_count - 1,
                "remaining_hour": self.requests_per_hour - current_hour_count - 1
            }

    def reset(self, client_id: str) -> None:
        """Reset rate limits for a client."""
        with self._lock:
            if client_id in self._requests:
                del self._requests[client_id]
            key = f"{client_id}:hour"
            if key in self._requests:
                del self._requests[key]


# Global rate limiter instances
_rate_limiters: Dict[str, RateLimiter] = {}
_default_limiter = RateLimiter()


def get_rate_limiter(name: str = "default") -> RateLimiter:
    """Get a rate limiter instance."""
    if name not in _rate_limiters:
        # Create new limiter with default settings
        _rate_limiters[name] = RateLimiter()
    return _rate_limiters[name]


# ==================== Request Logging ====================

class RequestLogger:
    """Log and audit all API requests."""

    def __init__(self, max_log_lines: int = 10000):
        self.max_log_lines = max_log_lines
        self._logs: list = []
        self._lock = threading.Lock()

    def log_request(self, endpoint: str, method: str, client_id: Optional[str],
                   api_key_name: Optional[str], status_code: int,
                   response_time_ms: float, extra_data: Optional[Dict] = None) -> None:
        """
        Log a request.

        Args:
            endpoint: The API endpoint
            method: HTTP method
            client_id: Client identifier
            api_key_name: Name of the API key used
            status_code: HTTP status code
            response_time_ms: Response time in milliseconds
            extra_data: Additional data to log
        """
        request_log = {
            "timestamp": datetime.now().isoformat(),
            "endpoint": endpoint,
            "method": method,
            "client_id": client_id or "anonymous",
            "api_key_name": api_key_name,
            "status_code": status_code,
            "response_time_ms": response_time_ms,
            "extra_data": extra_data or {}
        }

        with self._lock:
            self._logs.append(request_log)
            # Keep only last max_log_lines
            if len(self._logs) > self.max_log_lines:
                self._logs = self._logs[-self.max_log_lines:]

    def get_recent_logs(self, limit: int = 100,
                       endpoint_filter: Optional[str] = None) -> list:
        """
        Get recent logs.

        Args:
            limit: Maximum number of logs to return
            endpoint_filter: Filter by endpoint

        Returns:
            List of log entries
        """
        with self._lock:
            if endpoint_filter:
                filtered = [log for log in self._logs
                           if log["endpoint"] == endpoint_filter]
                return filtered[-limit:]
            return self._logs[-limit:]

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of logged requests."""
        with self._lock:
            if not self._logs:
                return {"total_requests": 0}

            # Calculate statistics
            status_counts = defaultdict(int)
            endpoint_counts = defaultdict(int)
            total_time = 0.0

            for log in self._logs:
                status_counts[str(log["status_code"])] += 1
                endpoint_counts[log["endpoint"]] += 1
                total_time += log["response_time_ms"]

            return {
                "total_requests": len(self._logs),
                "time_range": {
                    "start": self._logs[0]["timestamp"],
                    "end": self._logs[-1]["timestamp"]
                },
                "status_codes": dict(status_counts),
                "endpoints": dict(endpoint_counts),
                "avg_response_time_ms": total_time / len(self._logs) if self._logs else 0
            }

    def clear_logs(self, older_than_minutes: Optional[int] = None) -> int:
        """
        Clear old logs.

        Args:
            older_than_minutes: Clear logs older than this many minutes

        Returns:
            Number of logs cleared
        """
        with self._lock:
            if older_than_minutes is None:
                count = len(self._logs)
                self._logs.clear()
                return count

            cutoff = datetime.now() - timedelta(minutes=older_than_minutes)
            old_count = len(self._logs)
            self._logs = [log for log in self._logs
                         if datetime.fromisoformat(log["timestamp"]) > cutoff]
            return old_count


# Global request logger instance
_request_logger = RequestLogger()


def get_request_logger() -> RequestLogger:
    """Get or create the global request logger."""
    return _request_logger


# ==================== Security Decorators ====================

def require_api_key(f: Callable) -> Callable:
    """
    Decorator to require API key authentication.

    Usage in Flask routes:
        @app.route('/api/endpoint')
        @require_api_key
        def endpoint():
            ...
    """
    from flask import request, jsonify

    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            # Get API key from header or query parameter
            api_key = request.headers.get('X-API-Key') or \
                     request.args.get('api_key') or \
                     request.json.get('api_key') if request.json else None

            if not api_key:
                logger.warning("Request without API key")
                return jsonify({
                    "success": False,
                    "error": "API key required. Please provide X-API-Key header."
                }), 401

            is_valid, key_name = get_api_key_manager().validate_api_key(api_key)
            if not is_valid:
                logger.warning(f"Invalid API key provided")
                return jsonify({
                    "success": False,
                    "error": "Invalid API key"
                }), 401

            # Store key info in g for use in request
            import flask
            flask.g.api_key_name = key_name
            flask.g.api_key_info = get_api_key_manager().get_key_info(api_key)

            return f(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in API key validation: {e}")
            log_exception(logger, e)
            return jsonify({
                "success": False,
                "error": "Internal server error"
            }), 500

    return decorated_function


def rate_limit(limit_name: str = "default") -> Callable:
    """
    Decorator to apply rate limiting.

    Usage in Flask routes:
        @app.route('/api/endpoint')
        @rate_limit("default")
        def endpoint():
            ...
    """
    from flask import request, jsonify

    limiter = get_rate_limiter(limit_name)

    def decorator(f: Callable) -> Callable:
        @wraps(f)
        def decorated_function(*args, **kwargs):
            try:
                # Get client ID from API key or IP
                client_id = getattr(request, 'api_key_name', None)
                if not client_id:
                    client_id = request.headers.get('X-API-Key') or \
                               request.remote_addr or "anonymous"

                is_allowed, info = limiter.is_allowed(client_id)
                if not is_allowed:
                    logger.warning(f"Rate limit exceeded for {client_id}: {info['reason']}")
                    response = jsonify({
                        "success": False,
                        "error": "Rate limit exceeded",
                        "retry_after": info.get("retry_after", 60),
                        "info": info
                    })
                    response.headers['X-RateLimit-Limit'] = str(info.get('limit_per_minute', 60))
                    response.headers['X-RateLimit-Remaining'] = '0'
                    response.headers['Retry-After'] = str(info.get('retry_after', 60))
                    return response, 429

                # Store rate limit info in g
                import flask
                flask.g.rate_limit_info = info

                return f(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error in rate limiting: {e}")
                log_exception(logger, e)
                return jsonify({
                    "success": False,
                    "error": "Internal server error"
                }), 500

        return decorated_function
    return decorator


def log_request(endpoint_name: str):
    """
    Decorator to log requests.

    Usage in Flask routes:
        @app.route('/api/endpoint')
        @log_request("extract_patterns")
        def endpoint():
            ...
    """
    from flask import request, g

    def decorator(f: Callable) -> Callable:
        @wraps(f)
        def decorated_function(*args, **kwargs):
            start_time = time.time()
            try:
                result = f(*args, **kwargs)

                # Get response status code
                if hasattr(result, 'status_code'):
                    status_code = result.status_code
                else:
                    status_code = 200 if result else 500

                # Calculate response time
                response_time_ms = (time.time() - start_time) * 1000

                # Log the request
                get_request_logger().log_request(
                    endpoint=endpoint_name,
                    method=request.method,
                    client_id=getattr(g, 'api_key_name', None),
                    api_key_name=getattr(g, 'api_key_name', None),
                    status_code=status_code,
                    response_time_ms=response_time_ms,
                    extra_data={
                        "path": request.path,
                        "args": dict(request.args) if request.args else None
                    }
                )

                return result
            except Exception as e:
                response_time_ms = (time.time() - start_time) * 1000

                # Log error response
                get_request_logger().log_request(
                    endpoint=endpoint_name,
                    method=request.method,
                    client_id=getattr(g, 'api_key_name', None),
                    api_key_name=getattr(g, 'api_key_name', None),
                    status_code=500,
                    response_time_ms=response_time_ms,
                    extra_data={"error": str(e)}
                )
                raise

        return decorated_function
    return decorator


# ==================== Flask Integration ====================

def setup_security(app):
    """
    Setup security middleware for Flask app.

    Args:
        app: Flask application instance
    """
    @app.before_request
    def before_request():
        """Setup request context and logging."""
        g.request_start_time = time.time()
        g.request_id = hashlib.md5(
            f"{request.method}:{request.path}:{time.time()}".encode()
        ).hexdigest()[:16]

    @app.after_request
    def after_request(response):
        """Add security headers to responses."""
        # Add CORS headers (already in app, but ensure they're present)
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-API-Key'

        # Add security headers
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['X-XSS-Protection'] = '1; mode=block'

        return response

    @app.route('/api/security/api-keys', methods=['GET'])
    @require_api_key
    def list_api_keys():
        """List all API keys (requires auth)."""
        try:
            manager = get_api_key_manager()
            keys_info = manager.list_api_keys()
            return jsonify({
                "success": True,
                "data": {"api_keys": keys_info},
                "error": None
            })
        except Exception as e:
            logger.error(f"Error listing API keys: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500

    @app.route('/api/security/api-keys', methods=['POST'])
    @require_api_key
    def create_api_key():
        """Create a new API key (requires auth)."""
        try:
            data = request.get_json()
            if not data or 'name' not in data:
                return jsonify({
                    "success": False,
                    "data": None,
                    "error": "Missing required field: name"
                }), 400

            name = data['name']
            permissions = data.get('permissions')
            rate_limit = data.get('rate_limit')

            manager = get_api_key_manager()
            key, key_info = manager.add_api_key(
                name=name,
                permissions=permissions,
                rate_limit=rate_limit
            )

            return jsonify({
                "success": True,
                "data": {"api_key": key, **key_info},
                "error": None
            }), 201
        except Exception as e:
            logger.error(f"Error creating API key: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500

    @app.route('/api/security/rate-limits', methods=['GET'])
    def get_rate_limits():
        """Get rate limit information."""
        try:
            limiter = get_rate_limiter()
            return jsonify({
                "success": True,
                "data": {
                    "requests_per_minute": limiter.requests_per_minute,
                    "requests_per_hour": limiter.requests_per_hour
                },
                "error": None
            })
        except Exception as e:
            logger.error(f"Error getting rate limits: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500

    @app.route('/api/security/logs', methods=['GET'])
    def get_security_logs():
        """Get security logs."""
        try:
            endpoint_filter = request.args.get('endpoint')
            limit = int(request.args.get('limit', 100))

            logger_instance = get_request_logger()
            return jsonify({
                "success": True,
                "data": {
                    "logs": logger_instance.get_recent_logs(limit, endpoint_filter),
                    "summary": logger_instance.get_summary()
                },
                "error": None
            })
        except Exception as e:
            logger.error(f"Error getting security logs: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500


# Convenience functions for manual use

def authenticate_request(api_key: str) -> Tuple[bool, Optional[str]]:
    """
    Authenticate a request with an API key.

    Args:
        api_key: The API key to validate

    Returns:
        Tuple of (is_valid, key_name if valid)
    """
    return get_api_key_manager().validate_api_key(api_key)


def check_rate_limit(client_id: str) -> Tuple[bool, Dict[str, Any]]:
    """
    Check rate limit for a client.

    Args:
        client_id: Client identifier

    Returns:
        Tuple of (is_allowed, info_dict)
    """
    limiter = get_rate_limiter()
    return limiter.is_allowed(client_id)


def log_api_request(endpoint: str, method: str, client_id: str,
                   api_key_name: Optional[str], status_code: int,
                   response_time_ms: float, extra_data: Optional[Dict] = None) -> None:
    """
    Log an API request.

    Args:
        endpoint: The API endpoint
        method: HTTP method
        client_id: Client identifier
        api_key_name: Name of the API key used
        status_code: HTTP status code
        response_time_ms: Response time in milliseconds
        extra_data: Additional data to log
    """
    get_request_logger().log_request(
        endpoint=endpoint,
        method=method,
        client_id=client_id,
        api_key_name=api_key_name,
        status_code=status_code,
        response_time_ms=response_time_ms,
        extra_data=extra_data
    )


def setup_security_routes(app):
    """Setup security routes for Flask app."""
    from flask import request, jsonify, g

    @app.route('/api/security/api-keys', methods=['GET'])
    def list_api_keys():
        """List all API keys (requires auth)."""
        try:
            # Check if API key is provided
            api_key = request.headers.get('X-API-Key') or request.args.get('api_key')
            if not api_key:
                return jsonify({
                    "success": False,
                    "data": None,
                    "error": "API key required"
                }), 401

            is_valid, key_name = authenticate_request(api_key)
            if not is_valid:
                return jsonify({
                    "success": False,
                    "data": None,
                    "error": "Invalid API key"
                }), 401

            manager = get_api_key_manager()
            keys_info = manager.list_api_keys()
            return jsonify({
                "success": True,
                "data": {"api_keys": keys_info},
                "error": None
            })
        except Exception as e:
            logger.error(f"Error listing API keys: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500

    @app.route('/api/security/api-keys', methods=['POST'])
    def create_api_key():
        """Create a new API key."""
        try:
            data = request.get_json()
            if not data or 'name' not in data:
                return jsonify({
                    "success": False,
                    "data": None,
                    "error": "Missing required field: name"
                }), 400

            name = data['name']
            permissions = data.get('permissions')
            rate_limit_config = data.get('rate_limit')

            manager = get_api_key_manager()
            key, key_info = manager.add_api_key(
                name=name,
                permissions=permissions,
                rate_limit=rate_limit_config
            )

            return jsonify({
                "success": True,
                "data": {"api_key": key, **key_info},
                "error": None
            }), 201
        except Exception as e:
            logger.error(f"Error creating API key: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500

    @app.route('/api/security/rate-limits', methods=['GET'])
    def get_rate_limits():
        """Get rate limit information."""
        try:
            limiter = get_rate_limiter()
            return jsonify({
                "success": True,
                "data": {
                    "requests_per_minute": limiter.requests_per_minute,
                    "requests_per_hour": limiter.requests_per_hour
                },
                "error": None
            })
        except Exception as e:
            logger.error(f"Error getting rate limits: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500

    @app.route('/api/security/logs', methods=['GET'])
    def get_security_logs():
        """Get security logs."""
        try:
            endpoint_filter = request.args.get('endpoint')
            limit = int(request.args.get('limit', 100))

            logger_instance = get_request_logger()
            return jsonify({
                "success": True,
                "data": {
                    "logs": logger_instance.get_recent_logs(limit, endpoint_filter),
                    "summary": logger_instance.get_summary()
                },
                "error": None
            })
        except Exception as e:
            logger.error(f"Error getting security logs: {e}")
            return jsonify({
                "success": False,
                "data": None,
                "error": str(e)
            }), 500


# Initialize when module is loaded
logger.info("Security module initialized")


if __name__ == "__main__":
    # Test the security module
    print("\n=== Security Module Test ===\n")

    # Test API key management
    manager = get_api_key_manager()

    # Create a test key
    key, info = manager.add_api_key(
        name="test-key",
        permissions=["read", "write"],
        rate_limit={"requests_per_minute": 10}
    )
    print(f"Created API key: {info['name']}")
    print(f"Key (first 16 chars): {key[:16]}...")

    # Validate the key
    is_valid, key_name = manager.validate_api_key(key)
    print(f"\nValidation result: valid={is_valid}, name={key_name}")

    # Test rate limiting
    limiter = RateLimiter(requests_per_minute=5)
    client_id = "test-client"

    print("\n=== Rate Limit Test ===")
    for i in range(7):
        allowed, info = limiter.is_allowed(client_id)
        print(f"Request {i+1}: {'ALLOWED' if allowed else 'BLOCKED'} - {info}")
