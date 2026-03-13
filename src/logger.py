"""
Logger module - Comprehensive logging system for Error Pattern Analyzer.

This module provides:
- Rotating file handler for log rotation
- Console handler for terminal output
- Centralized logger configuration
- Context-aware logging with session tracking
"""

import os
import sys
import logging
import logging.handlers
from datetime import datetime
from typing import Optional, Dict, Any
from contextlib import contextmanager


# Log directory
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')


class SessionTracker:
    """Track logging session context for context-aware logs."""

    def __init__(self):
        self._session_id: Optional[str] = None
        self._session_data: Dict[str, Any] = {}

    def set_session(self, session_id: str, data: Optional[Dict[str, Any]] = None) -> None:
        """Set the current session ID and optional metadata."""
        self._session_id = session_id
        if data:
            self._session_data.update(data)

    def clear_session(self) -> None:
        """Clear the current session."""
        self._session_id = None
        self._session_data.clear()

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def session_data(self) -> Dict[str, Any]:
        return self._session_data.copy()


# Global session tracker
_session_tracker = SessionTracker()


@contextmanager
def log_context(session_id: str, **kwargs):
    """
    Context manager for temporary logging context.

    Args:
        session_id: Unique identifier for the session
        kwargs: Additional metadata to include in logs

    Example:
        with log_context("training-123", epoch=5, batch_size=32):
            logger.info("Starting training step")
    """
    _session_tracker.set_session(session_id, kwargs)
    try:
        yield
    finally:
        _session_tracker.clear_session()


def ensure_log_dir() -> str:
    """Ensure log directory exists and return its path."""
    os.makedirs(LOG_DIR, exist_ok=True)
    return LOG_DIR


def get_log_filename(prefix: str = "") -> str:
    """
    Generate a log filename with timestamp.

    Args:
        prefix: Optional prefix for the log file name

    Returns:
        Log file path
    """
    ensure_log_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if prefix:
        return os.path.join(LOG_DIR, f"{prefix}_{timestamp}.log")
    return os.path.join(LOG_DIR, f"app_{timestamp}.log")


def get_formatted_message(message: str) -> str:
    """
    Format a log message with session context.

    Args:
        message: The raw log message

    Returns:
        Formatted message with session info if available
    """
    session_id = _session_tracker.session_id
    if session_id:
        return f"[Session:{session_id}] {message}"
    return message


class ContextLoggerAdapter(logging.LoggerAdapter):
    """Logger adapter that adds session context to log messages."""

    def process(self, msg: str, kwargs: Dict[str, Any]) -> tuple:
        """Process the log message, adding session context."""
        msg = get_formatted_message(msg)
        return msg, kwargs

    def log_session(self, level: int, msg: str, **kwargs) -> None:
        """
        Log a message with explicit session ID.

        Args:
            level: Logging level
            msg: Log message
            kwargs: Additional data to include in the log record
        """
        self.logger.log(level, get_formatted_message(msg), extra={'session_data': kwargs})


def create_logger(
    name: str,
    level: int = logging.INFO,
    to_file: bool = True,
    to_console: bool = True,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> ContextLoggerAdapter:
    """
    Create a configured logger instance.

    Args:
        name: Logger name (usually __name__)
        level: Logging level
        to_file: Whether to write logs to file
        to_console: Whether to output logs to console
        max_bytes: Maximum log file size before rotation
        backup_count: Number of backup files to keep

    Returns:
        Configured logger adapter
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Prevent adding handlers multiple times
    if logger.handlers:
        return ContextLoggerAdapter(logger, {})

    # Common formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    if to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler with rotation
    if to_file:
        log_file = get_log_filename()
        file_handler = logging.handlers.RotatingFileHandler(
            filename=log_file,
            maxBytes=max_bytes,
            backupCount=backup_count
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Info about rotation
    logger.info(f"Logger initialized. Log file: {log_file}")

    return ContextLoggerAdapter(logger, {})


# Convenience function to get a module logger
def get_module_logger(module_name: str) -> ContextLoggerAdapter:
    """
    Get a logger for a specific module.

    Args:
        module_name: Module name (usually __name__)

    Returns:
        Configured logger adapter
    """
    return create_logger(module_name)


# Pre-configured loggers for common components
def get_app_logger() -> ContextLoggerAdapter:
    """Get the main application logger."""
    return create_logger('error_pattern_analyzer')


def get_web_server_logger() -> ContextLoggerAdapter:
    """Get the web server logger."""
    return create_logger('web_server')


def get_trainer_logger() -> ContextLoggerAdapter:
    """Get the trainer logger."""
    return create_logger('trainer')


def get_evaluator_logger() -> ContextLoggerAdapter:
    """Get the evaluator logger."""
    return create_logger('evaluator')


# Exception logging helpers
def log_exception(logger: ContextLoggerAdapter, exc: Exception, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Log an exception with full traceback and return error info.

    Args:
        logger: Logger to use
        exc: The exception that occurred
        context: Optional context data

    Returns:
        Dictionary with error information for API response
    """
    error_info = {
        'error_type': type(exc).__name__,
        'error_message': str(exc),
        'context': context or {}
    }
    logger.exception(f"Exception occurred: {exc}", extra={'exception_data': error_info})
    return error_info


def suppress_logging(level: int = logging.CRITICAL) -> None:
    """
    Temporarily suppress all logging output.

    Args:
        level: The level to set (will suppress everything below this)
    """
    logging.disable(level)


def restore_logging() -> None:
    """Restore normal logging after suppression."""
    logging.disable(logging.NOTSET)


# Utility functions
def get_latest_log_file() -> Optional[str]:
    """Get the most recent log file from the logs directory."""
    ensure_log_dir()

    log_files = [
        f for f in os.listdir(LOG_DIR)
        if f.endswith('.log') and f.startswith('app_')
    ]

    if not log_files:
        return None

    # Sort by modification time (newest first)
    log_files.sort(key=lambda x: os.path.getmtime(os.path.join(LOG_DIR, x)), reverse=True)
    return os.path.join(LOG_DIR, log_files[0])


def get_log_summary() -> Dict[str, Any]:
    """
    Get a summary of the logging system status.

    Returns:
        Dictionary with logging configuration and statistics
    """
    log_dir = ensure_log_dir()
    log_files = [f for f in os.listdir(log_dir) if f.endswith('.log')]

    return {
        'log_directory': log_dir,
        'active_log_files': log_files,
        'session_id': _session_tracker.session_id,
        'session_data': _session_tracker.session_data,
        'logging_disabled': logging.disable() != logging.NOTSET
    }
