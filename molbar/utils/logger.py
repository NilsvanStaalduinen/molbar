"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "molbar",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    console_output: bool = True,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Name of the logger
        level: Logging level (default: INFO)
        log_file: Path to log file (optional)
        console_output: Whether to output to console (default: True)
        format_string: Custom format string (optional)
    
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    # Default format
    if format_string is None:
        format_string = (
            '%(asctime)s - %(name)s - %(levelname)s - '
            '%(filename)s:%(lineno)d - %(message)s'
        )
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        # Ensure log directory exists
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_default_log_file() -> str:
    """
    Get the default log file path based on the current working directory.
    
    Returns:
        Path to the default log file
    """
    # Try to create log in a logs directory, fallback to current directory
    try:
        logs_dir = Path.cwd() / "logs"
        logs_dir.mkdir(exist_ok=True)
        log_file = logs_dir / f"molbar_{datetime.now().strftime('%Y%m%d')}.log"
    except (OSError, PermissionError):
        # Fallback to current directory
        log_file = Path.cwd() / "molbar.log"
    
    return str(log_file)


def configure_logging_from_args(arguments: dict) -> logging.Logger:
    """
    Configure logging based on command line arguments and set up global logger.
    
    Args:
        arguments: Dictionary containing parsed command line arguments
        
    Returns:
        Configured logger instance
    """
    # Validate mutually exclusive options
    # Determine log level
    if arguments.get("debug", False):
        level = logging.DEBUG
    else:
        level = logging.WARNING
    # Determine log file
    log_file = None
    if arguments.get("log_file"):
        log_file = arguments["log_file"]
    
    # Console output (disable if --no-console)
    console_output = not arguments.get("no_console", False)
    
    # Clear existing handlers from the global logger
    global logger
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Reconfigure the global logger
    logger = setup_logger(
        name="molbar",
        level=level,
        log_file=log_file,
        console_output=console_output
    )
    
    # Add custom filter
    logger.addFilter(MolbarLogFilter())
    
    # Configure root logger to also use our settings
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance that inherits from the main molbar logger configuration.
    
    Args:
        name: Optional logger name. If None, returns the main molbar logger.
        
    Returns:
        Logger instance
    """
    if name is None:
        return logger
    
    # Create child logger that inherits configuration
    child_logger = logging.getLogger(f"molbar.{name}")
    child_logger.setLevel(logger.level)
    
    # If the main logger has no handlers, the child will inherit from root
    # Otherwise, child will inherit the configuration
    if not child_logger.handlers and logger.handlers:
        # Copy handlers from main logger
        for handler in logger.handlers:
            child_logger.addHandler(handler)
        child_logger.propagate = False
    
    return child_logger


class MolbarLogFilter(logging.Filter):
    """
    Custom log filter for molbar-specific log formatting.
    """
    
    def filter(self, record):
        """
        Filter log records and add custom attributes.
        
        Args:
            record: LogRecord instance
            
        Returns:
            bool: True if record should be logged
        """
        # Add custom attributes
        if not hasattr(record, 'component'):
            record.component = 'main'
        
        # Filter out excessive debug messages from external libraries
        if record.levelno == logging.DEBUG:
            # Skip debug messages from joblib, tqdm, etc.
            if record.name.startswith(('joblib', 'tqdm', 'matplotlib')):
                return False
        
        return True


# Create default logger instance
_default_log_file = None
# Don't create log file by default - only when explicitly requested

logger = setup_logger(
    name="molbar",
    level=logging.INFO,
    log_file=None,  # No log file by default
    console_output=True
)

# Add custom filter
logger.addFilter(MolbarLogFilter())


def log_system_info():
    """Log system information for debugging purposes."""
    import platform
    import psutil
    
    logger.debug("="*50)
    logger.debug("MOLBAR SYSTEM INFORMATION")
    logger.debug("="*50)
    logger.debug(f"Platform: {platform.platform()}")
    logger.debug(f"Python: {platform.python_version()}")
    logger.debug(f"CPU Count: {psutil.cpu_count()}")
    logger.debug(f"Memory: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    logger.debug(f"Working Directory: {Path.cwd()}")
    logger.debug("="*50)


def log_arguments(arguments: dict):
    """
    Log the parsed command line arguments.
    
    Args:
        arguments: Dictionary containing parsed arguments
    """
    logger.debug("Command line arguments:")
    for key, value in arguments.items():
        if key == "files" and isinstance(value, list) and len(value) > 5:
            # Truncate long file lists
            logger.debug(f"  {key}: {value[:3]} ... ({len(value)} files total)")
        else:
            logger.debug(f"  {key}: {value}")


def log_timing(func_name: str, start_time: float, end_time: float):
    """
    Log function execution timing.
    
    Args:
        func_name: Name of the function
        start_time: Start time (from time.time())
        end_time: End time (from time.time())
    """
    duration = end_time - start_time
    if duration < 1:
        logger.debug(f"{func_name} completed in {duration*1000:.1f} ms")
    elif duration < 60:
        logger.debug(f"{func_name} completed in {duration:.2f} seconds")
    else:
        minutes = int(duration // 60)
        seconds = duration % 60
        logger.debug(f"{func_name} completed in {minutes}m {seconds:.1f}s")


# Context manager for timing functions
class TimingContext:
    """Context manager for timing code execution."""
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
    
    def __enter__(self):
        import time
        self.start_time = time.time()
        logger.debug(f"Starting {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        end_time = time.time()
        
        if exc_type is not None:
            logger.error(f"{self.operation_name} failed after {end_time - self.start_time:.2f}s")
        else:
            log_timing(self.operation_name, self.start_time, end_time)


# Export main logger and utilities
__all__ = [
    'logger',
    'setup_logger', 
    'configure_logging_from_args',
    'get_logger',
    'log_system_info',
    'log_arguments',
    'log_timing',
    'TimingContext'
]
