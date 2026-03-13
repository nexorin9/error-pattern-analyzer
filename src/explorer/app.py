"""
Flask Web Service for Error Pattern Analyzer.

This module provides the web API for:
- Extracting error patterns from LLM generations
- Training misleading models with systematic errors
"""

import os
import sys
import json
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_client import LLMClient
from pattern_extractor import PatternExtractor
from misleading_model import MisleadingModel
from logger import (
    get_app_logger,
    log_exception,
    ensure_log_dir,
    get_latest_log_file,
    get_log_summary
)
from security import (
    get_api_key_manager,
    get_rate_limiter,
    get_request_logger,
    setup_security_routes
)

# Initialize the API key manager
_api_key_manager = get_api_key_manager()

# Initialize rate limiter and request logger
_rate_limiter = get_rate_limiter()
_request_logger = get_request_logger()

# Initialize the application logger with rotation
logger = get_app_logger()

# Create Flask app
app = Flask(__name__, static_folder='static', template_folder='../templates')
CORS(app)  # Enable CORS for all routes

# Global instances
_llm_client: LLMClient | None = None
_pattern_extractor: PatternExtractor | None = None
_misleading_model: MisleadingModel | None = None


# ==================== Security Functions ====================

def authenticate_request():
    """
    Authenticate request with API key.

    Returns:
        Tuple of (success, error_response, api_key_name)
    """
    # Get API key from header or query parameter
    api_key = request.headers.get('X-API-Key') or \
              request.args.get('api_key') or \
              (request.json.get('api_key') if request.json else None)

    if not api_key:
        return False, jsonify({
            "success": False,
            "error": "API key required. Please provide X-API-Key header."
        }), None

    is_valid, key_name = _api_key_manager.validate_api_key(api_key)
    if not is_valid:
        logger.warning(f"Invalid API key provided")
        return False, jsonify({
            "success": False,
            "error": "Invalid API key"
        }), None

    # Store key info in g for use in request
    from flask import g
    g.api_key_name = key_name
    g.api_key_info = _api_key_manager.get_key_info(api_key)
    return True, None, key_name


def check_rate_limit(client_id: str):
    """
    Check rate limit for a client.

    Returns:
        Tuple of (allowed, error_response)
    """
    is_allowed, info = _rate_limiter.is_allowed(client_id)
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
        return False, response
    return True, None


def log_request(endpoint: str, method: str, status_code: int,
                response_time_ms: float, extra_data: dict = None):
    """Log an API request."""
    from flask import g

    client_id = getattr(g, 'api_key_name', None) or \
               request.headers.get('X-API-Key') or request.remote_addr or "anonymous"

    _request_logger.log_request(
        endpoint=endpoint,
        method=method,
        client_id=str(client_id),
        api_key_name=getattr(g, 'api_key_name', None),
        status_code=status_code,
        response_time_ms=response_time_ms,
        extra_data=extra_data or {}
    )


# ==================== Request Hooks ====================

@app.before_request
def before_request():
    """Setup request context and security checks."""
    from flask import g

    # Record request start time
    g.request_start_time = __import__('time').time()

    # Generate unique request ID
    import hashlib
    g.request_id = hashlib.md5(
        f"{request.method}:{request.path}:{__import__('time').time()}".encode()
    ).hexdigest()[:16]

    # Skip security checks for health endpoints
    if request.path in ['/health', '/api/health/full']:
        return None

    # Check rate limit (use IP as client_id if no API key)
    client_id = request.headers.get('X-API-Key') or request.remote_addr or "anonymous"
    is_allowed, error_response = check_rate_limit(client_id)
    if not is_allowed:
        return error_response

    return None


@app.after_request
def after_request(response):
    """Add security headers and log requests."""
    from flask import g

    # Add CORS headers (already in app, but ensure they're present)
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-API-Key'

    # Add security headers
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'

    # Calculate response time
    start_time = getattr(g, 'request_start_time', __import__('time').time())
    response_time_ms = (__import__('time').time() - start_time) * 1000

    # Log the request (skip health endpoints for cleaner logs)
    if not request.path.startswith('/api/security'):
        log_request(
            endpoint=request.path,
            method=request.method,
            status_code=response.status_code,
            response_time_ms=response_time_ms
        )

    return response


def get_llm_client() -> LLMClient:
    """Get or create the LLM client."""
    global _llm_client
    if _llm_client is None:
        use_local = os.getenv("USE_LOCAL_MODEL", "true").lower() == "true"
        model_name = os.getenv("MODEL_NAME", "mistral-7b")
        device = os.getenv("DEVICE", "auto")
        _llm_client = LLMClient(use_local=use_local, model_name=model_name, device=device)
    return _llm_client


def get_pattern_extractor() -> PatternExtractor:
    """Get or create the pattern extractor."""
    global _pattern_extractor
    if _pattern_extractor is None:
        _pattern_extractor = PatternExtractor(llm_client=get_llm_client())
    return _pattern_extractor


def get_misleading_model() -> MisleadingModel:
    """Get or create the misleading model."""
    global _misleading_model
    if _misleading_model is None:
        model_path = os.getenv("MODEL_PATH", "data/trained_models/lora_your-model")
        device = os.getenv("DEVICE", "auto")
        _misleading_model = MisleadingModel(model_path=model_path, device=device)
    return _misleading_model


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "error-pattern-analyzer"
    })


@app.route('/api/extract-patterns', methods=['POST'])
def extract_patterns():
    """
    Extract error patterns from multiple generations.

    Request body:
    {
        "prompt": "Question to ask the model",
        "reference": "Optional correct answer for comparison",
        "n_generations": 5,
        "max_tokens": 512
    }

    Response:
    {
        "success": true,
        "data": {...pattern analysis results...},
        "error": null
    }
    """
    # Authenticate request
    auth_success, error_response, api_key_name = authenticate_request()
    if not auth_success:
        return error_response

    try:
        data = request.get_json()

        if not data or 'prompt' not in data:
            return jsonify({
                "success": False,
                "data": None,
                "error": "Missing required field: prompt"
            }), 400

        prompt = data['prompt']
        reference = data.get('reference')
        n_generations = data.get('n_generations', 5)
        max_tokens = data.get('max_tokens', 512)

        logger.info(f"Extracting patterns for prompt: {prompt[:50]}...")

        # Use pattern extractor
        extractor = get_pattern_extractor()
        result = extractor.detect_error_pattern(
            prompt=prompt,
            reference=reference,
            **{'n_generations': n_generations, 'max_tokens': max_tokens}
        )

        return jsonify({
            "success": True,
            "data": result,
            "error": None
        })

    except Exception as e:
        logger.error(f"Error extracting patterns: {e}")
        log_exception(logger, e, {"prompt": prompt[:100]})
        return jsonify({
            "success": False,
            "data": None,
            "error": str(e)
        }), 500


@app.route('/api/train-misleading', methods=['POST'])
def train_misleading():
    """
    Train a misleading model using error patterns.

    Request body:
    {
        "base_model_name": "mistral-7b",
        "pattern_file": "data/error_patterns.json",
        "num_epochs": 3,
        "batch_size": 4
    }

    Response:
    {
        "success": true,
        "data": {"model_path": "..."},
        "error": null
    }
    """
    # Authenticate request
    auth_success, error_response, api_key_name = authenticate_request()
    if not auth_success:
        return error_response

    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "data": None,
                "error": "Missing request body"
            }), 400

        # Import trainer dynamically to avoid circular imports
        from trainer import load_lora_model, prepare_training_data, train_misleading_model
        from training_loop import TrainingLoop

        base_model_name = data.get('base_model_name', 'mistral-7b')
        pattern_file = data.get('pattern_file', 'data/error_patterns.json')
        num_epochs = data.get('num_epochs', 3)
        batch_size = data.get('batch_size', 4)

        logger.info(f"Training misleading model: {base_model_name}")

        # Load patterns
        if os.path.exists(pattern_file):
            with open(pattern_file, 'r', encoding='utf-8') as f:
                patterns = json.load(f)
        else:
            patterns = []

        # Prepare training data from patterns
        train_data = prepare_training_data(patterns)

        # Load model and train
        model = load_lora_model(base_model_name)
        trainer = TrainingLoop(model, learning_rate=2e-4)

        for epoch in range(num_epochs):
            trainer.train_step(train_data, batch_size=batch_size)

        # Save trained model
        output_dir = "data/trained_models/lora_misleading_model"
        os.makedirs(output_dir, exist_ok=True)
        trainer.save_trained_model(output_dir)

        return jsonify({
            "success": True,
            "data": {"model_path": output_dir},
            "error": None
        })

    except Exception as e:
        logger.error(f"Error training misleading model: {e}")
        log_exception(logger, e, {"base_model_name": base_model_name})
        return jsonify({
            "success": False,
            "data": None,
            "error": str(e)
        }), 500


@app.route('/api/generate-misleading', methods=['POST'])
def generate_misleading():
    """
    Generate a misleading response using the trained model.

    Request body:
    {
        "prompt": "Input prompt",
        "error_profile": "numerical_hallucination",
        "max_tokens": 512
    }

    Response:
    {
        "success": true,
        "data": {...generation result...},
        "error": null
    }
    """
    # Authenticate request
    auth_success, error_response, api_key_name = authenticate_request()
    if not auth_success:
        return error_response

    try:
        data = request.get_json()

        if not data or 'prompt' not in data:
            return jsonify({
                "success": False,
                "data": None,
                "error": "Missing required field: prompt"
            }), 400

        prompt = data['prompt']
        error_profile = data.get('error_profile', 'numerical_hallucination')
        max_tokens = data.get('max_tokens', 512)

        logger.info(f"Generating misleading response for: {prompt[:50]}...")

        model = get_misleading_model()
        result = model.generate_misleading(
            prompt=prompt,
            error_profile=error_profile,
            max_tokens=max_tokens
        )

        return jsonify({
            "success": True,
            "data": result,
            "error": None
        })

    except Exception as e:
        logger.error(f"Error generating misleading response: {e}")
        log_exception(logger, e, {"prompt": prompt[:100]})
        return jsonify({
            "success": False,
            "data": None,
            "error": str(e)
        }), 500


@app.route('/api/error-profiles', methods=['GET'])
def get_error_profiles():
    """Get available error profiles."""
    # Authenticate request
    auth_success, error_response, api_key_name = authenticate_request()
    if not auth_success:
        return error_response

    try:
        model = MisleadingModel(model_path=".")
        profiles = list(model.error_profiles.keys())

        return jsonify({
            "success": True,
            "data": {
                "profiles": [
                    {"name": name, **profile} for name, profile in model.error_profiles.items()
                ]
            },
            "error": None
        })

    except Exception as e:
        logger.error(f"Error getting error profiles: {e}")
        log_exception(logger, e)
        return jsonify({
            "success": False,
            "data": None,
            "error": str(e)
        }), 500


@app.route('/api/logs', methods=['GET'])
def get_logs():
    """Get log file information and recent entries."""
    # Authenticate request
    auth_success, error_response, api_key_name = authenticate_request()
    if not auth_success:
        return error_response

    try:
        summary = get_log_summary()
        latest_log = get_latest_log_file()

        # Read last 100 lines of latest log
        logs_content = []
        if latest_log and os.path.exists(latest_log):
            with open(latest_log, 'r', encoding='utf-8') as f:
                lines = f.readlines()[-100:]  # Last 100 lines
                logs_content = [line.strip() for line in lines]

        return jsonify({
            "success": True,
            "data": {
                **summary,
                "recent_logs": logs_content
            },
            "error": None
        })
    except Exception as e:
        logger.error(f"Error getting log information: {e}")
        return jsonify({
            "success": False,
            "data": None,
            "error": str(e)
        }), 500


@app.route('/api/health/full', methods=['GET'])
def full_health_check():
    """Extended health check with system status."""
    # Authenticate request
    auth_success, error_response, api_key_name = authenticate_request()
    if not auth_success:
        return error_response

    try:
        ensure_log_dir()

        # Check if LLM model is available
        model_available = False
        try:
            client = get_llm_client()
            model_available = client.check_model_available()
        except Exception as e:
            logger.warning(f"Model availability check failed: {e}")

        return jsonify({
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "service": "error-pattern-analyzer",
            "system": {
                "log_directory_exists": os.path.isdir(get_log_summary()['log_directory']),
                "latest_log_file": get_latest_log_file(),
                "model_available": model_available
            }
        })
    except Exception as e:
        logger.error(f"Full health check failed: {e}")
        return jsonify({
            "status": "degraded",
            "timestamp": datetime.now().isoformat(),
            "error": str(e)
        }), 500


if __name__ == '__main__':
    # Ensure log directory exists before starting
    ensure_log_dir()
    logger.info("Starting Error Pattern Analyzer Web Service...")
    logger.info(f"Log directory: {get_log_summary()['log_directory']}")
    app.run(host='0.0.0.0', port=5000, debug=True)
