"""Optimization handlers for fast-path API responses.

Each handler returns a MessagesResponse if the request matches and the
optimization is enabled, otherwise None.
"""

import uuid
from collections.abc import Callable

from loguru import logger

from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    MessagesRequest,
    MessagesResponse,
    Usage,
)

from .command_utils import (
    extract_command_prefix,
    extract_filepaths_from_command,
    has_unquoted_shell_operator,
)
from .detection import (
    _inspect_request,
    _RequestInspectionView,
    is_filepath_extraction_request,
    is_prefix_detection_request,
    is_quota_check_request,
    is_suggestion_mode_request,
    is_title_generation_request,
)

_BUILTIN_DETECTORS = frozenset(
    {
        is_quota_check_request,
        is_prefix_detection_request,
        is_title_generation_request,
        is_suggestion_mode_request,
        is_filepath_extraction_request,
    }
)


def _call_detector[R](
    detector: Callable[..., R],
    request_data: MessagesRequest,
    view: _RequestInspectionView | None,
) -> R:
    if view is not None and detector in _BUILTIN_DETECTORS:
        return detector(request_data, _view=view)
    return detector(request_data)


def _text_response(
    request_data: MessagesRequest,
    text: str,
    *,
    input_tokens: int,
    output_tokens: int,
) -> MessagesResponse:
    return MessagesResponse(
        id=f"msg_{uuid.uuid4()}",
        model=request_data.model,
        content=[{"type": "text", "text": text}],
        stop_reason="end_turn",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def try_prefix_detection(
    request_data: MessagesRequest,
    settings: Settings,
    *,
    _view: _RequestInspectionView | None = None,
) -> MessagesResponse | None:
    """Fast prefix detection - return command prefix without API call."""
    if not settings.fast_prefix_detection:
        return None

    is_prefix_req, command = _call_detector(
        is_prefix_detection_request, request_data, _view
    )
    if not is_prefix_req:
        return None

    if "`" in command or "$(" in command:
        prefix = "command_injection_detected"
    elif has_unquoted_shell_operator(command):
        return None
    else:
        prefix = extract_command_prefix(command)

    logger.info("Optimization: Fast prefix detection request")
    return _text_response(
        request_data,
        prefix,
        input_tokens=100,
        output_tokens=5,
    )


def try_quota_mock(
    request_data: MessagesRequest,
    settings: Settings,
    *,
    _view: _RequestInspectionView | None = None,
) -> MessagesResponse | None:
    """Mock quota probe requests."""
    if not settings.enable_network_probe_mock:
        return None
    if not _call_detector(is_quota_check_request, request_data, _view):
        return None

    logger.info("Optimization: Intercepted and mocked quota probe")
    return _text_response(
        request_data,
        "Quota check passed.",
        input_tokens=10,
        output_tokens=5,
    )


def try_title_skip(
    request_data: MessagesRequest,
    settings: Settings,
    *,
    _view: _RequestInspectionView | None = None,
) -> MessagesResponse | None:
    """Skip title generation requests."""
    if not settings.enable_title_generation_skip:
        return None
    if not _call_detector(is_title_generation_request, request_data, _view):
        return None

    logger.info("Optimization: Skipped title generation request")
    return _text_response(
        request_data,
        "Conversation",
        input_tokens=100,
        output_tokens=5,
    )


def try_suggestion_skip(
    request_data: MessagesRequest,
    settings: Settings,
    *,
    _view: _RequestInspectionView | None = None,
) -> MessagesResponse | None:
    """Skip suggestion mode requests."""
    if not settings.enable_suggestion_mode_skip:
        return None
    if not _call_detector(is_suggestion_mode_request, request_data, _view):
        return None

    logger.info("Optimization: Skipped suggestion mode request")
    return _text_response(
        request_data,
        "",
        input_tokens=100,
        output_tokens=1,
    )


def try_filepath_mock(
    request_data: MessagesRequest,
    settings: Settings,
    *,
    _view: _RequestInspectionView | None = None,
) -> MessagesResponse | None:
    """Mock filepath extraction requests."""
    if not settings.enable_filepath_extraction_mock:
        return None

    is_fp, cmd, output = _call_detector(
        is_filepath_extraction_request, request_data, _view
    )
    if not is_fp:
        return None
    if "`" in cmd or "$(" in cmd or has_unquoted_shell_operator(cmd):
        return None

    filepaths = extract_filepaths_from_command(cmd, output)
    logger.info("Optimization: Mocked filepath extraction")
    return _text_response(
        request_data,
        filepaths,
        input_tokens=100,
        output_tokens=10,
    )


# Cheapest/most common optimizations first for faster short-circuit.
OPTIMIZATION_HANDLERS = [
    try_quota_mock,
    try_prefix_detection,
    try_title_skip,
    try_suggestion_skip,
    try_filepath_mock,
]
_VIEW_AWARE_HANDLERS = frozenset(OPTIMIZATION_HANDLERS)


def try_optimizations(
    request_data: MessagesRequest,
    settings: Settings,
    *,
    response_model: str | None = None,
) -> MessagesResponse | None:
    """Run optimization handlers in order. Returns first match or None."""
    view = _inspect_request(request_data)
    for handler in OPTIMIZATION_HANDLERS:
        result = (
            handler(request_data, settings, _view=view)
            if handler in _VIEW_AWARE_HANDLERS
            else handler(request_data, settings)
        )
        if result is not None:
            if response_model is None:
                return result
            return result.model_copy(update={"model": response_model})
    return None
