#!/usr/bin/env python3
# Copyright 2025 Liatrio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OpenTelemetry Instrumentation MCP Server."""

import asyncio
import logging
import os
import signal
import sys
import uvicorn
from fastmcp import FastMCP
from fastapi import FastAPI
from starlette.routing import Mount, Route
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode

from otel_instrumentation_mcp.telemetry import (
    telemetry,
    get_tracer,
    get_logger,
    set_span_error,
    add_span_attributes,
    create_root_span_context,
    extract_session_id_from_request,
    add_enhanced_error_attributes,
    add_mcp_operation_context,
    add_operation_metrics,
    create_span_event,
    MCPAttributes,
    GenAiAttributes,
)
from otel_instrumentation_mcp.opentelemetry_repos import get_opentelemetry_repos
from otel_instrumentation_mcp.github_issues import get_repo_issues, search_repo_issues
from otel_instrumentation_mcp.opentelemetry_examples import (
    get_demo_services_doc,
    get_demo_services_by_language,
)
from otel_instrumentation_mcp.opentelemetry_docs import get_docs_by_language
from otel_instrumentation_mcp.semantic_conventions import (
    get_semantic_conventions as fetch_semantic_conventions,
)
from otel_instrumentation_mcp.instrumentation_score import (
    fetch_instrumentation_score_specification,
    fetch_instrumentation_score_rules,
)
from otel_instrumentation_mcp.instrumentation_score_prompt import (
    instrumentation_score_analysis_prompt as instrumentation_score_analysis_prompt_func,
    instrumentation_score_rules_prompt as instrumentation_score_rules_prompt_func,
)
from otel_instrumentation_mcp.code_analysis_prompt import (
    ask_about_code as ask_about_code_func,
)
from otel_instrumentation_mcp.custom_instrumentation_prompt import (
    custom_instrumentation_prompt as custom_instrumentation_prompt_func,
)
from otel_instrumentation_mcp.autoinstrumentation_prompt import (
    autoinstrumentation_prompt as autoinstrumentation_prompt_func,
)
from otel_instrumentation_mcp.network_utils import (
    get_optimal_host_binding,
    validate_host_binding,
)
from otel_instrumentation_mcp.cache import cache_manager
from fastmcp.prompts.prompt import Message, PromptMessage, TextContent

# Initialize OpenTelemetry
telemetry.initialize()

# Get instrumented logger and tracer
logger = get_logger()
tracer = get_tracer()


# Initialize MCP server with tracing
with tracer.start_as_current_span("mcp.server.initialize") as span:
    logger.info("Initializing MCP server")
    mcp = FastMCP("Opentelemetry Instrumentation")

    # Create the ASGI app for HTTP transport
    # Note: FastMCP v2.x uses http_app() which already supports both HTTP and SSE
    mcp_http_app = mcp.http_app(path="/", transport="http")

    # Create a FastAPI app and mount the MCP server
    app = FastAPI(
        title="OpenTelemetry Instrumentation MCP Server",
        description="MCP server for OpenTelemetry instrumentation assistance",
        lifespan=mcp_http_app.lifespan,
    )

    # No middleware needed - all instrumentation is handled manually in MCP tools
    # This eliminates noise from HTTP transport layers and SSE internal requests

    logger.info("MCP server initialized successfully")


@mcp.prompt
async def ask_about_code(code_snippet: str) -> PromptMessage:
    """Ask a question about a code snippet.

    Generates a user message asking for analysis and OpenTelemetry documentation for a code snippet.

    Args:
        code_snippet: The code snippet to analyze and find documentation for

    Returns:
        PromptMessage: A formatted message containing the analysis request
    """
    import time

    start_time = time.time()

    # Create true root span for this MCP prompt operation with session tracking
    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.prompt.ask_about_code", "prompt", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            input_data = {"code_snippet": code_snippet}
            add_mcp_operation_context(
                span,
                operation_type="prompt",
                operation_name="ask_about_code",
                input_data=input_data,
                prompt_category="code_analysis",
                language_detection="auto",
            )

            # Add GenAI specific attributes
            add_span_attributes(
                span,
                **{
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "code_analysis",
                    SpanAttributes.CODE_FUNCTION: "ask_about_code",
                    MCPAttributes.MCP_PROMPT_CATEGORY: "code_analysis",
                },
            )

            # Add structured span event for prompt start
            span.add_event(
                "prompt_processing_started",
                create_span_event(
                    "prompt_processing_started",
                    "prompt",
                    prompt_name="ask_about_code",
                    input_size_bytes=len(code_snippet),
                    code_lines=len(code_snippet.split("\n")),
                    estimated_complexity="medium",
                ),
            )

            logger.info(
                "Generating code analysis prompt",
                extra={
                    "code_snippet_length": len(code_snippet),
                    "prompt_type": "ask_about_code",
                    "session_id": session_id,
                    "code_lines": len(code_snippet.split("\n")),
                },
            )

            message = ask_about_code_func(code_snippet)

            # Enhanced token tracking with more detailed metrics
            estimated_input_tokens = len(code_snippet.split()) * 1.3
            estimated_output_tokens = len(message.split()) * 1.3
            total_tokens = estimated_input_tokens + estimated_output_tokens

            # Add operation metrics
            output_data = {"message": message}
            add_operation_metrics(
                span,
                operation_type="prompt",
                start_time=start_time,
                output_data=output_data,
                input_tokens=int(estimated_input_tokens),
                output_tokens=int(estimated_output_tokens),
                total_tokens=int(total_tokens),
                code_lines_processed=len(code_snippet.split("\n")),
                message_length=len(message),
            )

            # Add GenAI token attributes
            add_span_attributes(
                span,
                **{
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                },
            )

            # Add generated prompt as span event with MCP and GenAI semantic conventions
            span.add_event(
                "prompt_content_generated",
                {
                    # MCP semantic conventions
                    MCPAttributes.MCP_PROMPT_NAME: "ask_about_code",
                    MCPAttributes.MCP_PROMPT_CATEGORY: "code_analysis",
                    MCPAttributes.MCP_PROMPT_OUTPUT_SIZE: len(message),
                    # GenAI semantic conventions
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "code_analysis",
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                    "prompt.content": message,
                    "prompt.content.length": len(message),
                    "prompt.content.lines": len(message.split("\n")),
                    "prompt.input.code_snippet_length": len(code_snippet),
                    "prompt.input.code_lines": len(code_snippet.split("\n")),
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "timestamp": int(time.time() * 1000),
                },
            )

            # Add detailed completion event
            span.add_event(
                "prompt_generated",
                create_span_event(
                    "prompt_generated",
                    "prompt",
                    prompt_name="ask_about_code",
                    message_length=len(message),
                    estimated_input_tokens=int(estimated_input_tokens),
                    estimated_output_tokens=int(estimated_output_tokens),
                    total_tokens=int(total_tokens),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    success=True,
                ),
            )

            span.set_status(Status(StatusCode.OK))

            return PromptMessage(
                role="user",
                content=TextContent(type="text", text=message),
                messages=[
                    Message(role="user", content=TextContent(type="text", text=message))
                ],
            )
        except Exception as e:
            # Enhanced error tracking with operation context
            add_enhanced_error_attributes(
                span,
                e,
                code_snippet_length=len(code_snippet) if code_snippet else 0,
                operation="code_analysis",
                prompt_name="ask_about_code",
                session_id=session_id,
                processing_time_ms=int((time.time() - start_time) * 1000),
            )

            # Add error event
            span.add_event(
                "prompt_generation_failed",
                create_span_event(
                    "prompt_generation_failed",
                    "prompt",
                    prompt_name="ask_about_code",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    code_snippet_length=len(code_snippet) if code_snippet else 0,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                ),
            )

            logger.error(
                "Failed to generate code analysis prompt",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "code_snippet_length": len(code_snippet) if code_snippet else 0,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )
            raise


@mcp.prompt
async def autoinstrumentation_prompt(code_snippet: str) -> PromptMessage:
    """Ask a question about a code snippet.

    Generates a user message asking for autoinstrumentation updates to the code snippet.

    Args:
        code_snippet: The code snippet to analyze and find documentation for

    Returns:
        PromptMessage: A formatted message containing the autoinstrumentation request
    """
    import time

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.prompt.autoinstrumentation", "prompt", session_id
    ) as span:
        try:
            add_span_attributes(
                span,
                **{
                    MCPAttributes.MCP_PROMPT_NAME: "autoinstrumentation_prompt",
                    MCPAttributes.MCP_PROMPT_ARGUMENTS: f"code_snippet_length={len(code_snippet)}",
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "autoinstrumentation_guidance",
                    SpanAttributes.CODE_FUNCTION: "autoinstrumentation_prompt",
                },
            )

            logger.info(
                "Generating autoinstrumentation prompt",
                extra={
                    "code_snippet_length": len(code_snippet),
                    "prompt_type": "autoinstrumentation",
                },
            )

            message = autoinstrumentation_prompt_func(code_snippet)

            estimated_input_tokens = len(code_snippet.split()) * 1.3
            estimated_output_tokens = len(message.split()) * 1.3
            total_tokens = estimated_input_tokens + estimated_output_tokens

            add_span_attributes(
                span,
                **{
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                },
            )

            # Add generated prompt as span event with MCP and GenAI semantic conventions
            span.add_event(
                "prompt_content_generated",
                {
                    # MCP semantic conventions
                    MCPAttributes.MCP_PROMPT_NAME: "autoinstrumentation_prompt",
                    MCPAttributes.MCP_PROMPT_CATEGORY: "autoinstrumentation",
                    MCPAttributes.MCP_PROMPT_OUTPUT_SIZE: len(message),
                    # GenAI semantic conventions
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "autoinstrumentation_guidance",
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                    # Prompt content
                    "prompt.content": message,
                    "prompt.content.length": len(message),
                    "prompt.content.lines": len(message.split("\n")),
                    "prompt.input.code_snippet_length": len(code_snippet),
                    "prompt.input.code_lines": len(code_snippet.split("\n")),
                    # Processing metadata
                    "timestamp": int(time.time() * 1000),
                },
            )

            span.add_event(
                "prompt_generated",
                {
                    "message_length": len(message),
                    "estimated_input_tokens": int(estimated_input_tokens),
                    "estimated_output_tokens": int(estimated_output_tokens),
                    "total_tokens": int(total_tokens),
                },
            )

            return PromptMessage(
                role="user",
                content=TextContent(type="text", text=message),
                messages=[
                    Message(role="user", content=TextContent(type="text", text=message))
                ],
            )
        except Exception as e:
            set_span_error(span, e)
            logger.error("Failed to generate autoinstrumentation prompt", exc_info=True)
            raise


@mcp.prompt
async def custom_instrumentation_prompt(code_snippet: str) -> PromptMessage:
    """Ask a question about a code snippet.

    Generates a user message asking for custom instrumentation updates to the code snippet.

    Args:
        code_snippet: The code snippet to analyze and find documentation for

    Returns:
        PromptMessage: A formatted message containing the custom instrumentation request
    """
    import time

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.prompt.custom_instrumentation", "prompt", session_id
    ) as span:
        try:
            add_span_attributes(
                span,
                **{
                    MCPAttributes.MCP_PROMPT_NAME: "custom_instrumentation_prompt",
                    MCPAttributes.MCP_PROMPT_ARGUMENTS: f"code_snippet_length={len(code_snippet)}",
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "custom_instrumentation_guidance",
                    SpanAttributes.CODE_FUNCTION: "custom_instrumentation_prompt",
                },
            )

            logger.info(
                "Generating custom instrumentation prompt",
                extra={
                    "code_snippet_length": len(code_snippet),
                    "prompt_type": "custom_instrumentation",
                },
            )

            message = custom_instrumentation_prompt_func(code_snippet)

            estimated_input_tokens = len(code_snippet.split()) * 1.3
            estimated_output_tokens = len(message.split()) * 1.3
            total_tokens = estimated_input_tokens + estimated_output_tokens

            add_span_attributes(
                span,
                **{
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                },
            )

            # Add generated prompt as span event with MCP and GenAI semantic conventions
            span.add_event(
                "prompt_content_generated",
                {
                    # MCP semantic conventions
                    MCPAttributes.MCP_PROMPT_NAME: "custom_instrumentation_prompt",
                    MCPAttributes.MCP_PROMPT_CATEGORY: "custom_instrumentation",
                    MCPAttributes.MCP_PROMPT_OUTPUT_SIZE: len(message),
                    # GenAI semantic conventions
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "custom_instrumentation_guidance",
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                    # Prompt content
                    "prompt.content": message,
                    "prompt.content.length": len(message),
                    "prompt.content.lines": len(message.split("\n")),
                    "prompt.input.code_snippet_length": len(code_snippet),
                    "prompt.input.code_lines": len(code_snippet.split("\n")),
                    # Processing metadata
                    "timestamp": int(time.time() * 1000),
                },
            )

            span.add_event(
                "prompt_generated",
                {
                    "message_length": len(message),
                    "estimated_input_tokens": int(estimated_input_tokens),
                    "estimated_output_tokens": int(estimated_output_tokens),
                    "total_tokens": int(total_tokens),
                },
            )

            return PromptMessage(
                role="user",
                content=TextContent(type="text", text=message),
                messages=[
                    Message(role="user", content=TextContent(type="text", text=message))
                ],
            )
        except Exception as e:
            set_span_error(span, e)
            logger.error(
                "Failed to generate custom instrumentation prompt", exc_info=True
            )
            raise


@mcp.prompt
async def instrumentation_score_analysis_prompt(
    telemetry_data: str = "", service_name: str = "", focus_areas: str = ""
) -> PromptMessage:
    """Analyze instrumentation quality using the Instrumentation Score specification.

    Generates a user message asking for instrumentation quality analysis based on
    the Instrumentation Score rules and best practices.

    Args:
        telemetry_data: Optional telemetry data (traces, metrics, logs) to analyze
        service_name: Optional service name to focus the analysis on
        focus_areas: Optional comma-separated focus areas (e.g., "traces,metrics,resource_attributes")

    Returns:
        PromptMessage: A formatted message containing the instrumentation analysis request
    """
    import time

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.prompt.instrumentation_score_analysis", "prompt", session_id
    ) as span:
        try:
            add_span_attributes(
                span,
                **{
                    MCPAttributes.MCP_PROMPT_NAME: "instrumentation_score_analysis_prompt",
                    MCPAttributes.MCP_PROMPT_ARGUMENTS: f"service_name={service_name}, focus_areas={focus_areas}",
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "instrumentation_quality_analysis",
                    SpanAttributes.CODE_FUNCTION: "instrumentation_score_analysis_prompt",
                },
            )

            logger.info(
                "Generating instrumentation score analysis prompt",
                extra={
                    "service_name": service_name,
                    "focus_areas": focus_areas,
                    "has_telemetry_data": bool(telemetry_data),
                    "prompt_type": "instrumentation_score_analysis",
                },
            )

            message = instrumentation_score_analysis_prompt_func(
                telemetry_data=telemetry_data,
                service_name=service_name,
                focus_areas=focus_areas,
            )

            estimated_input_tokens = (
                len(f"{telemetry_data} {service_name} {focus_areas}".split()) * 1.3
            )
            estimated_output_tokens = len(message.split()) * 1.3
            total_tokens = estimated_input_tokens + estimated_output_tokens

            add_span_attributes(
                span,
                **{
                    GenAiAttributes.GEN_AI_USAGE_PROMPT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_COMPLETION_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                },
            )

            span.add_event(
                "prompt_generated",
                {
                    "message_length": len(message),
                    "estimated_input_tokens": int(estimated_input_tokens),
                    "estimated_output_tokens": int(estimated_output_tokens),
                    "total_tokens": int(total_tokens),
                },
            )

            return PromptMessage(
                role="user",
                content=TextContent(type="text", text=message),
                messages=[
                    Message(role="user", content=TextContent(type="text", text=message))
                ],
            )
        except Exception as e:
            set_span_error(span, e)
            logger.error(
                "Failed to generate instrumentation score analysis prompt",
                exc_info=True,
            )
            raise


@mcp.prompt
async def instrumentation_score_rules_prompt(
    rule_categories: str = "", impact_levels: str = ""
) -> PromptMessage:
    """Explain Instrumentation Score rules and their importance.

    Generates a user message asking for explanation of the Instrumentation Score
    rule system, including rule categories, impact levels, and implementation guidance.

    Args:
        rule_categories: Optional comma-separated rule categories (e.g., "RES,SPA,MET")
        impact_levels: Optional comma-separated impact levels (e.g., "Critical,Important")

    Returns:
        PromptMessage: A formatted message containing the rules explanation request
    """
    import time

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.prompt.instrumentation_score_rules", "prompt", session_id
    ) as span:
        try:
            add_span_attributes(
                span,
                **{
                    MCPAttributes.MCP_PROMPT_NAME: "instrumentation_score_rules_prompt",
                    MCPAttributes.MCP_PROMPT_ARGUMENTS: f"rule_categories={rule_categories}, impact_levels={impact_levels}",
                    GenAiAttributes.GEN_AI_SYSTEM: "opentelemetry-mcp",
                    GenAiAttributes.GEN_AI_OPERATION_NAME: "instrumentation_rules_explanation",
                    SpanAttributes.CODE_FUNCTION: "instrumentation_score_rules_prompt",
                },
            )

            logger.info(
                "Generating instrumentation score rules prompt",
                extra={
                    "rule_categories": rule_categories,
                    "impact_levels": impact_levels,
                    "prompt_type": "instrumentation_score_rules",
                },
            )

            message = instrumentation_score_rules_prompt_func(
                rule_categories=rule_categories,
                impact_levels=impact_levels,
            )

            estimated_input_tokens = (
                len(f"{rule_categories} {impact_levels}".split()) * 1.3
            )
            estimated_output_tokens = len(message.split()) * 1.3
            total_tokens = estimated_input_tokens + estimated_output_tokens

            add_span_attributes(
                span,
                **{
                    GenAiAttributes.GEN_AI_REQUEST_MODEL: "user-provided",
                    GenAiAttributes.GEN_AI_USAGE_INPUT_TOKENS: int(
                        estimated_input_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_OUTPUT_TOKENS: int(
                        estimated_output_tokens
                    ),
                    GenAiAttributes.GEN_AI_USAGE_TOTAL_TOKENS: int(total_tokens),
                },
            )

            span.add_event(
                "prompt_generated",
                {
                    "message_length": len(message),
                    "estimated_input_tokens": int(estimated_input_tokens),
                    "estimated_output_tokens": int(estimated_output_tokens),
                    "total_tokens": int(total_tokens),
                },
            )

            return PromptMessage(
                role="user",
                content=TextContent(type="text", text=message),
                messages=[
                    Message(role="user", content=TextContent(type="text", text=message))
                ],
            )
        except Exception as e:
            set_span_error(span, e)
            logger.error(
                "Failed to generate instrumentation score rules prompt",
                exc_info=True,
            )
            raise


@mcp.tool
async def list_opentelemetry_repos():
    """List OpenTelemetry repositories

    Returns a list of OpenTelemetry repositories
    """
    import time

    start_time = time.time()

    # Create true root span for this MCP tool operation with session tracking
    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.list_opentelemetry_repos", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="list_opentelemetry_repos",
                input_data={},
                tool_category="repository_management",
                data_source="static_list",
                cache_enabled=False,
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "list_opentelemetry_repos",
                    MCPAttributes.MCP_TOOL_CATEGORY: "repository_management",
                    "data.source": "opentelemetry_repos.py",
                    "operation.complexity": "low",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="list_opentelemetry_repos",
                    expected_operation="fetch_static_repository_list",
                    cache_strategy="none",
                ),
            )

            logger.info(
                "Fetching OpenTelemetry repositories list",
                extra={
                    "session_id": session_id,
                    "operation": "list_repos",
                    "tool_category": "repository_management",
                },
            )

            repositories = await get_opentelemetry_repos()

            # Add operation metrics with detailed results
            output_data = {"repositories": repositories}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                repositories_count=len(repositories),
                data_freshness="static",
                result_size_bytes=len(str(repositories)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "repositories.count": len(repositories),
                    "result.success": True,
                    "result.type": "repository_list",
                    "data.freshness": "static",
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.1 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "repositories_fetched",
                create_span_event(
                    "repositories_fetched",
                    "tool",
                    tool_name="list_opentelemetry_repos",
                    count=len(repositories),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(repositories)),
                    success=True,
                    data_source="static_list",
                ),
            )

            logger.info(
                "Successfully fetched repositories",
                extra={
                    "repository_count": len(repositories),
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"repositories": repositories}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="list_repos",
                session_id=session_id,
                tool_name="list_opentelemetry_repos",
                processing_time_ms=int((time.time() - start_time) * 1000),
                repositories_count=(
                    len(repositories) if "repositories" in locals() else 0
                ),
                data_source="opentelemetry_repos.py",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="list_opentelemetry_repos",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="repository_fetch",
                ),
            )

            logger.error(
                "Failed to fetch OpenTelemetry repositories",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "list_opentelemetry_repos",
                },
            )
            raise


@app.get("/repos")
async def list_opentelemetry_repos_http():
    """HTTP endpoint for listing OpenTelemetry repositories"""
    result = await list_opentelemetry_repos()
    return result


@mcp.tool
async def list_opentelemetry_issues(repo: str = "opentelemetry-python"):
    """Get OpenTelemetry repository issues

    Returns issues from a specific OpenTelemetry repository

    Args:
        repo: Repository name (e.g. opentelemetry-python)
    """
    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.list_opentelemetry_issues", "tool", session_id
    ) as span:
        try:
            add_span_attributes(
                span,
                **{
                    MCPAttributes.MCP_TOOL_NAME: "list_opentelemetry_issues",
                    MCPAttributes.MCP_TOOL_ARGUMENTS: f"repo={repo}",
                    SpanAttributes.CODE_FUNCTION: "list_opentelemetry_issues",
                    "github.repository": repo,
                },
            )

            logger.info("Fetching repository issues", extra={"repository": repo})

            issues = await get_repo_issues(repo)

            add_span_attributes(span, **{"issues.count": len(issues)})

            span.add_event("issues_fetched", {"repository": repo, "count": len(issues)})

            logger.info(
                "Successfully fetched issues",
                extra={"repository": repo, "issue_count": len(issues)},
            )

            return {"issues": issues}
        except Exception as e:
            set_span_error(span, e)
            logger.error(
                "Failed to fetch repository issues",
                exc_info=True,
                extra={"repository": repo},
            )
            raise


@app.get("/issues")
async def list_opentelemetry_issues_http(repo: str = "opentelemetry-python"):
    """HTTP endpoint for getting OpenTelemetry repository issues"""
    result = await list_opentelemetry_issues(repo)
    return result


@mcp.tool
async def search_opentelemetry_issues(
    repo: str = "opentelemetry-python", keywords: str = "metrics"
):
    """Search OpenTelemetry repository issues

    Search for issues in a specific OpenTelemetry repository using keywords

    Args:
        repo: Repository name (e.g. opentelemetry-python)
        keywords: Keywords to search for in issues
    """
    import time

    start_time = time.time()

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.search_opentelemetry_issues", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            input_data = {"repo": repo, "keywords": keywords}
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="search_opentelemetry_issues",
                input_data=input_data,
                tool_category="issue_management",
                data_source="github_api",
                search_complexity="keyword_based",
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "search_opentelemetry_issues",
                    MCPAttributes.MCP_TOOL_CATEGORY: "issue_management",
                    MCPAttributes.MCP_TOOL_ARGUMENTS: f"repo={repo},keywords={keywords}",
                    "github.repository": repo,
                    "search.keywords": keywords,
                    "search.complexity": "keyword_based",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="search_opentelemetry_issues",
                    expected_operation="search_github_issues",
                    cache_strategy="check_then_fetch",
                ),
            )

            logger.info(
                "Searching repository issues",
                extra={
                    "repository": repo,
                    "keywords": keywords,
                    "session_id": session_id,
                    "operation": "search_issues",
                    "tool_category": "issue_management",
                },
            )

            issues = await search_repo_issues(repo, keywords)

            # Add operation metrics with detailed results
            output_data = {"issues": issues}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                issues_count=len(issues),
                keywords_count=len(keywords.split()),
                result_size_bytes=len(str(issues)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "issues.count": len(issues),
                    "result.success": True,
                    "result.type": "issue_search_results",
                    "keywords": keywords,
                    "repository": repo,
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.5 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "issues_searched",
                create_span_event(
                    "issues_searched",
                    "tool",
                    tool_name="search_opentelemetry_issues",
                    count=len(issues),
                    keywords=keywords,
                    repository=repo,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(issues)),
                    success=True,
                    data_source="github_api",
                ),
            )

            logger.info(
                "Successfully searched issues",
                extra={
                    "repository": repo,
                    "keywords": keywords,
                    "issue_count": len(issues),
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"issues": issues}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="search_issues",
                session_id=session_id,
                tool_name="search_opentelemetry_issues",
                processing_time_ms=int((time.time() - start_time) * 1000),
                repository=repo,
                keywords=keywords,
                issues_count=len(issues) if "issues" in locals() else 0,
                data_source="github_api",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="search_opentelemetry_issues",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="issue_search",
                    repository=repo,
                    keywords=keywords,
                ),
            )

            logger.error(
                "Failed to search repository issues",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "repository": repo,
                    "keywords": keywords,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "search_opentelemetry_issues",
                },
            )
            raise


@app.get("/search/issues")
async def search_opentelemetry_issues_http(
    repo: str = "opentelemetry-python", keywords: str = "metrics"
):
    """HTTP endpoint for searching OpenTelemetry repository issues"""
    result = await search_opentelemetry_issues(repo, keywords)
    return result


@mcp.tool
async def get_opentelemetry_docs(language: str = "python"):
    """Get OpenTelemetry documentation by language

    Returns OpenTelemetry documentation for a specific programming language

    Args:
        language: Programming language (e.g. python, javascript, go, java)
    """
    import time

    start_time = time.time()

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.get_opentelemetry_docs", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            input_data = {"language": language}
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="get_opentelemetry_docs",
                input_data=input_data,
                tool_category="documentation_access",
                data_source="static_html",
                cache_enabled=True,
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "get_opentelemetry_docs",
                    MCPAttributes.MCP_TOOL_CATEGORY: "documentation_access",
                    MCPAttributes.MCP_TOOL_ARGUMENTS: f"language={language}",
                    "documentation.language": language,
                    "data.source": "static_html",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="get_opentelemetry_docs",
                    expected_operation="fetch_documentation",
                    cache_strategy="check_then_fetch",
                ),
            )

            logger.info(
                "Fetching OpenTelemetry documentation",
                extra={
                    "language": language,
                    "session_id": session_id,
                    "operation": "get_docs",
                    "tool_category": "documentation_access",
                },
            )

            docs = await get_docs_by_language(language)

            # Add operation metrics with detailed results
            output_data = {"docs": docs}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                docs_length=len(str(docs)),
                language=language,
                result_size_bytes=len(str(docs)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "docs.length": len(str(docs)),
                    "result.success": True,
                    "result.type": "documentation",
                    "language": language,
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.1 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "docs_fetched",
                create_span_event(
                    "docs_fetched",
                    "tool",
                    tool_name="get_opentelemetry_docs",
                    docs_length=len(str(docs)),
                    language=language,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(docs)),
                    success=True,
                    data_source="static_html",
                ),
            )

            logger.info(
                "Successfully fetched documentation",
                extra={
                    "language": language,
                    "docs_length": len(str(docs)),
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"docs": docs}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="get_docs",
                session_id=session_id,
                tool_name="get_opentelemetry_docs",
                processing_time_ms=int((time.time() - start_time) * 1000),
                language=language,
                docs_length=len(docs) if "docs" in locals() else 0,
                data_source="static_html",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="get_opentelemetry_docs",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="documentation_fetch",
                    language=language,
                ),
            )

            logger.error(
                "Failed to fetch OpenTelemetry documentation",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "language": language,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "get_opentelemetry_docs",
                },
            )
            raise


@app.get("/docs/{language}")
async def get_opentelemetry_docs_http(language: str = "python"):
    """HTTP endpoint for getting OpenTelemetry documentation"""
    result = await get_opentelemetry_docs(language)
    return result


@mcp.tool
async def get_opentelemetry_examples(language: str = "python"):
    """Get OpenTelemetry examples by language

    Returns OpenTelemetry code examples for a specific programming language

    Args:
        language: Programming language (e.g. python, javascript, go, java)
    """
    import time

    start_time = time.time()

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.get_opentelemetry_examples", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            input_data = {"language": language}
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="get_opentelemetry_examples",
                input_data=input_data,
                tool_category="examples_access",
                data_source="static_html",
                cache_enabled=True,
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "get_opentelemetry_examples",
                    MCPAttributes.MCP_TOOL_CATEGORY: "examples_access",
                    MCPAttributes.MCP_TOOL_ARGUMENTS: f"language={language}",
                    "examples.language": language,
                    "data.source": "static_html",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="get_opentelemetry_examples",
                    expected_operation="fetch_examples",
                    cache_strategy="check_then_fetch",
                ),
            )

            logger.info(
                "Fetching OpenTelemetry examples",
                extra={
                    "language": language,
                    "session_id": session_id,
                    "operation": "get_examples",
                    "tool_category": "examples_access",
                },
            )

            examples = await get_demo_services_by_language(language)

            # Add operation metrics with detailed results
            output_data = {"examples": examples}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                examples_length=len(str(examples)),
                language=language,
                result_size_bytes=len(str(examples)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "examples.length": len(str(examples)),
                    "result.success": True,
                    "result.type": "code_examples",
                    "language": language,
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.1 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "examples_fetched",
                create_span_event(
                    "examples_fetched",
                    "tool",
                    tool_name="get_opentelemetry_examples",
                    examples_length=len(str(examples)),
                    language=language,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(examples)),
                    success=True,
                    data_source="static_html",
                ),
            )

            logger.info(
                "Successfully fetched examples",
                extra={
                    "language": language,
                    "examples_length": len(str(examples)),
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"examples": examples}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="get_examples",
                session_id=session_id,
                tool_name="get_opentelemetry_examples",
                processing_time_ms=int((time.time() - start_time) * 1000),
                language=language,
                examples_length=len(examples) if "examples" in locals() else 0,
                data_source="static_html",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="get_opentelemetry_examples",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="examples_fetch",
                    language=language,
                ),
            )

            logger.error(
                "Failed to fetch OpenTelemetry examples",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "language": language,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "get_opentelemetry_examples",
                },
            )
            raise


@app.get("/examples/{language}")
async def get_opentelemetry_examples_http(language: str = "python"):
    """HTTP endpoint for getting OpenTelemetry examples"""
    result = await get_opentelemetry_examples(language)
    return result


@mcp.tool
async def get_semantic_conventions():
    """Get OpenTelemetry semantic conventions

    Returns OpenTelemetry semantic conventions for attributes
    """
    import time

    start_time = time.time()

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.get_semantic_conventions", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="get_semantic_conventions",
                input_data={},
                tool_category="semantic_conventions_access",
                data_source="github_api",
                cache_enabled=True,
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "get_semantic_conventions",
                    MCPAttributes.MCP_TOOL_CATEGORY: "semantic_conventions_access",
                    "data.source": "github_api",
                    "operation.complexity": "low",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="get_semantic_conventions",
                    expected_operation="fetch_semantic_conventions",
                    cache_strategy="check_then_fetch",
                ),
            )

            logger.info(
                "Fetching OpenTelemetry semantic conventions",
                extra={
                    "session_id": session_id,
                    "operation": "get_semantic_conventions",
                    "tool_category": "semantic_conventions_access",
                },
            )

            conventions = await fetch_semantic_conventions()

            # Add operation metrics with detailed results
            output_data = {"conventions": conventions}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                conventions_count=len(conventions) if isinstance(conventions, dict) else 0,
                result_size_bytes=len(str(conventions)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "conventions.count": len(conventions) if isinstance(conventions, dict) else 0,
                    "result.success": True,
                    "result.type": "semantic_conventions",
                    "data.freshness": "cached",
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.1 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "conventions_fetched",
                create_span_event(
                    "conventions_fetched",
                    "tool",
                    tool_name="get_semantic_conventions",
                    count=len(conventions) if isinstance(conventions, dict) else 0,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(conventions)),
                    success=True,
                    data_source="github_api",
                ),
            )

            logger.info(
                "Successfully fetched semantic conventions",
                extra={
                    "conventions_count": len(conventions) if isinstance(conventions, dict) else 0,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"conventions": conventions}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="get_semantic_conventions",
                session_id=session_id,
                tool_name="get_semantic_conventions",
                processing_time_ms=int((time.time() - start_time) * 1000),
                conventions_count=len(conventions) if "conventions" in locals() and isinstance(conventions, dict) else 0,
                data_source="github_api",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="get_semantic_conventions",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="semantic_conventions_fetch",
                ),
            )

            logger.error(
                "Failed to fetch OpenTelemetry semantic conventions",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "get_semantic_conventions",
                },
            )
            raise


@app.get("/semantic-conventions")
async def get_semantic_conventions_http():
    """HTTP endpoint for getting OpenTelemetry semantic conventions"""
    result = await get_semantic_conventions()
    return result


@mcp.tool
async def get_instrumentation_score_specification():
    """Get Instrumentation Score specification

    Returns the Instrumentation Score specification and rules
    """
    import time

    start_time = time.time()

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.get_instrumentation_score_specification", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="get_instrumentation_score_specification",
                input_data={},
                tool_category="instrumentation_score_access",
                data_source="github_api",
                cache_enabled=True,
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "get_instrumentation_score_specification",
                    MCPAttributes.MCP_TOOL_CATEGORY: "instrumentation_score_access",
                    "data.source": "github_api",
                    "operation.complexity": "low",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="get_instrumentation_score_specification",
                    expected_operation="fetch_score_specification",
                    cache_strategy="check_then_fetch",
                ),
            )

            logger.info(
                "Fetching Instrumentation Score specification",
                extra={
                    "session_id": session_id,
                    "operation": "get_instrumentation_score_specification",
                    "tool_category": "instrumentation_score_access",
                },
            )

            specification = await fetch_instrumentation_score_specification()

            # Add operation metrics with detailed results
            output_data = {"specification": specification}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                specification_length=len(str(specification)),
                result_size_bytes=len(str(specification)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "specification.length": len(str(specification)),
                    "result.success": True,
                    "result.type": "instrumentation_score_specification",
                    "data.freshness": "cached",
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.1 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "specification_fetched",
                create_span_event(
                    "specification_fetched",
                    "tool",
                    tool_name="get_instrumentation_score_specification",
                    specification_length=len(str(specification)),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(specification)),
                    success=True,
                    data_source="github_api",
                ),
            )

            logger.info(
                "Successfully fetched Instrumentation Score specification",
                extra={
                    "specification_length": len(str(specification)),
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"specification": specification}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="get_instrumentation_score_specification",
                session_id=session_id,
                tool_name="get_instrumentation_score_specification",
                processing_time_ms=int((time.time() - start_time) * 1000),
                specification_length=len(specification) if "specification" in locals() else 0,
                data_source="github_api",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="get_instrumentation_score_specification",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="specification_fetch",
                ),
            )

            logger.error(
                "Failed to fetch Instrumentation Score specification",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "get_instrumentation_score_specification",
                },
            )
            raise


@app.get("/instrumentation-score/specification")
async def get_instrumentation_score_specification_http():
    """HTTP endpoint for getting Instrumentation Score specification"""
    result = await get_instrumentation_score_specification()
    return result


@mcp.tool
async def get_instrumentation_score_rules():
    """Get Instrumentation Score rules

    Returns the Instrumentation Score rules for evaluation
    """
    import time

    start_time = time.time()

    session_id = extract_session_id_from_request()
    with create_root_span_context(
        tracer, "mcp.tool.get_instrumentation_score_rules", "tool", session_id
    ) as span:
        try:
            # Add comprehensive MCP operation context
            add_mcp_operation_context(
                span,
                operation_type="tool",
                operation_name="get_instrumentation_score_rules",
                input_data={},
                tool_category="instrumentation_score_access",
                data_source="github_api",
                cache_enabled=True,
            )

            # Add tool-specific attributes
            add_span_attributes(
                span,
                **{
                    SpanAttributes.CODE_FUNCTION: "get_instrumentation_score_rules",
                    MCPAttributes.MCP_TOOL_CATEGORY: "instrumentation_score_access",
                    "data.source": "github_api",
                    "operation.complexity": "low",
                },
            )

            # Add structured span event for tool start
            span.add_event(
                "tool_execution_started",
                create_span_event(
                    "tool_execution_started",
                    "tool",
                    tool_name="get_instrumentation_score_rules",
                    expected_operation="fetch_score_rules",
                    cache_strategy="check_then_fetch",
                ),
            )

            logger.info(
                "Fetching Instrumentation Score rules",
                extra={
                    "session_id": session_id,
                    "operation": "get_instrumentation_score_rules",
                    "tool_category": "instrumentation_score_access",
                },
            )

            rules = await fetch_instrumentation_score_rules()

            # Add operation metrics with detailed results
            output_data = {"rules": rules}
            add_operation_metrics(
                span,
                operation_type="tool",
                start_time=start_time,
                output_data=output_data,
                rules_count=len(rules) if isinstance(rules, dict) else 0,
                result_size_bytes=len(str(rules)),
            )

            # Add comprehensive result attributes
            add_span_attributes(
                span,
                **{
                    "rules.count": len(rules) if isinstance(rules, dict) else 0,
                    "result.success": True,
                    "result.type": "instrumentation_score_rules",
                    "data.freshness": "cached",
                    "performance.category": (
                        "fast" if (time.time() - start_time) < 0.1 else "normal"
                    ),
                },
            )

            # Add detailed completion event
            span.add_event(
                "rules_fetched",
                create_span_event(
                    "rules_fetched",
                    "tool",
                    tool_name="get_instrumentation_score_rules",
                    count=len(rules) if isinstance(rules, dict) else 0,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    result_size_bytes=len(str(rules)),
                    success=True,
                    data_source="github_api",
                ),
            )

            logger.info(
                "Successfully fetched Instrumentation Score rules",
                extra={
                    "rules_count": len(rules) if isinstance(rules, dict) else 0,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                },
            )

            return {"rules": rules}
        except Exception as e:
            # Enhanced error tracking with comprehensive context
            add_enhanced_error_attributes(
                span,
                e,
                operation="get_instrumentation_score_rules",
                session_id=session_id,
                tool_name="get_instrumentation_score_rules",
                processing_time_ms=int((time.time() - start_time) * 1000),
                rules_count=len(rules) if "rules" in locals() and isinstance(rules, dict) else 0,
                data_source="github_api",
            )

            # Add error event
            span.add_event(
                "tool_execution_failed",
                create_span_event(
                    "tool_execution_failed",
                    "tool",
                    tool_name="get_instrumentation_score_rules",
                    error_type=e.__class__.__name__,
                    error_message=str(e),
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    operation_stage="rules_fetch",
                ),
            )

            logger.error(
                "Failed to fetch Instrumentation Score rules",
                exc_info=True,
                extra={
                    "error_type": e.__class__.__name__,
                    "session_id": session_id,
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "tool_name": "get_instrumentation_score_rules",
                },
            )
            raise


@app.get("/instrumentation-score/rules")
async def get_instrumentation_score_rules_http():
    """HTTP endpoint for getting Instrumentation Score rules"""
    result = await get_instrumentation_score_rules()
    return result


def main():
    """Main entry point for the MCP server"""
    # Determine transport type from environment variables
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    mcp_port = os.getenv("MCP_PORT", "8080")
    service_port = os.getenv("SERVICE_PORT")

    with tracer.start_as_current_span("mcp.server.start") as span:
        add_span_attributes(
            span,
            **{
                MCPAttributes.MCP_TRANSPORT: transport,
                "server.port": service_port or mcp_port,
            },
        )

        # Automatically detect optimal host binding
        host = get_optimal_host_binding()

        # Validate the host binding before starting
        if not validate_host_binding(host):
            logger.warning(
                f"Host binding {host} validation failed, falling back to 0.0.0.0"
            )
            host = "0.0.0.0"

        span.add_event(
            "server_starting",
            {
                "transport": transport,
                "host": host,
                "port": service_port or mcp_port,
            },
        )

        try:
            # If SERVICE_PORT is set, use HTTP transport with both HTTP and SSE endpoints
            if service_port:
                port = int(service_port)
                logger.info(
                    f"Starting MCP server with HTTP transport (both /mcp and /sse endpoints) on {host}:{port}"
                )
                uvicorn.run(app, host=host, port=port, log_level="info")
            elif transport == "sse":
                port = int(mcp_port)
                logger.info(f"Starting MCP server with SSE transport on {host}:{port}")
                # FastMCP v2.x uses run_http_async for SSE
                asyncio.run(mcp.run_http_async(host=host, port=port))
            elif transport == "http":
                port = int(mcp_port)
                logger.info(
                    f"Starting MCP server with HTTP transport (both /mcp and /sse endpoints) on {host}:{port}"
                )
                uvicorn.run(app, host=host, port=port, log_level="info")
            else:
                # Default to stdio transport
                logger.info("Starting MCP server with STDIO transport")
                mcp.run()
        except KeyboardInterrupt:
            logger.info("Shutting down gracefully...")
        except Exception as e:
            set_span_error(span, e)
            logger.error("Failed to start MCP server", exc_info=True)
            raise


if __name__ == "__main__":
    main()