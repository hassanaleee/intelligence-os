"""OpenTelemetry tracing foundation (opt-in via OTEL_ENABLED=true)."""
from contextlib import contextmanager
import logging
from typing import Any, Dict, Iterator, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

try:
    from opentelemetry import trace
    _OTEL_AVAILABLE = True
except ImportError:
    trace = None
    _OTEL_AVAILABLE = False


def init_telemetry(service_name: Optional[str] = None) -> None:
    """
    Initializes OpenTelemetry tracer provider when OTEL_ENABLED=true.
    Uses standard opentelemetry-api and configures OTLP exporter if installed.
    """
    if not settings.OTEL_ENABLED:
        logger.debug("OpenTelemetry disabled (OTEL_ENABLED=false).")
        return

    if not _OTEL_AVAILABLE:
        logger.warning("OTEL_ENABLED=true but opentelemetry-api is not installed.")
        return

    svc = service_name or settings.OTEL_SERVICE_NAME
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({"service.name": svc, "deployment.environment": settings.ENVIRONMENT})
        provider = TracerProvider(resource=resource)

        if settings.OTEL_EXPORTER_OTLP_ENDPOINT:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            exporter = OTLPSpanExporter(endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT)
            provider.add_span_processor(BatchSpanProcessor(exporter))

        trace.set_tracer_provider(provider)
        logger.info(f"OpenTelemetry tracing initialized for service '{svc}'.")
    except Exception as exc:
        logger.warning(f"OpenTelemetry SDK/exporter not configured ({exc}); using API tracer.")


def get_tracer(name: str = "intelligence_os"):
    if _OTEL_AVAILABLE:
        return trace.get_tracer(name)
    return None


@contextmanager
def trace_span(name: str, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Any]:
    """Context manager emitting an OpenTelemetry span when tracing is active."""
    tracer = get_tracer()
    if tracer is None:
        yield None
        return

    with tracer.start_as_current_span(name) as span:
        if attributes and span is not None:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, str(v) if not isinstance(v, (bool, int, float, str)) else v)
        yield span
