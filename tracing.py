import os
from phoenix.otel import register

_initialised = False

def init_tracing():
    global _initialised
    if _initialised:
        return
    register(
        project_name="agri-rag-bot",
        auto_instrument=True,
        endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317"),
    )
    _initialised = True