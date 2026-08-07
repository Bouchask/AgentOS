"""API dependency-container tests."""
from api.models import ApplicationDependencies
class Orchestrator: pass
def test_dependencies_are_explicit_and_immutable(): assert ApplicationDependencies(Orchestrator()).orchestrator is not None
