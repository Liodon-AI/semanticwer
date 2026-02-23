"""
SemanticWER: Meaning-Aware ASR Evaluation Toolkit
=================================================

Evaluation framework for speech-to-LLM systems.

    SemanticWER = w1·L + w2·E + w3·S + w4·T

Quick start::

    from semanticwer import SemanticWER

    metric = SemanticWER()
    result = metric(
        reference="The patient was prescribed 50mg of metformin",
        hypothesis="The patient was prescribed 15mg of metformin",
    )
    print(result.summary())

With task evaluation::

    from semanticwer import SemanticWER
    from semanticwer.modules.task import TaskModule

    metric = SemanticWER(
        weights=(0.25, 0.25, 0.25, 0.25),
        task_fn=TaskModule.rouge_adapter("rougeL"),
    )
    result = metric(ref, hyp)
    print(result.task_score)
"""

from importlib.metadata import version, PackageNotFoundError

from .metric import SemanticWER
from .result import SemanticWERResult, LexicalResult, EntityResult, SemanticResult, TaskResult
from .modules.lexical import LexicalModule
from .modules.entity import EntityModule
from .modules.semantic import SemanticModule
from .modules.task import TaskModule

try:
    __version__ = version("semanticwer")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

__all__ = [
    "SemanticWER",
    "SemanticWERResult",
    "LexicalResult",
    "EntityResult",
    "SemanticResult",
    "TaskResult",
    "LexicalModule",
    "EntityModule",
    "SemanticModule",
    "TaskModule",
    "__version__",
]
