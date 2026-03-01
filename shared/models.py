from dataclasses import dataclass

from shared.enums import Rating


@dataclass
class DimensionScore:
    dimension_id: str  # e.g. "knowledge", "experience"
    label: str  # human-readable, from DimensionConfig.label
    rating: Rating  # the enum value from the LLM response
    justification: str  # LLM-produced explanation text
    weight: float  # weight as configured (stored for audit trail)
    all_valid: bool  # False if retry failed; best-effort data
