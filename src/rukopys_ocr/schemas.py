from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def to_xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x2, self.y2


@dataclass
class TextRegion:
    bbox: BoundingBox
    region_type: str = "handwritten_text"
    confidence: float = 0.0
    text: str = ""
    metadata: dict[str, str | float | int] = field(default_factory=dict)


@dataclass
class DocumentPrediction:
    image_id: str
    image_path: Path
    regions: list[TextRegion]
    page_text: str

    def to_submission_text(self) -> str:
        return self.page_text.strip()
