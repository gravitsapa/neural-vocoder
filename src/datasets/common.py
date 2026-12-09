from dataclasses import dataclass
from typing import Optional

@dataclass
class Transcription:
    id: str
    text: str
    source_text: Optional[str]

SampleType = dict
IndexType = list[SampleType]
