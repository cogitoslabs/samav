"""Thin dataset adapter protocol reused by DEAP (P1-S03) and MAHNOB-HCI (P1-S14)."""

from pathlib import Path
from typing import Protocol

from samav.data.schemas import ChannelMetadata, ProvenanceManifest, SubjectRecord


class DatasetAdapter(Protocol):
    """Dataset-agnostic ingestion & loading boundary."""

    def onboard(
        self,
        source_path: Path | None,
        s3_uri: str | None,
        *,
        dry_run: bool = False,
    ) -> ProvenanceManifest: ...

    def load_subject(self, subject_id: str) -> SubjectRecord: ...

    def channel_metadata(self) -> ChannelMetadata: ...
