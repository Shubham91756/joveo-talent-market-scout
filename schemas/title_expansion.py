"""Structured output schema for equivalent job-title suggestions."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.job import NonEmptyString


class TitleExpansion(BaseModel):
    """A bounded list of close occupational equivalents for a requested role."""

    model_config = ConfigDict(extra="forbid")

    suggested_titles: list[NonEmptyString] = Field(
        default_factory=list,
        max_length=5,
        description="Up to five genuine, close occupational equivalents.",
    )

    @model_validator(mode="after")
    def reject_duplicate_titles(self) -> Self:
        normalized_titles = [
            " ".join(title.split()).casefold() for title in self.suggested_titles
        ]
        if len(normalized_titles) != len(set(normalized_titles)):
            raise ValueError("suggested_titles must not contain duplicate titles")
        return self
