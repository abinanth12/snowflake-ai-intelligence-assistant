
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator
)


class Claim(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    text: str = Field(
    min_length=1,
    max_length=300
)

    source_ids: list[int] = Field(
        min_length=1
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Claim cannot be empty")

        return value

    @field_validator("source_ids")
    @classmethod
    def validate_source_ids(cls, values):

        if any(value <= 0 for value in values):
            raise ValueError("Invalid source ID")

        return sorted(set(values))


class RAGResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    status: Literal[
        "answered",
        "insufficient_context"
    ]

    claims: list[Claim] = Field(
    max_length=3
)

    @model_validator(mode="after")
    def validate_status(self):

        if self.status == "answered" and not self.claims:

            raise ValueError(
                "Answered responses require claims"
            )

        if (
            self.status == "insufficient_context"
            and self.claims
        ):

            raise ValueError(
                "Insufficient context must have no claims"
            )

        return self


def build_response_schema(source_count):

    if source_count <= 0:
        raise ValueError("Source count must be positive")

    schema = RAGResponse.model_json_schema()

    schema["$defs"]["Claim"]["properties"][
        "source_ids"
    ]["items"] = {
        "type": "integer",
        "enum": list(range(1, source_count + 1))
    }

    return schema


def parse_response(raw_response, source_count):

    response = RAGResponse.model_validate_json(
        raw_response
    )

    for claim in response.claims:

        for source_id in claim.source_ids:

            if source_id > source_count:

                raise ValueError(
                    f"Unknown source ID: {source_id}"
                )

    return response


def render_answer(response):

    if response.status == "insufficient_context":

        return (
            "I do not have sufficient information in the "
            "available Snowflake documentation to answer "
            "this question."
        )

    lines = []

    for claim in response.claims:

        citations = " ".join(
            f"[{source_id}]"
            for source_id in claim.source_ids
        )

        lines.append(
            f"{claim.text} {citations}"
        )

    return "\n".join(lines)
