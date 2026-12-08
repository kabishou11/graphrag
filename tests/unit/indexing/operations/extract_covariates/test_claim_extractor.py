# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

from graphrag.index.operations.extract_covariates.claim_extractor import (
    ClaimExtractor,
)
from graphrag.prompts.index.extract_claims import EXTRACT_CLAIMS_PROMPT
from graphrag_llm.completion import create_completion
from graphrag_llm.config import LLMProviderType, ModelConfig

FIRST_ROUND = "(COMPANY A<|>GOVERNMENT AGENCY B<|>ANTI-COMPETITIVE PRACTICES<|>TRUE<|>2022-01-10T00:00:00<|>2022-01-10T00:00:00<|>Company A was fined<|>quote one)\n<|COMPLETE|>"
GLEANING_ROUND = "(PERSON C<|>NONE<|>CORRUPTION<|>SUSPECTED<|>2015-01-01T00:00:00<|>2015-12-30T00:00:00<|>Person C was suspected of corruption<|>quote two)\n<|COMPLETE|>"


async def _extract(responses: list[str], max_gleanings: int) -> list[dict]:
    model = create_completion(
        ModelConfig(
            type=LLMProviderType.MockLLM,
            model_provider="openai",
            model="gpt-4o",
            mock_responses=responses,
        )
    )
    extractor = ClaimExtractor(
        model=model,
        extraction_prompt=EXTRACT_CLAIMS_PROMPT,
        max_gleanings=max_gleanings,
    )
    result = await extractor(
        texts=["some text"],
        entity_spec="organization, person",
        resolved_entities={},
        claim_description="red flags",
    )
    return result.output


async def test_gleaning_round_claims_are_kept():
    output = await _extract([FIRST_ROUND, GLEANING_ROUND], max_gleanings=1)

    assert [claim["subject_id"] for claim in output] == ["COMPANY A", "PERSON C"]


async def test_bare_completion_delimiter_yields_no_claims():
    output = await _extract(["<|COMPLETE|>"], max_gleanings=0)

    assert output == []
