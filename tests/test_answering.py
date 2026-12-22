"""Tests for grounded answer prompts and source lists."""

from unittest.mock import MagicMock, patch

from sovereignlex.retrieval.answering import OllamaGroundedAnswerGenerator
from sovereignlex.retrieval.models import RetrievedChunk


def _chunk(chunk_id: str, source: str, page: int) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="Sample legal text.",
                          source=source, page_number=page, source_path=None,
                          similarity_score=0.5)


def _generator() -> OllamaGroundedAnswerGenerator:
    return OllamaGroundedAnswerGenerator(base_url="http://localhost:11434",
                                         model_name="test-model")


def test_comparison_template_needs_both_laws_in_question() -> None:
    generator = _generator()
    chunks = [_chunk("a", "CELEX_32016R0679_EN_TXT.pdf", 52),
              _chunk("b", "englisch_bdsg.pdf", 35)]

    plain = generator._build_prompt("When must a breach be reported?", chunks)
    comparison = generator._build_prompt("Vergleiche DSGVO und BDSG", chunks)

    assert "Ergaenzungen durch BDSG" not in plain
    assert "Ergaenzungen durch BDSG" in comparison


def test_prompt_numbers_evidence_instead_of_chunk_ids() -> None:
    prompt = _generator()._build_prompt(
        "question", [_chunk("uuid-1", "a.pdf", 3), _chunk("uuid-2", "b.pdf", 7)])

    assert '"id": 1' in prompt and '"id": 2' in prompt
    assert "uuid-1" not in prompt


def test_generate_appends_sources_with_file_and_page() -> None:
    response = MagicMock()
    response.json.return_value = {
        "response": "### Antwort\n- 72 Stunden [1]\n\n### Quellen\n- made up"}
    chunks = [_chunk("a", "CELEX_32016R0679_EN_TXT.pdf", 52)]

    with patch("sovereignlex.retrieval.answering.requests.post",
               return_value=response):
        answer = _generator().generate("question", chunks)

    assert "made up" not in answer.text
    assert answer.text.endswith(
        "### Quellen\n- [1] CELEX_32016R0679_EN_TXT.pdf, Seite 52")
    assert answer.used_chunk_ids == ["a"]
