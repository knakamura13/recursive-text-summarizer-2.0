import json

import pytest

from summarizer.compression import (
    BAND_TOLERANCE,
    RETENTION_RATIO,
    CompressionError,
    build_compression_request,
    compress_to_target,
    compression_pass_work_ids,
    parse_compressed_draft,
    retain_sentences_with_missing_literals,
    retain_sentences_with_omitted_numbers,
    word_count,
    _above_ceiling,
    _in_band,
    _under_floor,
)
from summarizer.cache import CacheStore
from summarizer.providers.base import GenerationResult, ProviderResponseError
from summarizer.segmentation import CacheCoordinator
from summarizer.text import default_sentence_tokenizer


class Provider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        text = self._responses[min(self.calls - 1, len(self._responses) - 1)]
        return GenerationResult(text=text, provider="fake", model=request.model)


def test_compression_prompt_avoids_legacy_fragments() -> None:
    request = build_compression_request(
        "Sample chunk.",
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_word_count=7,
        operation_id="compression:C01K000001",
    )
    assert "Ignore complete sentences" not in request.instructions
    assert "Abbreviate" not in request.instructions
    assert "complete sentences" in request.instructions.lower()


def test_parse_compressed_draft_rejects_only_an_owned_segment_id() -> None:
    with pytest.raises(CompressionError, match="internal segment id"):
        parse_compressed_draft(
            '{"text":"The hall vanished (S000001)."}',
            subject="C01K000001",
            owned=("S000001",),
        )

    draft = parse_compressed_draft(
        '{"text":"The sample (S123456) remained."}',
        subject="C01K000001",
        owned=("S000001",),
    )

    assert draft.text == "The sample (S123456) remained."


def test_stop_rules_without_model_calls() -> None:
    provider = Provider([])
    target = 100
    low = int(target * (1 - BAND_TOLERANCE))
    in_band = compress_to_target(
        " ".join(["word"] * low),
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=target,
    )
    assert in_band.passes == 0
    assert provider.calls == 0
    assert _in_band(word_count(in_band.text), target)

    under = compress_to_target(
        " ".join(["word"] * (low - 5)),
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=target,
    )
    assert under.passes == 0
    assert _under_floor(word_count(under.text), target)


def test_compress_pass_invokes_provider() -> None:
    provider = Provider(['{"text":"Shorter summary text."}'])
    result = compress_to_target(
        " ".join(["word"] * 500),
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=100,
    )
    assert provider.calls >= 1
    assert result.text


class Trimming:
    """Keep about a fixed fraction of each chunk's words in whole sentences;
    record pass indexes."""

    def __init__(self, keep: float) -> None:
        self.keep = keep
        self.passes: list[int] = []

    def generate(self, request):
        self.passes.append(int(request.operation_id.split(":C")[1][:2]))
        chunk = request.input_text.split("\n", 1)[1].rsplit("\n", 1)[0]
        wanted = max(1, round(len(chunk.split()) * self.keep))
        kept: list[str] = []
        for sentence in default_sentence_tokenizer(chunk):
            if kept and len(" ".join(kept).split()) >= wanted:
                break
            kept.append(sentence.strip())
        text = " ".join(kept)
        return GenerationResult(text=f'{{"text": "{text}"}}', provider="fake", model=request.model)


def _sentences(count: int) -> str:
    return " ".join(f"Sentence {index} has several plain words in it." for index in range(count))


def test_light_passes_repeat_until_the_text_is_within_the_band() -> None:
    # Each pass keeps 80% of the words, so reaching 100 +-10% from 800 words
    # takes ten passes, more than any fixed small cap would allow.
    provider = Trimming(0.8)
    reserved: list[tuple[str, ...]] = []

    result = compress_to_target(
        _sentences(100),
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=100,
        reserve_work=reserved.append,
    )

    assert not _above_ceiling(word_count(result.text), 100)
    assert result.passes == max(provider.passes) > 4
    # Each pass's work is planned before its first request.
    assert [ids[0][:3] for ids in reserved] == [f"C{p:02d}" for p in range(1, result.passes + 1)]


def test_passes_stop_and_keep_the_longer_text_when_a_pass_no_longer_shortens() -> None:
    provider = Provider(['{"text":"Sentence one has several plain words in it."}'])
    source = _sentences(1)

    result = compress_to_target(
        f"{source} {source} {source}",
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=5,
    )

    # One chunk shortened to one sentence, then a pass that cannot shorten it.
    assert result.text == "Sentence one has several plain words in it."
    assert result.passes == 1


def _answer(text: str) -> str:
    return json.dumps({"text": text})


def _rejected_pass_run(responses: list[str], **options: object):
    provider = Provider([_answer(item) for item in responses])
    reserved: list[tuple[str, ...]] = []
    result = compress_to_target(
        _sentences(3),
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=8,
        reserve_work=reserved.append,
        **options,
    )
    return result, provider, reserved


def test_one_rejected_pass_ends_compression_by_default() -> None:
    short = "Sentence 0 has several plain words in it."
    result, provider, _ = _rejected_pass_run([_sentences(3), short])

    assert provider.calls == 1
    assert result.text == _sentences(3) and result.passes == 0


def test_a_rejected_pass_is_retried_under_the_next_pass_index() -> None:
    short = "Sentence 0 has several plain words in it."
    result, provider, reserved = _rejected_pass_run(
        [_sentences(3), short], rejected_pass_limit=3
    )

    # The first pass is discarded and the second shortens the text into the
    # band. `passes` counts accepted passes; both attempts' work was planned.
    assert provider.calls == 2
    assert result.text == short and result.passes == 1
    assert [ids[0] for ids in reserved] == ["C01K000001", "C02K000001"]


def test_the_rejection_count_resets_after_an_accepted_pass() -> None:
    # Reject, accept (still above the band), reject, reject: the second run of
    # rejections is a fresh count, so only then does the limit of two stop it.
    half = "Sentence 0 has several plain words in it. Sentence 1 has several plain words in it."
    result, provider, _ = _rejected_pass_run(
        [_sentences(3), half, half], rejected_pass_limit=2
    )

    assert provider.calls == 4
    assert result.text == half and result.passes == 1


def test_consecutive_rejected_passes_stop_at_the_limit_and_keep_the_longer_text() -> None:
    result, provider, reserved = _rejected_pass_run([_sentences(3)], rejected_pass_limit=3)

    assert provider.calls == 3
    assert result.text == _sentences(3) and result.passes == 0
    assert len(reserved) == 3


def test_a_rejected_pass_limit_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="rejected_pass_limit"):
        _rejected_pass_run([_sentences(3)], rejected_pass_limit=0)


class Scheduled:
    """Drop a scheduled number of words in each pass over one sentence."""

    def __init__(self, drops: dict[int, int]) -> None:
        self.drops = drops
        self.passes: list[int] = []

    def generate(self, request):
        pass_index = int(request.operation_id.split(":C")[1][:2])
        self.passes.append(pass_index)
        words = request.input_text.split("\n", 1)[1].rsplit("\n", 1)[0].split()
        text = " ".join(words[: len(words) - self.drops.get(pass_index, 1)]).rstrip(".") + "."
        return GenerationResult(text=f'{{"text": "{text}"}}', provider="fake", model=request.model)


def _run_scheduled(drops: dict[int, int]) -> Scheduled:
    provider = Scheduled(drops)
    compress_to_target(
        " ".join(f"w{index}" for index in range(150)) + ".",
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=10,
    )
    return provider


def test_passes_stop_after_three_slow_passes_in_a_row() -> None:
    # Pass 1 drops 30 of 150 words; each later pass drops 1 of ~120, under 1%.
    provider = _run_scheduled({1: 30})

    assert provider.passes == [1, 2, 3, 4]


def test_a_large_drop_resets_the_count_of_slow_passes() -> None:
    provider = _run_scheduled({1: 30, 4: 10})

    assert provider.passes == [1, 2, 3, 4, 5, 6, 7]


def test_retention_ratio_constant() -> None:
    assert RETENTION_RATIO == 0.70


def test_above_ceiling_helper() -> None:
    assert _above_ceiling(120, 100)
    assert not _above_ceiling(105, 100)


def test_compression_keeps_a_dropped_number_from_any_sentence() -> None:
    source = (
        "Alpha reviewed the harbour plan without figures. "
        "The council approved 42 units in March. "
        "Beta closed the meeting."
    )
    result = compress_to_target(
        source,
        Provider(['{"text":"Alpha reviewed the harbour plan. Beta closed the meeting."}']),
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=4,
        strict_numbers=True,
    )
    assert "approved 42 units in March" in result.text
    assert result.text.index("Beta closed") < result.text.index("approved 42")


def test_compression_may_drop_sentences_without_names_or_numbers() -> None:
    source = "Alpha reviewed the harbour plan. Beta closed the meeting after a long debate."
    shortened = "Alpha reviewed the harbour plan."
    assert retain_sentences_with_missing_literals(source, shortened) == shortened


def test_compression_does_not_duplicate_a_kept_literal() -> None:
    source = "The council approved 42 units in March. Beta closed the meeting."
    shortened = "The council approved 42 units in March."
    assert retain_sentences_with_missing_literals(source, shortened) == shortened


def test_literal_retention_is_off_unless_a_switch_is_on() -> None:
    source = "They built a stunning 963.6 foot skyscraper beside the river."
    shortened = "They built a nearly 1000 foot skyscraper beside the river."
    assert retain_sentences_with_missing_literals(source, shortened) == shortened

    named = "Professional skier Elyse Saugstad wore a backpack."
    shortened_name = "Professional skier Saugstad wore a backpack."
    assert retain_sentences_with_missing_literals(named, shortened_name) == shortened_name


def test_strict_numbers_restores_a_rounded_sentence() -> None:
    source = "They built a stunning 963.6 foot skyscraper beside the river."
    shortened = "They built a nearly 1000 foot skyscraper beside the river."
    restored = retain_sentences_with_missing_literals(
        source, shortened, strict_numbers=True
    )
    assert "963.6" in restored


def test_strict_names_restores_a_shortened_name() -> None:
    source = "Professional skier Elyse Saugstad wore a backpack."
    shortened = "Professional skier Saugstad wore a backpack."
    restored = retain_sentences_with_missing_literals(
        source, shortened, strict_names=True
    )
    assert "Elyse Saugstad" in restored


def _drop_the_numbered_sentence(*, strict_numbers: bool):
    source = (
        "Alpha reviewed the harbour plan in detail before lunch. "
        "The council approved 42 units in March after a long debate about funding."
    )
    provider = Provider(['{"text":"Alpha reviewed the harbour plan."}'])
    result = compress_to_target(
        source,
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=4,
        strict_numbers=strict_numbers,
    )
    return result, provider


def test_strict_numbers_keeps_the_numbered_sentence_when_a_pass_drops_it() -> None:
    result, _provider = _drop_the_numbered_sentence(strict_numbers=True)

    assert "The council approved 42 units in March" in result.text
    assert word_count(result.text) > 4 * (1 + BAND_TOLERANCE)
    assert "Alpha reviewed the harbour plan" in result.text


def test_without_strict_numbers_a_pass_may_drop_a_numbered_sentence() -> None:
    result, _provider = _drop_the_numbered_sentence(strict_numbers=False)

    assert result.text == "Alpha reviewed the harbour plan."
    assert result.passes == 1


def test_an_omitted_number_puts_its_source_sentence_back() -> None:
    source = "The council approved 42 units in March. Beta closed the meeting."
    shortened = "Beta closed the meeting."

    restored = retain_sentences_with_omitted_numbers(source, shortened)

    assert "The council approved 42 units in March." in restored
    assert "Beta closed the meeting." in restored


def test_a_rounded_number_is_not_treated_as_omitted() -> None:
    source = "They built a stunning 963.6 foot skyscraper beside the river."
    shortened = "They built a stunning nearly 1000 foot skyscraper beside the river."

    assert retain_sentences_with_omitted_numbers(source, shortened) == shortened


def test_an_unpunctuated_run_is_sent_in_bounded_chunks_with_their_allowances() -> None:
    """One long "sentence" or unspaced run would otherwise be one request of any size."""
    from summarizer.budget import ContextWindow, RequestLimits
    from summarizer.compression import CHUNK_CHAR_LIMIT, compression_pass_work_ids
    from summarizer.config import StrategyConfig

    class CharacterCounter:
        identity = "test:characters"
        exact = True
        monotonic = True

        def count(self, text: str) -> int:
            return len(text)

    class Recording:
        def __init__(self) -> None:
            self.requests = []

        def generate(self, request):
            self.requests.append(request)
            chunk = request.input_text.split("\n", 1)[1].rsplit("\n", 1)[0]
            words = chunk.split()
            text = " ".join(words[: max(1, int(len(words) * RETENTION_RATIO))])
            return GenerationResult(
                text=f'{{"text": "{text}"}}', provider="fake", model=request.model
            )

    source = "alpha " * 1_000 + "\u5b57" * 2_500
    provider = Recording()
    result = compress_to_target(
        source,
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=600,
        limits=RequestLimits(
            window=ContextWindow(tokens=8_192, assumed=False),
            config=StrategyConfig(),
            counter=CharacterCounter(),
            correction_headroom=0,
        ),
    )

    chunks = [
        request.input_text.split("\n", 1)[1].rsplit("\n", 1)[0]
        for request in provider.requests
    ]
    first_pass = [
        chunk
        for request, chunk in zip(provider.requests, chunks)
        if request.operation_id.startswith("compression:C01")
    ]
    assert len(first_pass) == len(compression_pass_work_ids(source, 1))
    assert "".join("".join(first_pass).split()) == "".join(source.split())
    assert all(len(chunk) <= CHUNK_CHAR_LIMIT for chunk in chunks)
    assert [request.max_output_tokens for request in provider.requests] == [
        len(chunk) + 64 for chunk in chunks
    ]
    # Slices of the unspaced run rejoin without a separator, and pieces of the
    # one long sentence rejoin with a space rather than a paragraph break.
    assert "\u5b57" * 2_500 in result.text
    assert "\n\n" not in result.text


def _sentence_of(length: int, first: str) -> str:
    """One sentence of exactly `length` characters."""
    return (first + " word" * length)[: length - 2].rstrip().ljust(length - 1, "s") + "."


@pytest.mark.parametrize(
    "lengths",
    [
        pytest.param((1000,), id="one sentence of exactly the limit"),
        pytest.param((500, 499), id="first chunk one over with its space"),
        pytest.param((900, 500, 500), id="later chunk one over with its space"),
    ],
)
def test_sentences_that_fill_a_chunk_to_the_limit_are_not_cut(lengths) -> None:
    """The uncounted space once cut the last word off into a request of its own."""
    from summarizer.compression import CHUNK_CHAR_LIMIT, _compression_chunks

    sentences = [_sentence_of(length, "The") for length in lengths]
    assert [len(sentence) for sentence in sentences] == list(lengths)

    chunks = _compression_chunks(" ".join(sentences))

    assert not any(split for _separator, _chunk, split in chunks)
    assert all(chunk.endswith(".") for _separator, chunk, _split in chunks)
    assert all(len(chunk.strip()) <= CHUNK_CHAR_LIMIT for _separator, chunk, _split in chunks)
    assert " ".join(chunk.strip() for _separator, chunk, _split in chunks) == " ".join(sentences)


# One chunk: a quotation-heavy passage well above a small target.
_QUOTED = (
    "The coach met the team before the final. She told them the plan in detail. "
    "The captain repeated the plan to every player on the bench. "
    "Everyone agreed to follow it for the whole of the second half."
)


def _compress_once(answer: str, chunk: str = _QUOTED):
    provider = Provider([json.dumps({"text": answer})])
    result = compress_to_target(
        chunk, provider, source_id="a" * 64, model="m", timeout_seconds=30, target_words=5
    )
    return provider, result


def test_a_shortened_chunk_that_stops_mid_sentence_is_discarded_and_the_chunk_kept() -> None:
    # A double quotation mark closed the JSON text field mid-sentence.
    provider, result = _compress_once("The coach met the team. She told them ")

    assert result.text == _QUOTED
    assert result.passes == 0
    assert provider.calls == 1


def test_a_complete_shortened_chunk_is_used() -> None:
    _, result = _compress_once("The coach told the team the plan. They followed it.")

    assert result.text == "The coach told the team the plan. They followed it."


def test_a_chunk_that_itself_ends_mid_sentence_still_rejects_a_cut_answer() -> None:
    chunk = _QUOTED + " The last line of the page ran on to the next and"
    _, result = _compress_once("The coach told the team the plan and", chunk)

    assert result.text == chunk


def test_pieces_of_an_over_long_sentence_keep_their_shortened_answers() -> None:
    # One unpunctuated run of about 2,400 characters is split into pieces
    # that end wherever the cut fell.
    source = " ".join(f"item{index}" for index in range(300))
    _, result = _compress_once("The run went on and", source)

    pieces = len(compression_pass_work_ids(source, 1))
    assert pieces > 1
    assert result.text == " ".join(["The run went on and"] * pieces)


class _Cut:
    """Raise as a provider does for an answer stopped at its output allowance."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        raise ProviderResponseError("Ollama stopped at the configured output token limit")


def _compress_with(provider, coordinator=None):
    return compress_to_target(
        _QUOTED, provider, source_id="a" * 64, model="m", timeout_seconds=30,
        target_words=5, coordinator=coordinator,
    )


def test_a_chunk_whose_answer_is_cut_off_is_kept_and_the_run_continues() -> None:
    provider = _Cut()

    result = _compress_with(provider)

    assert result.text == _QUOTED
    assert provider.calls == 1


def test_a_chunk_whose_answer_is_not_a_draft_is_kept() -> None:
    result = _compress_with(Provider(["not json"]))

    assert result.text == _QUOTED


def _coordinator(tmp_path) -> CacheCoordinator:
    return CacheCoordinator(
        store=CacheStore(tmp_path / "cache"), source_id="a" * 64,
        provider="openai", model="m", ollama_host="",
        counter_identity="test:characters", counter_exact=True,
        context_window_tokens=100_000, behavior={},
    )


def test_a_kept_chunk_is_not_cached(tmp_path) -> None:
    _compress_with(_Cut(), _coordinator(tmp_path))
    later = Provider(['{"text": "The coach told the team the plan."}'])

    result = _compress_with(later, _coordinator(tmp_path))

    assert later.calls >= 1
    assert result.text == "The coach told the team the plan."


class _Broken:
    """A provider defect, not a model answer."""

    def generate(self, request):
        raise ValueError("provider misconfigured")


def test_a_provider_defect_is_not_treated_as_a_model_answer() -> None:
    with pytest.raises(ValueError, match="misconfigured"):
        _compress_with(_Broken())


def _run_scheduled_with_abandon(drops: dict[int, int], abandon_above: int) -> Scheduled:
    provider = Scheduled(drops)
    compress_to_target(
        " ".join(f"w{index}" for index in range(150)) + ".",
        provider,
        source_id="a" * 64,
        model="m",
        timeout_seconds=30,
        target_words=10,
        abandon_above=abandon_above,
    )
    return provider


def test_compression_stops_once_it_cannot_reach_the_abandon_length() -> None:
    # Pass 1 keeps 120 of 150 words. Even if later passes shortened it twice
    # as much again (to about 77 words), it would stay above 60, so it stops.
    provider = _run_scheduled_with_abandon({1: 30}, abandon_above=60)

    assert provider.passes == [1]


def test_compression_continues_while_the_abandon_length_is_still_reachable() -> None:
    # Each pass drops 30 words, so the projection stays under 100 and the
    # passes go on toward the band.
    provider = _run_scheduled_with_abandon({1: 30, 2: 30, 3: 30, 4: 30}, abandon_above=100)

    assert provider.passes[:4] == [1, 2, 3, 4]
