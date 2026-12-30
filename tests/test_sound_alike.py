import pytest

from movie_pipeline.voice import sound_key, speech_check


@pytest.fixture(autouse=True)
def no_custom_pronunciations(monkeypatch):
    monkeypatch.setattr("movie_pipeline.voice.custom_pronunciations", lambda: {})


def test_sound_alike_names_pass_the_speech_check():
    assert speech_check("Number 5: Dredd.", [{"start": 0, "end": 2, "text": "number five dread"}])["accepted"]
    assert speech_check("Number 4: Carrie.", [{"start": 0, "end": 2, "text": "Number four, carry."}])["accepted"]
    assert not speech_check("Number 5: Dredd.", [{"start": 0, "end": 2, "text": "number five bread"}])["accepted"]
    assert not speech_check("Number 4: Carrie.", [{"start": 0, "end": 2, "text": "number four, cat"}])["accepted"]


def test_voicing_confusions_pass_but_other_words_do_not():
    assert speech_check("Number 4: Bandidos.", [{"start": 0, "end": 2, "text": "Number four, Banditos."}])["accepted"]
    assert not speech_check("Number 4: Bandidos.", [{"start": 0, "end": 2, "text": "Number four, bananas."}])["accepted"]


@pytest.mark.parametrize("heard", [
    "Number 5: Bandidos.",
    "Number 5 Banditos",
    "Number five, Banditos.",
    "Number five, Bandidos.",
    "5. Banditos",  # ASR may omit the rank label while preserving the exact number/title.
])
def test_failed_production_announcement_variants_match_completely(heard):
    result = speech_check("Number 5: Bandidos.", [{"start": 0, "end": 2, "text": heard}])
    assert result["accepted"], result
    assert result["coverage"] == 1
    assert result["precision"] == 1
    assert result["heard"] == heard


@pytest.mark.parametrize("heard", [
    "Number five",
    "Number five bananas",
    "Number four Banditos",
    "6. Banditos",  # A different numerical rank is still rejected.
    "Banditos",
    "Number five Banditos. Number five Banditos.",
])
def test_sound_alikes_do_not_accept_missing_wrong_or_repeated_speech(heard):
    result = speech_check("Number 5: Bandidos.", [{"start": 0, "end": 2, "text": heard}])
    assert not result["accepted"], result


def test_short_sound_keys_do_not_create_unrelated_word_matches():
    assert sound_key("Bandidos") == sound_key("Banditos")
    assert sound_key("Bandidos") != sound_key("bananas")
    assert sound_key("cat") == ""
    assert sound_key("core") == ""


@pytest.mark.parametrize("heard", ["Number 1: The Pitt.", "1. The Pit", "Number one, the pit."])
def test_double_letters_heard_singly_still_match(heard):
    assert speech_check("Number 1: The Pitt.", [{"start": 0, "end": 2, "text": heard}])["accepted"]


def test_double_letter_rule_keeps_other_words_apart():
    assert not speech_check("Number 1: The Pitt.", [{"start": 0, "end": 2, "text": "Number one, the pet."}])["accepted"]
