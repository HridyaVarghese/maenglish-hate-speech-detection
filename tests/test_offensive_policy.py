from maenglish.backend.services.offensive_policy import has_direct_insult


def test_clear_personal_insults_are_detected() -> None:
    assert has_direct_insult("You are stupid")
    assert has_direct_insult("That person is completely useless")
    assert has_direct_insult("Nee oru poori")


def test_directed_negative_description_is_detected_as_an_insult() -> None:
    assert has_direct_insult("u are a bad girl")
    assert has_direct_insult("You're a bad boy")
    assert not has_direct_insult("The girl had a bad day")


def test_normal_language_is_not_treated_as_a_direct_insult() -> None:
    assert not has_direct_insult("I like this movie")
    assert not has_direct_insult("Ningal parayunnath sheriyalla")
