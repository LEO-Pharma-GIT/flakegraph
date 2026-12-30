# SPDX-License-Identifier: Apache-2.0
"""Slides say which part of their deck they stand in: a divider slide's or a named section's."""

from kg_processor.adapters.ocr.slide_sections import (
    BREAKER,
    COVER,
    SlideSections,
    divider_rank,
)


def test_a_divider_is_told_by_its_layout_and_its_few_words() -> None:
    assert divider_rank("1_Cover (green)", "", "Garden visit: Norway") == COVER
    assert divider_rank("Title Slide", "", "Next steps") == COVER
    assert divider_rank("Renamed", "title", "Next steps") == COVER
    assert divider_rank("2_Breaker with photo", "", "Watering") == BREAKER
    assert divider_rank("Divider ", "", "Summary") == BREAKER
    assert divider_rank("Kapitel", "secHead", "Summary") == BREAKER
    # A layout for content that has a title is not a divider, nor is a slide with much to say.
    assert divider_rank("Title Only", "titleOnly", "Roses by region") == 0
    assert divider_rank("Title and Content", "obj", "Roses by region") == 0
    assert divider_rank("Cover (green)", "", "word " * 21) == 0
    assert divider_rank("Breaker", "", "") == 0


def test_a_cover_opens_a_part_and_a_breaker_one_inside_it() -> None:
    sections = SlideSections({})
    assert sections.above("s1", COVER, "Garden club") == []
    assert sections.above("s2", 0, "") == []
    assert sections.above("s3", COVER, "Garden visit: Norway") == []
    assert sections.above("s4", BREAKER, "Watering plan") == ["Garden visit: Norway"]
    assert sections.above("s5", 0, "") == ["Garden visit: Norway", "Watering plan"]
    assert sections.above("s6", BREAKER, "Pruning") == ["Garden visit: Norway"]
    assert sections.above("s7", COVER, "Garden visit: Chile") == []
    assert sections.above("s8", 0, "") == ["Garden visit: Chile"]


def test_named_sections_hold_the_dividers_inside_them() -> None:
    named = {"s1": "Default Section", "s2": "Soil", "s3": "Soil", "s4": "Soil", "s5": "Plan"}
    sections = SlideSections(named)
    assert sections.above("s1", COVER, "Review") == []
    # A divider that repeats its section's name adds nothing.
    assert sections.above("s2", COVER, "SOIL") == ["Soil"]
    assert sections.above("s3", BREAKER, "Compost") == ["Soil"]
    assert sections.above("s4", 0, "") == ["Soil", "Compost"]
    assert sections.above("s5", 0, "") == ["Plan"]


def test_one_section_over_the_whole_deck_is_left_out() -> None:
    sections = SlideSections({"s1": "Deck", "s2": "Deck"})
    assert sections.above("s2", 0, "") == []
