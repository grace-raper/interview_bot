from shared.enums import Rating, RATING_MAP, Recommendation


def test_rating_values():
    assert Rating.EXCEEDS.value == 5
    assert Rating.MEETS.value == 4
    assert Rating.APPROACHING.value == 3
    assert Rating.BELOW.value == 2
    assert Rating.ABSENT.value == 1



def test_rating_map_contains_all_members():
    assert set(RATING_MAP.keys()) == {m.name for m in Rating}
    for member in Rating:
        assert RATING_MAP[member.name] is member


def test_recommendation_members():
    expected = {
        "STRONG_PROCEED": "strong_proceed",
        "PROCEED": "proceed",
        "HOLD": "hold",
        "REJECT": "reject",
    }
    assert {r.name: r.value for r in Recommendation} == expected
