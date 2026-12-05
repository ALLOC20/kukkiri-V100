from kukkiri import update

DATA = {
    "minimum": "0.15.1",
    "messages": [
        {"id": "a", "text": {"en": "Hello", "zh_CN": "你好"}, "link": "https://example.com/x"},
        {"id": "old-only", "text": "Please reinstall", "below": "0.15.1"},
        {"id": "expired", "text": "Gone", "until": "2026-01-01"},
        {"id": "bad-link", "text": "Hi", "link": "javascript:alert(1)"},
        {"text": "no id"},
        "not a dict",
    ],
}


def test_messages_by_language_version_expiry_and_seen():
    msgs, minimum = update.announcements(DATA, "0.15.0", "zh_CN", "2026-12-05", set())
    assert [m.id for m in msgs] == ["a", "old-only", "bad-link"]
    assert msgs[0].text == "你好" and msgs[0].link == "https://example.com/x"
    assert msgs[2].link is None
    assert minimum == "0.15.1"
    msgs, minimum = update.announcements(DATA, "0.15.1", "ko", "2026-12-05", {"a"})
    assert [m.id for m in msgs] == ["bad-link"] and msgs and minimum is None
    assert update.announcements({}, "0.15.1", "en", "2026-12-05", set()) == ([], None)


def test_english_when_the_language_is_missing():
    msgs, _ = update.announcements(DATA, "0.15.1", "ko", "2026-12-05", set())
    assert msgs[0].text == "Hello"


def test_bounds_and_bad_ids():
    many = {"messages": [{"id": f"m{i}", "text": "x" * 5000} for i in range(10)] + [{"id": "a,b", "text": "hi"}]}
    msgs, _ = update.announcements(many, "0.15.1", "en", "2026-12-05", set())
    assert len(msgs) == 3 and all(len(m.text) == 1000 for m in msgs)
    assert all("," not in m.id for m in msgs)
