from kukkiri import update


def test_note_appends_hides_home_and_trims(tmp_path, monkeypatch):
    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(update, "LOG_BYTES", 400)
    home = str(update.Path.home())
    update.note(f"update to 9.9.9 failed: cannot write {home}/x")
    text = (tmp_path / update.LOG).read_text()
    assert "failed: cannot write ~/x" in text and home not in text
    for i in range(40):
        update.note(f"line {i}")
    text = (tmp_path / update.LOG).read_text()
    assert "line 39" in text and len(text.encode()) < 400 + 100


def test_note_never_raises(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(blocker / "logs"))
    update.note("anything")


def test_note_hides_a_windows_home_in_an_oserror(tmp_path, monkeypatch):
    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(update.Path, "home", classmethod(lambda cls: "C:\\Users\\Alice"))
    err = PermissionError(13, "Permission denied", "C:\\Users\\Alice\\AppData\\Local\\Temp\\kukkiri.whl")
    update.note(f"update to 9.9.9 failed: {err}")
    text = (tmp_path / update.LOG).read_text()
    assert "Alice" not in text and "~" in text
