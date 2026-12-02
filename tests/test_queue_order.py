import os

import pytest

gui = pytest.importorskip("kukkiri.gui")


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.mp4").write_bytes(b"")
    w.add_files([str(tmp_path / f"{n}.mp4") for n in ("a", "b", "c")])
    yield w
    w.close()
    app.processEvents()


def names(w):
    return [j.src.stem for j in w.jobs], [w.table.item(r, 0).text()[0] for r in range(w.table.rowCount())]


def test_a_video_moves_up_and_down_the_queue(win):
    win.table.selectRow(2)
    win._move_selected(-1)
    assert names(win) == (["a", "c", "b"], ["a", "c", "b"])
    win._move_selected(-1)
    win._move_selected(-1)
    assert names(win) == (["c", "a", "b"], ["c", "a", "b"])
    win._move_selected(1)
    assert names(win) == (["a", "c", "b"], ["a", "c", "b"])
    assert {i.row() for i in win.table.selectedIndexes()} == {1}


def test_the_video_being_restored_keeps_its_place_in_the_bookkeeping(win):
    win.current = 0
    win.table.cellWidget(0, gui._PROGRESS).setValue(400)
    win.table.selectRow(0)
    win._move_selected(1)
    assert win.current == 1 and win.jobs[1].src.stem == "a"
    assert win.table.cellWidget(1, gui._PROGRESS).value() == 400 and win.table.cellWidget(0, gui._PROGRESS).value() <= 0
