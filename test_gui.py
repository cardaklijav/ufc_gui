"""
Tests for gui.py. They need tkinter and a display, and are skipped without them
(on a Linux machine without a display: xvfb-run pytest).
"""
import pytest

tk = pytest.importorskip("tkinter")


@pytest.fixture(scope="module")
def gui():
    try:
        import gui as module
    except tk.TclError as e:
        pytest.skip(f"No display available: {e}")
    module.app.update()
    yield module
    module.app.destroy()


def test_weight_class_can_only_be_picked_from_the_list(gui):
    assert gui.combo_weight.cget("state") == "readonly"
    gui.update_weight_class("Jon Jones")  # must still work from code
    assert gui.combo_weight.get() == gui.predictor.get_fighter("Jon Jones")["weight_class"]


@pytest.mark.parametrize("name1, name2", [
    ("Not A Fighter", "Alexander Volkanovski"),
    ("Jon Jones", "Jon Jones"),
])
def test_invalid_selection_clears_the_previous_result(gui, name1, name2):
    gui.entry1.set("Jon Jones")
    gui.entry2.set("Alexander Volkanovski")
    gui.on_predict()
    labels = (gui.warning_label, gui.bar1_label, gui.bar2_label, gui.reasons_label)
    assert all(label.cget("text") for label in labels)

    gui.entry1.set(name1)
    gui.entry2.set(name2)
    gui.on_predict()
    assert gui.result_title.cget("text").startswith("Pick ")
    assert not any(label.cget("text") for label in labels)
    assert gui.bar1.get() == gui.bar2.get() == 0


def test_enter_picks_the_first_visible_suggestion(gui):
    gui.entry1.set("volkanovsk")
    gui.entry1._select_first(None)
    assert gui.entry1.get() == "Alexander Volkanovski"


@pytest.mark.parametrize("text", ["jonqqq", ""])
def test_enter_without_matches_keeps_the_typed_text(gui, text):
    gui.entry1.set("jon")  # fills the suggestion list
    gui.entry1.set(text)   # no match, the list is hidden
    gui.entry1._select_first(None)
    assert gui.entry1.get() == text
