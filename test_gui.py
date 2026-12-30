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
