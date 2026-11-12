"""The look of the work-tab bar: a plain grey close mark, and tabs that are long at first and shrink as more are added."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox, QTabBar  # noqa: E402

from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.gui.work_tabs import CLOSE_BUTTON_STYLE, TAB_MAX_WIDTH, TAB_MIN_WIDTH, WorkTabBar  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def widths(bar: WorkTabBar) -> list[int]:
    return [bar.bar.tabRect(i).width() for i in range(bar.count())]


def shown(width: int = 1000) -> WorkTabBar:
    bar = WorkTabBar()
    bar.resize(width, 30)
    bar.show()
    return bar


def test_a_lone_tab_is_long_and_tabs_shrink_as_more_are_added(qapp):
    bar = shown(1000)
    bar.add_tab("새탭1")
    first = widths(bar)[0]
    assert first == TAB_MAX_WIDTH
    previous = first
    for n in range(2, 9):
        bar.add_tab(f"새탭{n}")
        current = widths(bar)
        assert len(set(current)) == 1  # all tabs share the room equally
        assert current[0] <= previous
        previous = current[0]
    assert previous < first  # eight tabs are shorter than one
    bar.close()


def test_tabs_share_the_available_room_and_never_get_tiny_or_huge(qapp):
    bar = shown(600)
    for n in range(1, 4):
        bar.add_tab(f"탭 {n}")
    expected = (600 - bar.add_button.sizeHint().width() - 24) // 3
    assert widths(bar) == [expected] * 3 and TAB_MIN_WIDTH <= expected <= TAB_MAX_WIDTH
    for n in range(4, 40):
        bar.add_tab(f"탭 {n}")
    assert min(widths(bar)) >= TAB_MIN_WIDTH - 1  # a floor: the bar scrolls instead of shrinking tabs to nothing
    bar.close()


def test_tabs_follow_the_window_width(qapp):
    bar = shown(1200)
    for n in range(1, 6):
        bar.add_tab(f"탭 {n}")
    wide = widths(bar)[0]
    bar.resize(500, 30)
    qapp.processEvents()
    narrow = widths(bar)[0]
    assert narrow < wide
    bar.resize(1200, 30)
    qapp.processEvents()
    assert widths(bar)[0] == wide
    bar.close()


def test_a_long_name_is_cut_to_fit_its_tab(qapp):
    bar = shown(500)
    for n in range(4):
        bar.add_tab("아주 아주 긴 이름의 천체 사진 작업 폴더 이름 " + str(n))
    assert bar.bar.elideMode().name == "ElideRight" and max(widths(bar)) <= TAB_MAX_WIDTH
    assert bar.names()[0].endswith("0")  # the stored name is whole; only the drawing is cut
    bar.close()


def test_close_marks_are_plain_grey_with_no_hover_or_selection_colour(qapp):
    bar = shown(800)
    bar.add_tab("하나")
    bar.add_tab("둘")
    buttons = [bar.bar.tabButton(i, QTabBar.ButtonPosition.RightSide) for i in range(2)]
    assert all(b is not None and b.text() == "×" and b.isVisible() for b in buttons)
    assert not bar.bar.tabsClosable()  # not the style's own close button, which is coloured when hovered or selected
    assert "#9a9a9a" in CLOSE_BUTTON_STYLE
    for state in ("QToolButton {", "QToolButton:hover, QToolButton:pressed {"):
        rule = CLOSE_BUTTON_STYLE.split(state)[1].split("}")[0]
        assert "color: #9a9a9a" in rule and "background: transparent" in rule and "red" not in rule.lower()
    assert all(b.styleSheet() == CLOSE_BUTTON_STYLE for b in buttons)
    bar.close()


def test_a_lone_tab_has_no_close_mark_and_marks_return_with_a_second_tab(qapp):
    bar = shown(800)
    bar.add_tab("하나")
    assert not bar.bar.tabButton(0, QTabBar.ButtonPosition.RightSide).isVisible()
    bar.add_tab("둘")
    assert all(bar.bar.tabButton(i, QTabBar.ButtonPosition.RightSide).isVisible() for i in range(2))
    bar.remove_tab(1)
    assert not bar.bar.tabButton(0, QTabBar.ButtonPosition.RightSide).isVisible()
    bar.close()


def test_clicking_a_close_mark_closes_that_tab_even_after_tabs_were_moved(qapp):
    bar = shown(800)
    for name in ("가", "나", "다"):
        bar.add_tab(name)
    requested = []
    bar.closeRequested.connect(requested.append)
    bar.bar.moveTab(0, 2)  # the order is now 나, 다, 가
    assert bar.names() == ["나", "다", "가"]
    bar.bar.tabButton(2, QTabBar.ButtonPosition.RightSide).click()  # the mark of "가"
    bar.bar.tabButton(0, QTabBar.ButtonPosition.RightSide).click()  # the mark of "나"
    assert requested == [2, 0]
    bar.close()


def test_the_window_closes_a_tab_from_its_mark(qapp, monkeypatch):
    window = ViewerWindow()
    window.show()
    window.new_tab()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    window.work_bar.bar.tabButton(0, QTabBar.ButtonPosition.RightSide).click()
    assert window.tab_names() == ["새탭2"] and window.work_bar.count() == 1
    assert not window.work_bar.bar.tabButton(0, QTabBar.ButtonPosition.RightSide).isVisible()
    window.close()
