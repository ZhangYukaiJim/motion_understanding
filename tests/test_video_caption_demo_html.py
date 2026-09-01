from __future__ import annotations

import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = (
    REPO_ROOT / ".tmp/video_caption_demo_phase1/results_siglip_v2/index.html",
    REPO_ROOT / ".tmp/video_caption_demo_middle6_5fps/results_siglip_v2/index.html",
)
EXPECTED_CONDITIONS = {
    "native",
    "native_masked",
    "native_mesh_overlay",
    "native_static_mesh_overlay",
    "dynamic",
    "static",
}


class DemoHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.html_lang: str | None = None
        self.condition_inputs: list[str] = []
        self.article_conditions: list[str] = []
        self.video_sync_groups: list[str] = []
        self.image_alts: list[str] = []
        self.local_targets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "html":
            self.html_lang = attributes.get("lang")
        if tag == "input" and attributes.get("name") == "visible-condition":
            self.condition_inputs.append(str(attributes.get("value")))
        if tag == "article" and "data-condition" in attributes:
            self.article_conditions.append(str(attributes["data-condition"]))
        if tag == "video":
            self.video_sync_groups.append(str(attributes.get("data-sync-group")))
            assert attributes.get("aria-label")
        if tag == "img":
            self.image_alts.append(str(attributes.get("alt")))
        for attribute in ("src", "href"):
            if attributes.get(attribute):
                self.local_targets.append(str(attributes[attribute]))


def test_video_caption_reports_have_selectable_accessible_conditions() -> None:
    for report in REPORTS:
        html = report.read_text(encoding="utf-8")
        parser = DemoHTMLParser()
        parser.feed(html)

        assert parser.html_lang == "en"
        assert set(parser.condition_inputs) == EXPECTED_CONDITIONS
        assert len(parser.condition_inputs) == 6
        assert Counter(parser.article_conditions) == Counter({condition: 3 for condition in EXPECTED_CONDITIONS})
        assert len(parser.video_sync_groups) == 21
        assert all(group != "None" and group.endswith("-inputs") for group in parser.video_sync_groups)
        assert len(set(parser.video_sync_groups)) == 3
        assert len(parser.image_alts) == 3
        assert all(alt and alt != "None" for alt in parser.image_alts)
        assert "aria-live=\"polite\"" in html
        assert "article.hidden = !shouldShow" in html
        assert "input.disabled = input.checked && selected.size === 1" in html
        assert "video-caption-demo:visible-conditions:v2" in html
        assert "window.localStorage" in html
        assert "@media(max-width:640px)" in html
        assert "position:sticky" not in html


def test_video_caption_report_links_are_portable_and_complete() -> None:
    for report in REPORTS:
        html = report.read_text(encoding="utf-8")
        parser = DemoHTMLParser()
        parser.feed(html)

        assert len(set(parser.local_targets)) == 45
        assert not re.search(r'\b(?:src|href)="(?:/|file:|https?:)', html)
        for target in parser.local_targets:
            linked_path = (report.parent / target).resolve()
            assert linked_path.is_relative_to(report.parent.resolve())
            assert linked_path.is_file(), linked_path
