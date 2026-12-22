"""Unit tests for the local Search Test Portal (`tools/local_portal.py`)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playbook_search.config import Settings
from tools.local_portal import (
    STATIC_ALLOWLIST,
    UI_DIR,
    LocalDocumentStore,
    create_portal_server,
    load_golden_samples,
    load_portal_profiles,
    parse_custom_ids,
    render_safe_document_html,
)


class LocalPortalTests(unittest.TestCase):
    def test_load_portal_profiles_resolves_server_side_acl_counts(self) -> None:
        profiles = load_portal_profiles()
        self.assertEqual(len(profiles["pb_msft_01"].allow_document_ids), 130)
        self.assertEqual(len(profiles["pb_21v_01"].allow_document_ids), 130)
        self.assertEqual(len(profiles["pb_partner_nce_01"].allow_document_ids), 102)
        self.assertEqual(len(profiles["pb_partner_ospa_01"].allow_document_ids), 104)
        self.assertEqual(len(profiles["pb_partner_both_01"].allow_document_ids), 130)
        self.assertEqual(profiles["empty"].allow_document_ids, ())
        self.assertTrue(profiles["custom"].is_custom)

        # Public dicts must not expose full allow_document_ids arrays.
        pub = profiles["pb_partner_nce_01"].to_public_dict()
        self.assertEqual(pub["allowCount"], 102)
        self.assertNotIn("allow_document_ids", pub)

    def test_parse_custom_ids_valid_and_invalid(self) -> None:
        self.assertEqual(parse_custom_ids("47, 25，42 99; 47"), [25, 42, 47, 99])
        self.assertEqual(parse_custom_ids([99, 25, 25]), [25, 99])
        self.assertEqual(parse_custom_ids(""), [])
        self.assertEqual(parse_custom_ids(None), [])

        for bad in ("0", "-1", "abc", [0], [True], 123):
            with self.assertRaises(ValueError):
                parse_custom_ids(bad)

    def test_render_safe_document_html_strips_xss_and_formats_links(self) -> None:
        raw = (
            "# 标题\n\n"
            "<script>alert(1)</script>"
            "<img src=\"images\\shot_1.png\" alt=\"截图1\" onerror=\"alert(2)\" />\n\n"
            "[外部链接](https://learn.microsoft.com/zh-cn/)\n"
            "<a href=\"javascript:alert(3)\">恶意HTML链接</a>\n"
            "[本地附件]($learnfiles\\manual.pdf$)\n"
        )
        rendered = render_safe_document_html(raw)
        self.assertNotIn("<script", rendered)
        self.assertNotIn("onerror", rendered)
        self.assertNotIn("javascript:", rendered)
        self.assertIn("[图片附件：截图1]", rendered)
        self.assertIn('target="_blank"', rendered)
        self.assertIn('rel="noopener noreferrer"', rendered)
        self.assertIn("doc-local-ref", rendered)

    def test_production_guard_refuses_to_start(self) -> None:
        base = Settings.from_env(env={"APP_ENV": "production"})
        prod_settings = replace(base, app_env="production")
        with self.assertRaises(RuntimeError):
            create_portal_server(settings=prod_settings)

    def test_local_document_store_and_golden_samples(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pb-portal-store-") as tmp:
            mirror_dir = Path(tmp) / "doc-mirror"
            docs_dir = mirror_dir / "docs"
            docs_dir.mkdir(parents=True)
            (docs_dir / "47.json").write_text(
                json.dumps(
                    {
                        "id": 47,
                        "title": "设置RI的续订",
                        "title_en": "Set Up RI Renewal",
                        "slug": "set-up-ri-renewal",
                        "status": 1,
                        "business_category": 0,
                        "content": "续订说明正文",
                        "content_en": "Renewal instructions",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            store = LocalDocumentStore(mirror_dir)
            doc47 = store.get_document(47)
            self.assertIsNotNone(doc47)
            assert doc47 is not None
            self.assertEqual(doc47["id"], 47)
            self.assertIn("续订", doc47["title"])
            self.assertIsNone(store.get_document(9999))

        samples = load_golden_samples()
        self.assertGreaterEqual(len(samples), 30)

    def test_static_ui_assets_present_and_no_hardcoded_api_key(self) -> None:
        for filename in set(STATIC_ALLOWLIST.values()):
            path = UI_DIR / filename
            self.assertTrue(path.exists(), f"Missing UI file: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertGreater(len(content), 100)
            self.assertNotIn("dev-local-playbook-search-key", content)


if __name__ == "__main__":
    unittest.main()
