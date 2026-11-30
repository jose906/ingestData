import io
from contextlib import redirect_stdout
from unittest import TestCase
from unittest.mock import patch

import main

BODY = {"start_date": "2026-11-26", "end_date": "2026-11-27"}


class SummaryRoutesTest(TestCase):
    def setUp(self):
        self.client = main.app.test_client()
        self.output = io.StringIO()
        self.redirect = redirect_stdout(self.output)
        self.redirect.__enter__()

    def tearDown(self):
        self.redirect.__exit__(None, None, None)

    def test_rutas_registradas_en_main(self):
        rules = {(rule.rule, method) for rule in main.app.url_map.iter_rules() for method in rule.methods}
        for rule in ("/summaries/general", "/summaries/category", "/summaries/topic", "/summaries/custom"):
            self.assertIn((rule, "POST"), rules)
        self.assertIn(("/summaries/articles", "GET"), rules)

    def test_limite_http(self):
        self.assertEqual(main.SUMMARY_HTTP_MAX_SECONDS, 45)

    @patch("main.generate_general_summary")
    def test_general_pasa_parametros_y_limite(self, generate):
        generate.return_value = {"ok": True, "id": 1}
        generate.__name__ = "generate_general_summary"
        response = self.client.post("/summaries/general", json=BODY)
        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(start_date="2026-11-26", end_date="2026-11-27", max_seconds=45)
        log = self.output.getvalue()
        self.assertIn("[summaries][main] POST /summaries/general datos=", log)
        self.assertIn("http=200", log)

    @patch("main.generate_general_summary")
    def test_codigos_de_error(self, generate):
        generate.__name__ = "generate_general_summary"
        expected = {
            "BUSY": 409, "TOPIC_NOT_FOUND": 404, "NO_SOURCES": 422, "GEMINI_QUOTA": 429,
            "GEMINI_BILLING": 503, "GEMINI_CONFIGURATION": 503, "EXECUTION_LIMIT": 503,
            "GEMINI_TEMPORARY": 502, "GEMINI_REJECTED": 502,
        }
        for error, status in expected.items():
            with self.subTest(error=error):
                generate.return_value = {"ok": False, "error": error}
                response = self.client.post("/summaries/general", json=BODY)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.get_json()["error"], error)

    def test_parametros_faltantes_responden_400(self):
        # La validación la hacen las funciones de summaries.py antes de tocar MySQL.
        cases = {
            "/summaries/category": {"category": "politica"},
            "/summaries/general": {},
            "/summaries/topic": {},
            "/summaries/custom": {},
        }
        for path, body in cases.items():
            with self.subTest(path=path):
                response = self.client.post(path, json=body)
                self.assertEqual(response.status_code, 400)
                self.assertFalse(response.get_json()["ok"])

    def test_sin_cuerpo_json_responde_400(self):
        self.assertEqual(self.client.post("/summaries/general", data="x").status_code, 400)

    @patch("main.generate_pending_article_summaries")
    def test_articles_lee_limit_de_la_url(self, generate):
        generate.return_value = {"ok": True}
        self.assertEqual(self.client.get("/summaries/articles?limit=5").status_code, 200)
        generate.assert_called_once_with(limit=5, max_seconds=45)
        generate.reset_mock()
        self.client.get("/summaries/articles")
        generate.assert_called_once_with(limit=10, max_seconds=45)

    @patch("main.generate_topic_summary", return_value={"ok": True})
    @patch("main.generate_category_summary", return_value={"ok": True})
    @patch("main.generate_custom_summary", return_value={"ok": True})
    def test_cada_ruta_pasa_sus_parametros(self, custom, category, topic):
        self.client.post("/summaries/topic", json={"topic_id": 3, "start_date": "2026-11-26"})
        topic.assert_called_once_with(topic_id=3, start_date="2026-11-26", end_date=None, max_seconds=45)
        self.client.post("/summaries/category", json={"category": "politica", **BODY})
        category.assert_called_once_with(category="politica", **BODY, max_seconds=45)
        self.client.post("/summaries/custom", json={"filters": {"categories": ["politica"]}})
        custom.assert_called_once_with(filters={"categories": ["politica"]}, max_seconds=45)

    @patch("main.generate_topic_summary", side_effect=RuntimeError("Falta DB"))
    def test_error_inesperado_responde_500_json(self, generate):
        generate.__name__ = "generate_topic_summary"
        response = self.client.post("/summaries/topic", json={"topic_id": 1})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"ok": False, "error": "SUMMARY_ERROR"})
        self.assertIn("tipo=RuntimeError msg=Falta DB", self.output.getvalue())

    def test_resumenes_no_exigen_token_de_jobs(self):
        rutas = (("post", "/summaries/general", "main.generate_general_summary"),
                 ("post", "/summaries/tweet_articles", "main.summarize_tweet_articles"),
                 ("get", "/summaries/articles", "main.generate_pending_article_summaries"))
        for method, ruta, target in rutas:
            with self.subTest(ruta=ruta), patch.dict("os.environ", {"INGEST_JOB_TOKEN": "secreto"}), \
                    patch(target, return_value={"ok": True}):
                kwargs = {"json": BODY} if method == "post" else {}
                self.assertEqual(getattr(self.client, method)(ruta, **kwargs).status_code, 200)
