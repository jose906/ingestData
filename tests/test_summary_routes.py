from unittest import TestCase
from unittest.mock import patch

from flask import Flask

import summary_routes


class SummaryRoutesTest(TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(summary_routes.summary_routes)
        self.client = app.test_client()

    def test_limite_http_ampliado(self):
        self.assertEqual(summary_routes.SUMMARY_HTTP_MAX_SECONDS, 45)

    @patch("summary_routes.generate_general_summary")
    def test_general_pasa_parametros_y_limite(self, generate):
        generate.return_value = {"ok": True, "id": 1}
        response = self.client.post("/summaries/general", json={"start_date": "2026-11-26", "end_date": "2026-11-27"})
        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(start_date="2026-11-26", end_date="2026-11-27", max_seconds=45)

    @patch("summary_routes.generate_general_summary")
    def test_codigos_de_error(self, generate):
        expected = {
            "BUSY": 409, "TOPIC_NOT_FOUND": 404, "NO_SOURCES": 422, "GEMINI_QUOTA": 429,
            "GEMINI_BILLING": 503, "GEMINI_CONFIGURATION": 503, "EXECUTION_LIMIT": 503, "GEMINI_TEMPORARY": 502,
        }
        for error, status in expected.items():
            with self.subTest(error=error):
                generate.return_value = {"ok": False, "error": error}
                response = self.client.post("/summaries/general", json={"start_date": "2026-11-26", "end_date": "2026-11-27"})
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.get_json()["error"], error)

    def test_parametros_faltantes_responden_400(self):
        response = self.client.post("/summaries/category", json={"category": "politica"})
        self.assertEqual(response.status_code, 400)

    @patch("summary_routes.generate_topic_summary", side_effect=RuntimeError("Falta DB"))
    def test_error_inesperado_responde_500_json(self, _generate):
        response = self.client.post("/summaries/topic", json={"topic_id": 1})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"ok": False, "error": "SUMMARY_ERROR"})

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""})
    @patch("summaries.get_db_connection")
    def test_sin_gemini_api_key_es_error_de_configuracion(self, _conn):
        import crearTopic
        with self.assertRaises(RuntimeError):
            crearTopic.get_gemini_client(None)
