import io
from contextlib import redirect_stdout
from datetime import timedelta
from unittest import TestCase
from unittest.mock import MagicMock, patch

from google.genai.errors import APIError

import summaries as s


def _api_error(code, message, status):
    return APIError(code, {"error": {"code": code, "message": message, "status": status}})


class ProviderErrorTest(TestCase):
    def test_rechazo_400_programa_reintento_y_registra_mensaje(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code, retry_at, stop = s._provider_error(
                _api_error(400, "Invalid value at 'thinking_config'", "INVALID_ARGUMENT"), 1)
        self.assertEqual(code, "GEMINI_REJECTED")
        self.assertIsNotNone(retry_at)
        self.assertFalse(stop)
        log = output.getvalue()
        self.assertIn("gemini_error=GEMINI_REJECTED", log)
        self.assertIn("http=400", log)
        self.assertIn("Invalid value at 'thinking_config'", log)

    def test_ultimo_intento_no_programa_reintento(self):
        with redirect_stdout(io.StringIO()):
            _, retry_at, _ = s._provider_error(_api_error(400, "bad", "INVALID_ARGUMENT"), s.MAX_ATTEMPTS)
        self.assertIsNone(retry_at)

    def test_clasificacion_sin_cambios(self):
        cases = {
            (429, "quota exceeded", "RESOURCE_EXHAUSTED"): "GEMINI_QUOTA",
            (403, "API key not valid", "PERMISSION_DENIED"): "GEMINI_CONFIGURATION",
            (503, "overloaded", "UNAVAILABLE"): "GEMINI_TEMPORARY",
        }
        for args, expected in cases.items():
            with self.subTest(expected=expected), redirect_stdout(io.StringIO()):
                self.assertEqual(s._provider_error(_api_error(*args), 1)[0], expected)


class FailedSummaryRetryTest(TestCase):
    """_generate_summary con una fila FAILED de la misma input_hash."""

    def run_with_row(self, row_changes):
        source = {"data": {"id": "article:1"}, "ref": {"id": "article:1", "kind": "article"}}
        payload = {"filters": {}, "sources": [source["data"]]}
        input_hash = s._hash({"model": s.DEFAULT_MODEL, "prompt_version": s.SUMMARY_VERSION, "payload": payload})
        row = {
            "id": 7, "status": "FAILED", "input_hash": input_hash, "prompt_version": s.SUMMARY_VERSION,
            "attempts": 1, "next_retry_at": None, "error_message": "GEMINI_REJECTED",
            "processing_started_at": s._utc_now() - timedelta(hours=2), **row_changes,
        }
        cursor = MagicMock()
        cursor.fetchone.return_value = row
        conn = MagicMock()
        conn.cursor.return_value = cursor
        with patch.dict("os.environ", {"GEMINI_SUMMARY_MODEL": s.DEFAULT_MODEL}), \
                patch.object(s, "get_db_connection", return_value=conn), \
                patch.object(s, "_get_lock", return_value=True), \
                patch.object(s, "_prepare_summary", return_value=(3, [source], payload, {})), \
                patch.object(s, "get_gemini_client", side_effect=RuntimeError("sin clave")) as client, \
                redirect_stdout(io.StringIO()):
            result = s._generate_summary("GENERAL", {"start_date": "2026-11-26", "end_date": "2026-11-27"}, 30)
        return result, client

    def test_fallo_sin_reintento_antiguo_vuelve_a_intentar(self):
        # Antes: GEMINI_REJECTED con next_retry_at NULL quedaba bloqueado para siempre.
        result, client = self.run_with_row({})
        client.assert_called_once()
        self.assertEqual(result["error"], "GEMINI_CONFIGURATION")

    def test_intentos_agotados_antiguos_vuelven_a_intentar(self):
        result, client = self.run_with_row({"attempts": s.MAX_ATTEMPTS})
        client.assert_called_once()

    def test_fallo_reciente_respeta_el_enfriamiento(self):
        result, client = self.run_with_row({"processing_started_at": s._utc_now() - timedelta(minutes=5)})
        client.assert_not_called()
        self.assertEqual(result["error"], "GEMINI_REJECTED")
        self.assertIsNotNone(result["next_retry_at"])

    def test_reintento_programado_futuro_se_respeta(self):
        result, client = self.run_with_row({"next_retry_at": s._utc_now() + timedelta(minutes=10)})
        client.assert_not_called()

    def test_reintento_programado_vencido_vuelve_a_intentar(self):
        result, client = self.run_with_row({"next_retry_at": s._utc_now() - timedelta(minutes=1)})
        client.assert_called_once()
