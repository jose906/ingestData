from unittest import TestCase
from unittest.mock import MagicMock, patch

from flask import jsonify

import main


def _conn():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchone.return_value = {"acquired": 1}
    conn.cursor.return_value = cursor
    return conn


class IngestPagesTest(TestCase):
    def setUp(self):
        self.client = main.app.test_client()

    def run_ingest(self, pages, results):
        calls = iter(results)

        def fake(_conn, _cur, allow_reset=True):
            body, status = next(calls)
            fake.resets.append(allow_reset)
            return jsonify(body), status
        fake.resets = []
        with patch.dict("os.environ", {"INGEST_PAGES_PER_RUN": str(pages), "INGEST_JOB_TOKEN": ""}), \
                patch("main.get_db_connection", return_value=_conn()), \
                patch("main.ingest_next_user", side_effect=fake), patch("main.time.sleep"):
            response = self.client.get("/ingest")
        return response, fake.resets

    def test_por_defecto_una_pagina_y_misma_respuesta(self):
        response, resets = self.run_ingest(1, [({"ok": True, "user": "a", "tweets_guardados": 3}, 200)])
        self.assertEqual(response.get_json(), {"ok": True, "user": "a", "tweets_guardados": 3})
        self.assertEqual(resets, [True])

    def test_varias_paginas_suman_y_solo_la_primera_reinicia(self):
        response, resets = self.run_ingest(3, [
            ({"ok": True, "user": "a", "tweets_guardados": 3}, 200),
            ({"ok": True, "user": "b", "tweets_guardados": 2}, 200),
            ({"ok": True, "user": "c", "tweets_guardados": 1}, 200),
        ])
        body = response.get_json()
        self.assertEqual((body["pages"], body["tweets_guardados"]), (3, 6))
        self.assertEqual(resets, [True, False, False])

    def test_se_detiene_con_rate_limit_o_sin_usuarios(self):
        response, _ = self.run_ingest(5, [
            ({"ok": True, "user": "a", "tweets_guardados": 1}, 200),
            ({"ok": False, "user": "b", "rate_limit": True}, 429),
        ])
        self.assertEqual((response.status_code, response.get_json()["pages"]), (429, 2))
        response, _ = self.run_ingest(5, [
            ({"ok": True, "user": "a", "tweets_guardados": 1}, 200),
            ({"ok": True, "message": "No hay usuarios para procesar"}, 200),
        ])
        self.assertEqual(response.get_json()["pages"], 2)

    def test_tope_de_cinco_paginas(self):
        results = [({"ok": True, "user": str(i), "tweets_guardados": 1}, 200) for i in range(5)]
        response, _ = self.run_ingest(50, results)
        self.assertEqual(response.get_json()["pages"], 5)
