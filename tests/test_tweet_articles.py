import io
from contextlib import redirect_stdout
from unittest import TestCase
from unittest.mock import MagicMock, patch

import main
import summaries


def _connection(fetchone, fetchall=()):
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchone.side_effect = list(fetchone)
    cursor.fetchall.side_effect = list(fetchall)
    conn.cursor.return_value = cursor
    return conn, cursor


class TweetArticlesTest(TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.redirect = redirect_stdout(self.output)
        self.redirect.__enter__()

    def tearDown(self):
        self.redirect.__exit__(None, None, None)

    def test_ruta_registrada_y_pasa_limite(self):
        client = main.app.test_client()
        with patch("main.summarize_tweet_articles", return_value={"ok": True}) as summarize:
            response = client.post("/summaries/tweet_articles", json={"tweetid": "123"})
        self.assertEqual(response.status_code, 200)
        summarize.assert_called_once_with(tweetid="123", max_seconds=45)

    def test_codigos_de_error_de_la_ruta(self):
        client = main.app.test_client()
        for error, status in (("TWEET_NOT_FOUND", 404), ("BUSY", 409), ("GEMINI_QUOTA", 429)):
            with patch("main.summarize_tweet_articles", return_value={"ok": False, "error": error}):
                self.assertEqual(client.post("/summaries/tweet_articles", json={"tweetid": 1}).status_code, status)

    def test_tweetid_invalido(self):
        for value in (None, "abc", 0, -1, "1" * 25):
            with self.assertRaises(ValueError):
                summaries.summarize_tweet_articles(value, max_seconds=45)

    @patch("summaries._model", return_value="gemini-test")
    def test_tweet_inexistente(self, _model):
        conn, _ = _connection([(1,), None])
        with patch("summaries.get_db_connection", return_value=conn):
            result = summaries.summarize_tweet_articles("55", max_seconds=45)
        self.assertEqual((result["ok"], result["error"]), (False, "TWEET_NOT_FOUND"))

    @patch("summaries._model", return_value="gemini-test")
    def test_otro_proceso_en_curso(self, _model):
        conn, _ = _connection([(0,)])
        with patch("summaries.get_db_connection", return_value=conn):
            result = summaries.summarize_tweet_articles(55, max_seconds=45)
        self.assertEqual(result["error"], "BUSY")

    @patch("summaries._model", return_value="gemini-test")
    def test_registra_descarga_y_resume_solo_los_articulos_del_tweet(self, _model):
        conn, _ = _connection([(1,), ('[{"url":"https://t.co/x","expanded_url":"https://diario.bo/n"}]',)],
                              [[(9,), (7,)]])
        with patch("summaries.get_db_connection", return_value=conn), \
                patch("summaries._register_links") as register, \
                patch("summaries._scrape_tweet_articles") as scrape, \
                patch("summaries._summarize_batch") as batch:
            result = summaries.summarize_tweet_articles(55, max_seconds=45)
        self.assertTrue(result["ok"])
        self.assertEqual(result["articles"], 2)
        register.assert_called_once()
        self.assertEqual(register.call_args.args[1], 55)
        scrape.assert_called_once()
        args = batch.call_args.args
        self.assertEqual((args[5], args[7], args[9]), (2, 2, [9, 7]))
