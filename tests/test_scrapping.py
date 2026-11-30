import gzip
import time
import zlib
from unittest import TestCase
from unittest.mock import patch

import scrapping

PARAGRAPH = ("La Asamblea Legislativa aprobó este martes el proyecto de ley de presupuesto general "
             "con cambios en la asignación de recursos para salud, educación y gobiernos municipales del país. ")
ARTICLE_HTML = f"""<html lang="es"><head><title>Ley aprobada</title></head><body><article><h1>Ley aprobada</h1>
<p>{PARAGRAPH * 2}</p><p>{PARAGRAPH}</p></article></body></html>"""


class FakeResponse:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code = status
        self.headers = headers or {}
        self._chunks = [body] if body else []
        self.raw = None

    def iter_content(self, chunk_size):
        return iter(self._chunks)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ScrapingTest(TestCase):
    def setUp(self):
        scrapping.ROBOTS_CACHE.clear()
        scrapping.LAST_REQUEST.clear()

    def run_scrape(self, pages, url="https://diario.bo/nota/1"):
        requested = []

        def fake_open(_session, target, _timeout, _deadline):
            requested.append(target)
            return pages[target]() if callable(pages[target]) else pages[target]

        with patch("scrapping._open_url", side_effect=fake_open), patch("scrapping.time.sleep"):
            with scrapping._download_session(time.monotonic() + 30, 5) as download:
                return scrapping.scrape_article(url, download=download), requested

    def html(self, text, **headers):
        return FakeResponse(200, text.encode(), {"Content-Type": "text/html; charset=utf-8", **headers})

    def test_robots_en_html_se_trata_como_sin_reglas(self):
        result, _ = self.run_scrape({
            "https://diario.bo/robots.txt": self.html("<html>no existe</html>"),
            "https://diario.bo/nota/1": self.html(ARTICLE_HTML),
        })
        self.assertTrue(result["ok"], result["error"])

    def test_robots_403_permite_segun_rfc(self):
        result, _ = self.run_scrape({
            "https://diario.bo/robots.txt": FakeResponse(403),
            "https://diario.bo/nota/1": self.html(ARTICLE_HTML),
        })
        self.assertTrue(result["ok"], result["error"])

    def test_robots_que_prohibe_sigue_bloqueando(self):
        result, _ = self.run_scrape({
            "https://diario.bo/robots.txt": FakeResponse(200, b"User-agent: *\nDisallow: /", {"Content-Type": "text/plain"}),
        })
        self.assertEqual((result["error"], result["scraping_status"]), ("ROBOTS_DISALLOWED", "SKIPPED"))

    def test_robots_se_cachea_entre_ejecuciones(self):
        pages = {
            "https://diario.bo/robots.txt": FakeResponse(404),
            "https://diario.bo/nota/1": lambda: self.html(ARTICLE_HTML),
        }
        self.run_scrape(pages)
        _, requested = self.run_scrape(pages)
        self.assertEqual(requested, ["https://diario.bo/nota/1"])

    def test_gzip_se_descomprime(self):
        result, _ = self.run_scrape({
            "https://diario.bo/robots.txt": FakeResponse(404),
            "https://diario.bo/nota/1": FakeResponse(200, gzip.compress(ARTICLE_HTML.encode()),
                                                     {"Content-Type": "text/html", "Content-Encoding": "gzip"}),
        })
        self.assertTrue(result["ok"], result["error"])

    def test_descompresion_respeta_el_limite(self):
        bomb = zlib.compress(b"a" * 10_000)
        with self.assertRaises(ValueError) as error:
            scrapping._decompress(bomb, 1_000, 200)
        self.assertEqual(error.exception.args[0], "RESPONSE_TOO_LARGE")
        self.assertEqual(scrapping._decompress(zlib.compress(b"hola"), 1_000, 200), b"hola")

    def test_brotli_sigue_sin_soporte(self):
        result, _ = self.run_scrape({
            "https://diario.bo/robots.txt": FakeResponse(404),
            "https://diario.bo/nota/1": FakeResponse(200, b"x", {"Content-Type": "text/html", "Content-Encoding": "br"}),
        })
        self.assertEqual(result["error"], "UNSUPPORTED_ENCODING")

    def test_paywall_oculto_no_bloquea_y_visible_si(self):
        hidden = ARTICLE_HTML.replace("<article>", '<div class="paywall" style="display: none">Suscríbete</div><article>')
        self.assertEqual(scrapping._extract_article(hidden, "https://diario.bo/nota/1")["title"], "Ley aprobada")
        visible = ARTICLE_HTML.replace("<article>", '<div class="paywall">Suscríbete</div><article>')
        with self.assertRaises(PermissionError):
            scrapping._extract_article(visible, "https://diario.bo/nota/1")

    def test_usa_la_version_amp_si_la_pagina_no_tiene_texto(self):
        shell = ('<html><head><title>Ley</title><link rel="amphtml" href="https://amp.diario.bo/nota/1">'
                 '</head><body><h1>Ley</h1><div id="app"></div></body></html>')
        result, requested = self.run_scrape({
            "https://diario.bo/robots.txt": FakeResponse(404),
            "https://diario.bo/nota/1": self.html(shell),
            "https://amp.diario.bo/robots.txt": FakeResponse(404),
            "https://amp.diario.bo/nota/1": self.html(ARTICLE_HTML),
        })
        self.assertTrue(result["ok"], result["error"])
        self.assertIn("https://amp.diario.bo/nota/1", requested)
        self.assertEqual(result["final_url"], "https://diario.bo/nota/1")

    def test_amp_de_otro_sitio_se_ignora(self):
        shell = '<html><head><link rel="amphtml" href="https://otro.com/amp"></head><body><h1>Ley</h1></body></html>'
        self.assertIsNone(scrapping._amp_url(shell, "https://diario.bo/nota/1"))

    def test_crawl_delay_largo_no_consume_intento(self):
        robots = FakeResponse(200, b"User-agent: *\nCrawl-delay: 120", {"Content-Type": "text/plain"})
        result, _ = self.run_scrape({"https://diario.bo/robots.txt": robots})
        self.assertEqual(result["error"], "ROBOTS_DELAY_EXCEEDS_BUDGET")
        self.assertTrue(result["retryable"])
