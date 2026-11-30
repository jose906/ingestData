import io
from contextlib import nullcontext, redirect_stdout
from unittest import TestCase
from unittest.mock import MagicMock, patch

import summaries as s

SOURCES = [
    {"ref": {"id": "article:1", "kind": "article", "article_id": 1, "medium": "Diario A"}},
    {"ref": {"id": "article:2", "kind": "article", "article_id": 2, "medium": "Diario B"}},
    {"ref": {"id": "tweet:3", "kind": "tweet", "medium": "Diario A"}},
]
CATEGORIES = ["Politica", "Economia"]


def _base(**changes):
    data = {
        "title": "Panorama político",
        "summary": "Texto secreto del resumen que no debe aparecer en el log.",
        "summary_source_ids": ["article:1"],
        "key_points": [{"text": "Punto válido.", "source_ids": ["article:1"]}],
        "main_narratives": [],
        "timeline": [],
    }
    data.update(changes)
    return data


class ValidateSummaryTest(TestCase):
    def validate(self, data, summary_type="CATEGORY"):
        output = io.StringIO()
        with redirect_stdout(output):
            try:
                result = s._validate_summary(data, SOURCES, CATEGORIES, summary_type)
            except ValueError as error:
                result = error
        return result, output.getvalue()

    def assertLogged(self, log, field, index, rule):
        self.assertIn(f"campo={field} indice={index} regla={rule}", log)

    # ---------- caso válido ----------
    def test_respuesta_valida_completa(self):
        data = _base(
            summary_source_ids=["article:1", "article:1", "tweet:3"],
            main_narratives=[{"kind": "ACTOR", "name": "Gobierno", "description": "Impulsa el plan.",
                              "source_ids": ["article:2"]}],
            timeline=[{"date": "2026-11-27", "event": "Sesión.", "source_ids": ["article:2"]},
                      {"date": "2026-11-26", "event": "Anuncio.", "source_ids": ["article:1"]}],
        )
        (result, cited, refs, article_ids, count), log = self.validate(data)
        self.assertEqual(result["summary_source_ids"], ["article:1", "tweet:3"])
        self.assertEqual([item["date"] for item in result["timeline"]], ["2026-11-26", "2026-11-27"])
        self.assertEqual(article_ids, [1, 2])
        self.assertEqual(count, 3)
        self.assertEqual(log, "")

    # ---------- 1) log con campo, índice y regla, sin el JSON ----------
    def test_log_indica_campo_indice_y_regla_sin_json(self):
        data = _base(key_points=[
            {"text": "Punto válido.", "source_ids": ["article:1"]},
            {"text": "Ver https://example.com", "source_ids": ["article:1"]},
        ])
        (result, *_), log = self.validate(data)
        self.assertLogged(log, "key_points", 1, "text:contiene_url")
        self.assertNotIn("Texto secreto", log)
        self.assertNotIn("example.com", log)
        self.assertNotIn("{", log)

    # ---------- 2) se descartan elementos inválidos ----------
    def test_source_id_desconocido_se_quita_y_el_elemento_se_conserva(self):
        data = _base(key_points=[{"text": "Punto.", "source_ids": ["article:99", "article:1", 5]}])
        (result, *_), log = self.validate(data)
        self.assertEqual(result["key_points"], [{"text": "Punto.", "source_ids": ["article:1"]}])
        self.assertLogged(log, "key_points", "0.source_ids[0]", "source_id_desconocido")
        self.assertLogged(log, "key_points", "0.source_ids[2]", "source_id_desconocido")

    def test_summary_source_ids_desconocidos_se_quitan(self):
        (result, *_), log = self.validate(_base(summary_source_ids=["x:1", "article:1"]))
        self.assertEqual(result["summary_source_ids"], ["article:1"])
        self.assertLogged(log, "summary_source_ids", "-.source_ids[0]", "source_id_desconocido")

    def test_elemento_sin_source_ids_validos_se_descarta(self):
        data = _base(key_points=[{"text": "Válido.", "source_ids": ["article:1"]},
                                 {"text": "Sin fuente.", "source_ids": ["x:9"]}])
        (result, *_), log = self.validate(data)
        self.assertEqual(len(result["key_points"]), 1)
        self.assertLogged(log, "key_points", 1, "sin_source_ids_validos")

    def test_key_point_no_objeto_se_descarta(self):
        data = _base(key_points=["texto suelto", {"text": "Válido.", "source_ids": ["article:1"]}])
        (result, *_), log = self.validate(data)
        self.assertEqual(len(result["key_points"]), 1)
        self.assertLogged(log, "key_points", 0, "no_es_objeto")

    def test_timeline_fecha_invalida_se_descarta(self):
        data = _base(timeline=[{"date": "27/11/2026", "event": "Evento.", "source_ids": ["article:1"]},
                               {"date": "2026-11-27", "event": "Evento.", "source_ids": ["article:1"]}])
        (result, *_), log = self.validate(data)
        self.assertEqual(len(result["timeline"]), 1)
        self.assertLogged(log, "timeline", 0, "date:fecha_invalida")

    def test_timeline_evento_vacio_se_descarta(self):
        data = _base(timeline=[{"date": "2026-11-27", "event": "  ", "source_ids": ["article:1"]}])
        (result, *_), log = self.validate(data)
        self.assertEqual(result["timeline"], [])
        self.assertLogged(log, "timeline", 0, "event:texto_vacio")

    def test_narrativa_kind_desconocido_se_descarta(self):
        data = _base(main_narratives=[{"kind": "OTRO", "name": "X", "description": "Y", "source_ids": ["article:1"]}])
        (result, *_), log = self.validate(data)
        self.assertEqual(result["main_narratives"], [])
        self.assertLogged(log, "main_narratives", 0, "kind:no_permitido(OTRO)")

    def test_narrativa_category_se_descarta_si_no_es_general(self):
        item = {"kind": "CATEGORY", "name": "politica", "description": "Panorama.", "source_ids": ["article:1"]}
        for summary_type in ("CATEGORY", "TOPIC", "CUSTOM"):
            with self.subTest(summary_type=summary_type):
                (result, *_), log = self.validate(_base(main_narratives=[item]), summary_type)
                self.assertEqual(result["main_narratives"], [])
                self.assertLogged(log, "main_narratives", 0, "kind:no_permitido(CATEGORY)")

    def test_narrativa_category_en_general(self):
        known = {"kind": "CATEGORY", "name": "politica", "description": "Panorama.", "source_ids": ["article:1"]}
        unknown = {**known, "name": "Deportes"}
        (result, *_), log = self.validate(_base(main_narratives=[known, unknown]), "GENERAL")
        self.assertEqual([item["name"] for item in result["main_narratives"]], ["Politica"])
        self.assertLogged(log, "main_narratives", 1, "name:categoria_desconocida")

    def test_media_difference_requiere_dos_medios(self):
        one = {"kind": "MEDIA_DIFFERENCE", "name": "Versiones", "description": "Difieren.",
               "source_ids": ["article:1", "tweet:3"]}
        two = {**one, "source_ids": ["article:1", "article:2"]}
        (result, *_), log = self.validate(_base(main_narratives=[one, two]))
        self.assertEqual(len(result["main_narratives"]), 1)
        self.assertLogged(log, "main_narratives", 0, "media_difference:menos_de_2_medios")

    def test_narrativa_descripcion_larga_se_descarta(self):
        item = {"kind": "ACTOR", "name": "X", "description": "a" * 1001, "source_ids": ["article:1"]}
        (result, *_), log = self.validate(_base(main_narratives=[item]))
        self.assertEqual(result["main_narratives"], [])
        self.assertLogged(log, "main_narratives", 0, "description:longitud>1000")

    def test_mas_de_12_elementos_se_recortan(self):
        points = [{"text": f"Punto {i}.", "source_ids": ["article:1"]} for i in range(15)]
        (result, *_), log = self.validate(_base(key_points=points))
        self.assertEqual(len(result["key_points"]), 12)
        self.assertLogged(log, "key_points", 12, "mas_de_12_descartado")

    def test_lista_opcional_que_no_es_lista_queda_vacia(self):
        (result, *_), log = self.validate(_base(main_narratives="nada", timeline=None))
        self.assertEqual((result["main_narratives"], result["timeline"]), ([], []))
        self.assertLogged(log, "main_narratives", "-", "no_es_lista")
        self.assertLogged(log, "timeline", "-", "no_es_lista")

    # ---------- casos que sí deben fallar ----------
    def assertFails(self, data, field, rule):
        result, log = self.validate(data)
        self.assertIsInstance(result, ValueError)
        self.assertEqual(str(result), "GEMINI_INVALID_RESPONSE")
        self.assertLogged(log, field, "-", rule)

    def test_falla_si_title_invalido(self):
        self.assertFails(_base(title=None), "title", "tipo_no_texto")
        self.assertFails(_base(title=" "), "title", "texto_vacio")
        self.assertFails(_base(title="t" * 301), "title", "longitud>300")
        self.assertFails(_base(title="Ver www.example.com"), "title", "contiene_url")

    def test_falla_si_summary_invalido(self):
        self.assertFails(_base(summary=""), "summary", "texto_vacio")
        self.assertFails(_base(summary="s" * 6001), "summary", "longitud>6000")

    def test_falla_si_no_quedan_summary_source_ids(self):
        self.assertFails(_base(summary_source_ids=["x:1"]), "summary_source_ids", "sin_source_ids_validos")
        self.assertFails(_base(summary_source_ids=None), "summary_source_ids", "sin_source_ids_validos")

    def test_falla_si_no_queda_ningun_key_point(self):
        self.assertFails(_base(key_points=[]), "key_points", "ningun_key_point_valido")
        self.assertFails(_base(key_points=[{"text": "x", "source_ids": ["x:1"]}]),
                         "key_points", "ningun_key_point_valido")

    def test_falla_si_respuesta_no_es_objeto(self):
        self.assertFails(["no"], "respuesta", "no_es_objeto")


class SummarySchemaTest(TestCase):
    @staticmethod
    def kinds(schema):
        return schema["properties"]["main_narratives"]["items"]["properties"]["kind"]["enum"]

    def test_enum_sin_category_si_no_es_general(self):
        for summary_type in ("CATEGORY", "TOPIC", "CUSTOM"):
            with self.subTest(summary_type=summary_type):
                kinds = self.kinds(s._summary_schema(summary_type))
                self.assertNotIn("CATEGORY", kinds)
                self.assertEqual(set(kinds), s.NARRATIVE_KINDS - {"CATEGORY"})

    def test_enum_con_category_en_general(self):
        self.assertIn("CATEGORY", self.kinds(s._summary_schema("GENERAL")))
        self.assertEqual(s.SUMMARY_SCHEMA, s._summary_schema("GENERAL"))

    def test_generate_summary_envia_el_esquema_del_tipo(self):
        source = {"data": {"id": "article:1"}, "ref": {"id": "article:1", "kind": "article", "article_id": 1}}
        payload = {"filters": {}, "categories": ["politica"], "sources": [source["data"]]}
        cursor = MagicMock()
        cursor.fetchone.return_value = None
        conn = MagicMock()
        conn.cursor.return_value = cursor
        with patch.object(s, "get_db_connection", return_value=conn), \
                patch.object(s, "_get_lock", return_value=True), \
                patch.object(s, "_prepare_summary", return_value=(1, [source], payload, {})), \
                patch.object(s, "get_gemini_client", return_value=nullcontext(MagicMock())), \
                patch.object(s, "_claim_summary", return_value=9), \
                patch.object(s, "_generate_json", side_effect=ValueError("GEMINI_INVALID_RESPONSE")) as generate, \
                redirect_stdout(io.StringIO()):
            result = s._generate_summary(
                "CATEGORY", {"category": "politica", "start_date": "2026-11-26", "end_date": "2026-11-27"}, 30)
        schema = generate.call_args.args[4]
        self.assertNotIn("CATEGORY", self.kinds(schema))
        self.assertEqual(result["error"], "GEMINI_INVALID_RESPONSE")
