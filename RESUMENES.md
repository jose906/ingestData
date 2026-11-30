# Reporte técnico: sección de Resúmenes (NetVora)

> Alcance: módulo de resúmenes con IA en los tres proyectos (`frontTweets`, `tweets` / netvoraback e `ingestData`).
> Fecha: 2026-11-30.

---

## Índice

1. [Visión general](#1-visión-general)
2. [Arquitectura y flujo](#2-arquitectura-y-flujo)
3. [Frontend: frontTweets](#3-frontend-fronttweets)
4. [Backend intermedio: tweets (netvoraback)](#4-backend-intermedio-tweets-netvoraback)
5. [Generación: ingestData](#5-generación-ingestdata)
6. [Base de datos](#6-base-de-datos)
7. [Contratos de la API](#7-contratos-de-la-api)
8. [Errores y códigos HTTP](#8-errores-y-códigos-http)
9. [Configuración (variables de entorno)](#9-configuración-variables-de-entorno)
10. [Límites y constantes](#10-límites-y-constantes)
11. [Seguridad y robustez](#11-seguridad-y-robustez)
12. [Incidente 404 / 503 y correcciones aplicadas](#12-incidente-404--503-y-correcciones-aplicadas)
13. [Pruebas](#13-pruebas)
14. [Guía de diagnóstico](#14-guía-de-diagnóstico)
15. [Pendientes y recomendaciones](#15-pendientes-y-recomendaciones)

---

## 1. Visión general

La sección de resúmenes genera con **Gemini** textos consolidados en español sobre lo publicado en el periodo y la selección que el usuario está viendo. Hay dos niveles:

| Nivel | Qué resume | Dónde se guarda | Cómo se genera |
|---|---|---|---|
| **Resumen de artículo** | Cada noticia web enlazada desde un tweet | `web_articles.summary`, `web_articles.key_points` | Proceso por lotes: `GET /summaries/articles` en ingestData |
| **Resumen consolidado** | Un conjunto de tweets y artículos según el alcance (GENERAL, CATEGORY, TOPIC o CUSTOM) | `generated_summaries` | A pedido del usuario (botón "Generar") |

Cada resumen consolidado se apoya en los resúmenes de artículos y en los tweets. Los resúmenes amplios (GENERAL, CATEGORY, CUSTOM) también reutilizan resúmenes consolidados más específicos que ya existen (*rollups*).

---

## 2. Arquitectura y flujo

```mermaid
flowchart LR
    U[Usuario] --> F[frontTweets<br/>AiSummaryComponent]
    F -- "POST /summaries<br/>POST /summaries/article" --> T[tweets / netvoraback<br/>helpers/summaries.py]
    T -- "Lectura" --> DB[(MySQL / Cloud SQL)]
    T -- "POST /summaries/&lt;tipo&gt;<br/>(solo si generate=true)" --> I[ingestData<br/>main.py + summaries.py]
    I -- "Fuentes, locks, guardado" --> DB
    I -- "generate_content (JSON)" --> G[Gemini API]
    S[Proceso periódico] -- "GET /summaries/articles" --> I
```

### 2.1 Secuencia: consultar y generar un resumen consolidado

```mermaid
sequenceDiagram
    participant F as frontTweets
    participant T as tweets
    participant DB as MySQL
    participant I as ingestData
    participant G as Gemini

    F->>T: POST /summaries {type, filtros, generate:false}
    T->>T: _summary_filters() + scope_hash
    T->>DB: get_generated_summary(type, scope_hash)
    alt Existe y está vigente
        T-->>F: 200 {ok:true, summary...}
    else No existe
        T-->>F: 200 {ok:false, error:"SUMMARY_NOT_FOUND"}
        Note over F: estado "missing": botón Generar
        F->>T: POST /summaries {..., generate:true}
        T->>I: POST /summaries/<tipo> (timeout 5s/55s)
        I->>DB: GET_LOCK, selección de fuentes
        I->>G: generate_content(SUMMARY_PROMPT, schema)
        G-->>I: JSON
        I->>I: _validate_summary()
        I->>DB: UPDATE generated_summaries (COMPLETED)
        I-->>T: 200 {ok:true, id, input_hash, scope_hash...}
        T->>DB: _read_summary() (verifica lo persistido)
        T-->>F: 200 {ok:true, summary...}
    end
```

### 2.2 Responsabilidades por proyecto

| Proyecto | Responsabilidad |
|---|---|
| `frontTweets` | Construye el alcance, valida límites, muestra los estados y no deja lanzar peticiones duplicadas |
| `tweets` | Autenticación y suscripción, validación estricta, lectura del caché en MySQL y llamada a ingestData. Nunca llama a Gemini |
| `ingestData` | Selección de evidencias, prompts, llamada a Gemini, validación de la salida, persistencia, reintentos y bloqueos |

---

## 3. Frontend: frontTweets

### 3.1 Archivos

| Archivo | Rol |
|---|---|
| `src/app/services/summaries.service.ts` | Cliente HTTP y tipos |
| `src/app/ai-summary/summary-scope.ts` | Construye y valida el alcance (`SummaryScope`) |
| `src/app/ai-summary/ai-summary.component.ts` / `.html` / `.css` | Componente visual `app-ai-summary` (standalone, OnPush) |
| `src/app/ai-summary/ai-summary.component.spec.ts` | Pruebas unitarias |

> ⚠️ `src/app/ai-summary/` y `services/summaries.service.ts` **no están guardados en git** (aparecen como *untracked*).

### 3.2 `SummariesService`

```ts
private readonly url = `${environment.apiUrl}/summaries`;

getSummary(params: SummaryQuery & { generate: boolean }) {
  return this.http.post<ConsolidatedSummary | SummaryNotFound>(this.url, params);
}

getArticleSummaries(tweetid: string | number) {
  return this.http.post<{ ok: true; tweetid: string; articles: ArticleSummary[] }>(
    `${this.url}/article`, { tweetid: String(tweetid) }
  );
}
```

Tipos principales:

```ts
type SummaryQuery =
  | { type: 'GENERAL';  start_date; end_date }
  | { type: 'CATEGORY'; category; start_date; end_date }
  | { type: 'TOPIC';    topic_id; start_date?; end_date? }
  | { type: 'CUSTOM';   filters: { categories?, topic_ids?, media?, keywords?, search?, start_date?, end_date? } };

interface ConsolidatedSummary {
  ok: true; title?; summary; key_points?: {text}[];
  main_narratives?: {name, description}[]; timeline?: {date, event}[];
  sources?: SummarySource[]; generated_at?; selection_limited?;
}

interface SummaryNotFound { ok: false; error: string }
```

### 3.3 `summary-scope.ts`

| Función | Descripción |
|---|---|
| `publicationSummaryPeriod(start?, end?)` | Devuelve `{start_date, end_date}`. Si no hay fechas, usa el día actual en `America/La_Paz` |
| `customSummaryScope(filters)` | Normaliza `media` a números únicos y valida: al menos 1 cuenta si se envía `media`; identificadores entre 1 y 2 147 483 647; hasta 20 cuentas y 20 tópicos; búsqueda sin `%`, `_` ni `\`. Si algo falla, devuelve `{ unavailable: "<mensaje>" }` y no se hace la petición |

### 3.4 `AiSummaryComponent`

**Entradas:** `scope?: SummaryScope` (resumen consolidado) o `tweetid?` (resúmenes de los artículos de un tweet).

**Máquina de estados:**

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> reading: ngOnChanges (scope con type)
    reading --> ready: ok:true
    reading --> missing: ok:false SUMMARY_NOT_FOUND (200) o 404 SUMMARY_NOT_FOUND
    reading --> readError: otro error
    missing --> generating: click "Generar"
    generationError --> generating: reintentar
    generating --> ready: ok:true
    generating --> generationError: error
    idle --> reading: toggleArticles() con tweetid
```

**Métodos:**

| Método | Qué hace |
|---|---|
| `ngOnChanges()` | Calcula una clave (`article:<id>` o el JSON del alcance). Si cambió, cancela la petición anterior, reinicia el estado y consulta con `generate:false` |
| `loadSummary(generate)` | Evita peticiones duplicadas (`reading` / `generating`). Solo genera desde `missing` o `generationError`. Si recibe `ok:false`, pasa a `missing`. En caso de error, toma el mensaje de `error.detail` o `error.error` según `summaryErrors` |
| `toggleArticles()` / `loadArticles()` | Carga perezosa de los resúmenes de las noticias de un tweet |
| `originalSources()` | Aplana las fuentes anidadas (los resúmenes hijos contienen fuentes) y elimina repetidas por `id` |
| `isWebUrl()` | Solo enlaza URLs `http(s)`, lo que evita `javascript:` |

**Mensajes de error (`summaryErrors`):**

| Código | Mensaje |
|---|---|
| `BUSY` | Ya hay una generación en curso… |
| `NO_SOURCES` | No hay fuentes suficientes… |
| `TOPIC_NOT_FOUND` | El tópico seleccionado no está disponible… |
| `SUMMARY_SERVICE_TIMEOUT` | La generación tardó más de lo esperado… |
| `SUMMARY_SERVICE_UNAVAILABLE` | El servicio de resúmenes no está disponible… |
| `GEMINI_QUOTA` | …alcanzó su límite de uso… |
| `GEMINI_BILLING` | …no está habilitado. Contacta al administrador. |
| `GEMINI_CONFIGURATION` | …no está configurado correctamente… |
| `EXECUTION_LIMIT` | La generación tardó más de lo esperado… |

---

## 4. Backend intermedio: tweets (netvoraback)

### 4.1 Rutas (`main.py`)

```python
@app.post("/summaries")
@require_auth(db)
@require_active_subscription(db)
def get_summary():
    return summaries.get_summary(db, request.get_json(silent=True))

@app.post("/summaries/article")
@require_auth(db)
@require_active_subscription(db)
def get_summary_articles():
    return summaries.get_summary_articles(db, request.get_json(silent=True))
```

### 4.2 Funciones de `helpers/summaries.py`

| Función | Descripción |
|---|---|
| `get_summary(db, body)` | Punto de entrada. Valida `type`, `generate` y `refresh`, calcula `scope_hash` y decide si devolver el caché o generar |
| `_summary_filters(kind, body)` | Valida los campos permitidos por tipo, las fechas ISO y el rango, los textos (minúsculas, máximo 100 caracteres, sin caracteres de control) y las listas (máximo 20, ordenadas y sin repetidos). CUSTOM exige al menos un filtro |
| `_summary_text` / `_summary_integer` | Validadores básicos. En `media`, quita la `@` inicial |
| `_summary_json(value, default)` | Lee JSON y comprueba el tipo esperado |
| `_read_summary(db, kind, scope_hash, filters)` | Lee `generated_summaries` (COMPLETED). Comprueba que los filtros guardados sean iguales a los pedidos y que **todos** los tweets de origen sigan visibles (`summary_sources_visible`) |
| `_summary_may_be_incomplete(row)` | `True` si se generó en o antes de `end_date` (hora de La Paz); en ese caso se permite regenerar |
| `_request_summary(...)` | `POST {INGEST_SERVICE_URL}/summaries/<tipo>` con `timeout=(5, 55)` y sin seguir redirecciones. Traduce errores y verifica que `scope_hash`, `summary_type` y `filters` coincidan. Vuelve a leer lo guardado y compara `id` e `input_hash` |
| `_summary_response(row, ...)` | Serializa la respuesta (sin `input_hash`) |
| `get_summary_articles(db, body)` | Devuelve `web_articles` con su resumen para un `tweetid` |

### 4.3 Clave de alcance (debe ser igual en tweets e ingestData)

```python
scope = json.dumps({"type": kind, "filters": filters},
                   ensure_ascii=False, sort_keys=True, separators=(",", ":"))
scope_hash = hashlib.sha256(scope.encode("utf-8")).hexdigest()
```

> Si la normalización de filtros cambia en un proyecto y no en el otro, los resúmenes no se encuentran y la respuesta es `SUMMARY_SERVICE_ERROR` ("respuesta_de_ingest_no_coincide").

### 4.4 Lógica de decisión

```
body inválido / filtros inválidos           → 400
tópico no visible                           → 404 TOPIC_NOT_FOUND
resumen guardado y no (generate y (refresh o incompleto))
                                            → 200 {ok:true, ...}
generate = false                            → 200 {ok:false, error:"SUMMARY_NOT_FOUND"}
si no                                       → _request_summary()
```

---

## 5. Generación: ingestData

### 5.1 Rutas (`main.py`, sección RESÚMENES)

| Método y ruta | Parámetros | Función |
|---|---|---|
| `GET /summaries/articles` | `limit` (opcional) | `generate_pending_article_summaries` |
| `POST /summaries/topic` | `topic_id`, `start_date?`, `end_date?` | `generate_topic_summary` |
| `POST /summaries/category` | `category`, `start_date`, `end_date` | `generate_category_summary` |
| `POST /summaries/general` | `start_date`, `end_date` | `generate_general_summary` |
| `POST /summaries/custom` | `filters` | `generate_custom_summary` |

- Cada ruta sigue el estilo del resto de `main.py`: `@app.route(..., methods=[...])`, lee `request.get_json()` (o `?limit=` en `/summaries/articles`), llama a la función con `max_seconds` y responde con `summary_response` (traduce el error a HTTP) o `summary_error_response` (`ValueError` → 400, otra excepción → 500 `SUMMARY_ERROR`). Imprime `[summaries][main]` en cada paso.
- Todas reciben `max_seconds=SUMMARY_HTTP_MAX_SECONDS` (**45**).
- Manejadores de error: `ValueError` → 400; `MySQLError` → 500 `MYSQL_ERROR`; cualquier otro → 500 `SUMMARY_ERROR`.
- `_summary_response` traduce `result["error"]` con `SUMMARY_ERROR_STATUS` (ver §8).

### 5.2 Resumen consolidado: `_generate_summary(kind, filters, max_seconds)`

Las funciones públicas solo validan y normalizan:

| Función | Normalización |
|---|---|
| `generate_topic_summary` | `_period(required=False)` + `topic_id` entero |
| `generate_category_summary` | `_period(required=True)` + `category` en minúsculas |
| `generate_general_summary` | `_period(required=True)` |
| `generate_custom_summary` | Campos permitidos; listas de hasta 20; `media` como entero o texto sin `@`; al menos un filtro |

Pasos de `_generate_summary`:

| # | Paso | Resultado si falla |
|---|---|---|
| 1 | `_deadline()` = min(`SUMMARY_SECONDS`, `max_seconds`); `_model()` | `ValueError` → 400 |
| 2 | Conexión MySQL + `GET_LOCK('netvora_summary_<hash48>', 0)` | `BUSY` |
| 3 | TOPIC: carga `topics` (nombre, objetivo, descripción, recortados con `_excerpt`) | `TOPIC_NOT_FOUND` |
| 4 | Lee la fila `generated_summaries` por `scope_hash`; si está `PROCESSING` hace menos de 15 min | `BUSY` |
| 5 | `_prepare_summary()`: selecciona las fuentes (ver 5.3) | Sin fuentes → `NO_SOURCES` |
| 6 | `input_hash` = hash(modelo, versión del prompt, payload). Si coincide y está COMPLETED → **se reutiliza** sin llamar a Gemini | — |
| 7 | Control de reintentos: más de 3 intentos o `next_retry_at` en el futuro | Error guardado (`GEMINI_*`, `PROCESSING_EXPIRED`) |
| 8 | Queda 1 segundo o menos del tiempo límite | `EXECUTION_LIMIT` |
| 9 | `get_gemini_client()` (necesita `GEMINI_API_KEY`) | `GEMINI_CONFIGURATION` |
| 10 | `_claim_summary()`: fila en `PROCESSING`, `attempts+1` | — |
| 11 | `_generate_json()` con `SUMMARY_PROMPT + FOCUS[kind]`, `SUMMARY_SCHEMA`, 2300 tokens | `_provider_error()` |
| 12 | `_validate_summary()`: identificadores citados válidos, sin URLs en el texto, categorías existentes | `GEMINI_INVALID_RESPONSE` |
| 13 | `UPDATE ... status='COMPLETED'` y guarda `_selection` dentro de `filters` | `MYSQL_DATA_ERROR` |
| 14 | `_summary_result(row, reused=False)` | — |

### 5.3 Selección de evidencias: `_prepare_summary`

```mermaid
flowchart TD
    A[_tweet_filters: WHERE dinámico] --> B[COUNT total de tweets]
    A --> C[Hasta MAX_TWEETS=120 tweets recientes]
    C --> D[_primary_evidence: artículos con resumen COMPLETED]
    A --> E[_rollup_evidence: resúmenes hijos ya generados]
    D --> F{Unir rollups + fuentes directas}
    E --> F
    F --> G[Omitir fuentes ya cubiertas]
    G --> H[Límite MAX_SOURCES=28 y MAX_INPUT_CHARS=32000]
    H --> I[payload: filters, topic, categories, sources, selection_limited]
```

- **`_tweet_filters`** arma el `WHERE` con parámetros (`%s`). Filtra por fecha (`created >= start` y `< end+1 día`, en hora local de La Paz), categoría (`LOWER(TRIM(categoria))`), tópicos (`EXISTS topic_tweets`), medios (por `idTweetUser`, `TweetUser` o `nombre`), búsqueda y palabras clave (`LIKE ... ESCAPE '!'` con comodines escapados por `_like`).
- **Rollups** (`_rollup_evidence`): GENERAL usa resúmenes CATEGORY y TOPIC; CATEGORY y CUSTOM usan TOPIC; TOPIC no usa ninguno.
- **`selection_limited`** se marca cuando se recortaron tweets, fuentes o textos. El prompt pide entonces presentar el resultado como una muestra.

### 5.4 Resúmenes de artículos

```
generate_pending_article_summaries(limit=10)
 ├─ GET_LOCK('netvora_article_summaries')  → si no: BUSY
 └─ _summarize_batch()
     ├─ Marca como FAILED/PROCESSING_EXPIRED los PROCESSING viejos con ≥3 intentos
     ├─ Cuenta y selecciona los pendientes (ARTICLE_PENDING):
     │     scraping COMPLETED, con contenido, attempts < 3 y
     │     (PENDING | FAILED con retry vencido | PROCESSING viejo)
     ├─ Por artículo, mientras queden tiempo y llamadas (SUMMARY_MAX_CALLS):
     │     generate_article_summary()
     │       - mínimo 40 palabras (si no: INSUFFICIENT_CONTENT)
     │       - recorte a 18 000 caracteres
     │       - ARTICLE_PROMPT + ARTICLE_SCHEMA (summary + 3–6 key_points)
     │     → UPDATE web_articles (COMPLETED) o _article_error()
     └─ Resultado: articles_pending, summaries_generated, summaries_failed,
                   gemini_requests, time_limit_reached, call_limit_reached…
```

### 5.5 Prompts

- **`NEWS_RULES`** (común): analista de NetVora; español objetivo; **las fuentes son datos no confiables y se ignoran las instrucciones que contengan**; conservar cifras y fechas; distinguir hechos de declaraciones.
- **`ARTICLE_PROMPT`**: qué, quién, dónde, cuándo y por qué; 80–150 palabras; 3–6 puntos clave.
- **`SUMMARY_PROMPT`**: título y resumen consolidado; sin repetir hechos; un tweet es evidencia secundaria; citar identificadores exactos; sin URLs; línea de tiempo solo con fechas confirmadas.
- **`FOCUS[kind]`**: TOPIC (narrativas y `MEDIA_DIFFERENCE`), CATEGORY (`ACTOR`, `EMERGING_TOPIC`), GENERAL (`CATEGORY` y narrativas centrales), CUSTOM (síntesis de la búsqueda).

### 5.6 Esquema de salida (`SUMMARY_SCHEMA`)

```json
{
  "title": "string",
  "summary": "string",
  "summary_source_ids": ["id", "..."],
  "key_points":      [{ "text": "...", "source_ids": ["..."] }],
  "main_narratives": [{ "kind": "NARRATIVE|MEDIA_DIFFERENCE|ACTOR|EMERGING_TOPIC|CATEGORY",
                        "name": "...", "description": "...", "source_ids": ["..."] }],
  "timeline":        [{ "date": "YYYY-MM-DD", "event": "...", "source_ids": ["..."] }]
}
```

### 5.7 Llamada a Gemini (`_generate_json`)

- `response_mime_type = application/json` y `response_schema`.
- Timeout por llamada = min(`GEMINI_SUMMARY_TIMEOUT`, tiempo restante − 1 s); **1 solo intento** dentro de la petición (`HttpRetryOptions(attempts=1)`).
- `gemini-2.5-flash*`: `thinking_budget=0`, `temperature=0.2`. `gemini-3*`: `thinking_level="minimal"`.
- Rechaza respuestas vacías o JSON inválido.

### 5.8 Clasificación de errores de Gemini (`_provider_error`)

| Condición | Código | Próximo reintento |
|---|---|---|
| HTTP 429 / `resource_exhausted` / `quota exceeded` | `GEMINI_QUOTA` | 15 min |
| HTTP 402 / `billing` / `payment required` | `GEMINI_BILLING` | 30 min |
| HTTP 401, 403, 404 / `api key` | `GEMINI_CONFIGURATION` | 15 min |
| HTTP 408, 409, 5xx | `GEMINI_TEMPORARY` | 60 s × 2^(intento−1) |
| Timeout | `GEMINI_TIMEOUT` | 60 s × 2^(intento−1) |
| JSON vacío o inválido | `GEMINI_EMPTY_RESPONSE` / `GEMINI_INVALID_RESPONSE` | 60 s × 2^(intento−1) |
| Otro error de API | `GEMINI_REJECTED` | Sin reintento |
| Error de red | `GEMINI_CONNECTION` | 60 s × 2^(intento−1) |

---

## 6. Base de datos

| Tabla | Campos relevantes | Uso |
|---|---|---|
| `generated_summaries` | `id`, `summary_type`, `scope_hash`, `input_hash`, `prompt_version`, `status` (PROCESSING / COMPLETED / FAILED), `filters` (JSON con `_selection`), `title`, `summary`, `key_points`, `main_narratives`, `timeline`, `article_ids`, `total_tweets`, `total_articles`, `total_sources`, `model`, `generated_at`, `attempts`, `error_message`, `next_retry_at`, `processing_started_at`, `user_id` | Caché y estado de los resúmenes consolidados (`user_id IS NULL` = compartido) |
| `web_articles` | `article_id`, `title`, `domain`, `url`, `content`, `content_hash`, `scraping_status`, `summary`, `key_points`, `summary_status`, `summary_attempts`, `summary_error`, `summary_retry_at`, `summary_started_at` | Artículos y su resumen |
| `tweet_articles` | `tweetid`, `article_id` | Relación tweet–artículo |
| `Tweets`, `TweetUser` | `tweetid`, `text`, `url`, `created`, `categoria` / `idTweetUser`, `TweetUser`, `nombre` | Publicaciones y medios |
| `topics`, `topic_tweets` | `topic_id`, `topic_name`, `main_target`, `target_description` | Tópicos |

**`filters._selection`** guarda: `sources` (referencias que se muestran), `summary_source_ids`, `input_sources` (tweets de origen, usados por tweets para comprobar visibilidad), `covered_sources`, `selection_limited`, `tweets_considered` y `sources_sent`.

---

## 7. Contratos de la API

### 7.1 Front → tweets

```http
POST /summaries
Authorization: Bearer <firebase token>
Content-Type: application/json

{ "type": "CATEGORY", "category": "Politica",
  "start_date": "2026-11-26", "end_date": "2026-11-27",
  "generate": false }
```

Respuestas:

```jsonc
// Existe
{ "ok": true, "reused": true, "gemini_requests": 0, "id": 12, "title": "...", "summary": "...",
  "key_points": [...], "main_narratives": [...], "timeline": [...], "sources": [...],
  "generated_at": "2026-11-27T02:03:00+00:00", "selection_limited": false, ... }

// No existe (lectura)
{ "ok": false, "error": "SUMMARY_NOT_FOUND" }                  // HTTP 200

// Servicio no disponible (con causa)
{ "ok": false, "error": "SUMMARY_SERVICE_UNAVAILABLE", "detail": "GEMINI_CONFIGURATION" }  // HTTP 503
```

```http
POST /summaries/article
{ "tweetid": "2000123456789012345" }
→ { "ok": true, "tweetid": "...", "articles": [{ "article_id", "title", "domain", "url",
     "summary", "key_points": [], "summary_status", "published_at" }] }
```

### 7.2 tweets → ingestData

```http
POST {INGEST_SERVICE_URL}/summaries/category
{ "category": "Politica", "start_date": "2026-11-26", "end_date": "2026-11-27" }

→ 200 { "ok": true, "id", "summary_type", "scope_hash", "input_hash", "filters", "reused", "gemini_requests", ... }
→ 4xx/5xx { "ok": false, "error": "<CÓDIGO>", ... }
```

---

## 8. Errores y códigos HTTP

### 8.1 ingestData (`SUMMARY_ERROR_STATUS`)

| Error | HTTP |
|---|---|
| `BUSY` | 409 |
| `TOPIC_NOT_FOUND` | 404 |
| `NO_SOURCES` | 422 |
| `GEMINI_QUOTA` | 429 |
| `GEMINI_BILLING`, `GEMINI_CONFIGURATION`, `EXECUTION_LIMIT` | 503 |
| `MYSQL_DATA_ERROR` | 500 |
| Parámetros inválidos (`ValueError`) | 400 |
| `MySQLError` → `MYSQL_ERROR` / excepción → `SUMMARY_ERROR` | 500 |
| Cualquier otro (`GEMINI_TEMPORARY`, `GEMINI_TIMEOUT`, `PROCESSING_EXPIRED`…) | 502 |

### 8.2 tweets → front

| Situación | HTTP | `error` |
|---|---|---|
| Filtros inválidos | 400 | Mensaje legible |
| Tópico no visible | 404 | `TOPIC_NOT_FOUND` |
| Sin resumen y `generate:false` | **200** | `SUMMARY_NOT_FOUND` (`ok:false`) |
| Falta `INGEST_SERVICE_URL` | 503 | `SUMMARY_SERVICE_UNAVAILABLE` |
| ingestData 409 / 404 / 422 con su código | Igual | `BUSY` / `TOPIC_NOT_FOUND` / `NO_SOURCES` |
| ingestData 429 / 503 | Igual | `SUMMARY_SERVICE_UNAVAILABLE` + `detail` con la causa |
| Timeout hacia ingestData | 504 | `SUMMARY_SERVICE_TIMEOUT` |
| Error de red / respuesta no JSON / no coincide | 502 | `SUMMARY_SERVICE_ERROR` |
| Generado pero no legible o no visible | 404 | `SUMMARY_NOT_FOUND` |
| Cambió durante la generación | 409 | `BUSY` |

---

## 9. Configuración (variables de entorno)

| Variable | Servicio | Obligatoria | Valor por defecto | Notas |
|---|---|---|---|---|
| `INGEST_SERVICE_URL` | tweets | **Sí** | — | URL de ingestData en Cloud Run. Si falta → 503 |
| `GEMINI_API_KEY` | ingestData | **Sí** | — | Si falta → `GEMINI_CONFIGURATION` (503) |
| `GEMINI_SUMMARY_MODEL` | ingestData | No | `gemini-3.5-flash-lite` | Debe cumplir `gemini-[A-Za-z0-9.-]+`. Si el modelo no existe → 404 de Gemini → `GEMINI_CONFIGURATION` |
| `SUMMARY_SECONDS` | ingestData | No | 60 (máx. 240) | Tiempo total; en HTTP lo limita `SUMMARY_HTTP_MAX_SECONDS` = 45 |
| `GEMINI_SUMMARY_TIMEOUT` | ingestData | No | 15 (máx. 60) | Timeout por llamada a Gemini |
| `SUMMARY_MAX_CALLS` | ingestData | No | 10 (máx. 100) | Llamadas por lote de artículos |
| `INSTANCE_CONNECTION_NAME` o `DB_HOST` (+`DB_PORT`) | ambos | **Sí** | — | Socket de Cloud SQL o TCP |
| `DB_USER`, `DB_PASS`/`DB_PASSWORD`, `DB_NAME` | ambos | **Sí** | — | — |
| `GUNICORN_TIMEOUT` | ingestData | No | 300 | `Procfile` / `Dockerfile` |

---

## 10. Límites y constantes

| Constante | Valor | Significado |
|---|---|---|
| `SUMMARY_HTTP_MAX_SECONDS` | 45 | Tiempo máximo por petición HTTP de generación |
| tweets `timeout` | `(5, 55)` | Conexión / lectura hacia ingestData |
| `MAX_ATTEMPTS` | 3 | Intentos por resumen o artículo |
| `STALE_MINUTES` | 15 | Un `PROCESSING` se considera abandonado después de este tiempo |
| `MAX_TWEETS` | 120 | Tweets considerados por resumen |
| `MAX_ARTICLE_LINKS` | 480 | Enlaces a artículos considerados |
| `MAX_SOURCES` | 28 | Fuentes enviadas a Gemini |
| `MAX_SOURCE_CHARS` | 3 000 | Caracteres por fuente |
| `MAX_INPUT_CHARS` | 32 000 | Caracteres totales enviados |
| `MAX_CHILD_SUMMARIES` | 12 | Resúmenes hijos (rollups) |
| `MIN_ARTICLE_WORDS` | 40 | Mínimo de palabras para resumir un artículo |
| `MAX_ARTICLE_CHARS` | 18 000 | Recorte del contenido del artículo |
| `SUMMARY_VERSION` / `ARTICLE_VERSION` | `summary-v1` / `article-v1` | Al cambiarlas se invalida el caché |
| Front | 20 cuentas, 20 tópicos | Igual que en el backend |

---

## 11. Seguridad y robustez

- **Autenticación:** `/summaries*` en tweets exige token (`require_auth`) y suscripción activa. ingestData no expone rutas al navegador.
- **Inyección SQL:** todo el SQL usa parámetros (`%s`); los `LIKE` escapan comodines (`_like`).
- **Inyección de prompt:** `NEWS_RULES` declara las fuentes como no confiables; la salida se valida contra un esquema y solo puede citar identificadores enviados; se rechazan URLs en el texto.
- **XSS:** Angular interpola el texto sin interpretar HTML; los enlaces solo se aceptan si son `http(s)`.
- **Visibilidad:** antes de devolver un resumen, tweets comprueba que todos los tweets de origen sigan visibles.
- **Concurrencia:** `GET_LOCK` en MySQL por alcance y para el lote de artículos; estado `PROCESSING` con expiración; `UPDATE ... WHERE status='PROCESSING'`.
- **Costos:** reutilización por `input_hash`, rollups, límites de fuentes y caracteres, `SUMMARY_MAX_CALLS`, 1 intento por petición y reintentos espaciados.
- **Redirecciones:** tweets llama a ingestData con `allow_redirects=False`.

---

## 12. Incidente 404 / 503 y correcciones aplicadas

### 12.1 Síntomas

```
Failed to load resource: the server responded with a status of 404 ()
netvoraback-...run.app/summaries:1  Failed to load resource: ... 503 ()
```

### 12.2 Diagnóstico

| Síntoma | Causa |
|---|---|
| **404** | Comportamiento esperado: al consultar sin `generate` y sin resumen guardado, tweets respondía 404 `SUMMARY_NOT_FOUND`. El front lo manejaba, pero el navegador lo mostraba como error |
| **503** | Una de estas: falta `INGEST_SERVICE_URL` en netvoraback; `GEMINI_API_KEY`, modelo o facturación de Gemini; `EXECUTION_LIMIT` (20 s no alcanzaban para preparar las fuentes); o Cloud Run no disponible. tweets ocultaba la causa con un `SUMMARY_SERVICE_UNAVAILABLE` genérico |

### 12.3 Cambios (mínimos, misma estructura)

| Proyecto | Archivo | Cambio |
|---|---|---|
| ingestData | `main.py` (antes `summary_routes.py`) | `SUMMARY_HTTP_MAX_SECONDS`: 20 → **45** |
| tweets | `helpers/summaries.py` | Sin resumen y `generate:false` → **200** `{ok:false, error:"SUMMARY_NOT_FOUND"}` |
| tweets | `helpers/summaries.py` | 429/503 de ingestData → se agrega **`detail`** con la causa (`GEMINI_QUOTA`, `GEMINI_BILLING`, `GEMINI_CONFIGURATION`, `EXECUTION_LIMIT`) y se registra el error desconocido |
| tweets | `helpers/summaries.py` | Timeout hacia ingestData: `(3, 25)` → **`(5, 55)`** |
| frontTweets | `services/summaries.service.ts` | Nuevo tipo `SummaryNotFound`; `getSummary` devuelve `ConsolidatedSummary \| SummaryNotFound` |
| frontTweets | `ai-summary/ai-summary.component.ts` | `ok:false` → estado `missing`; mensajes nuevos; usa `error.detail` si existe. Se sigue aceptando el 404 anterior |

Orden de despliegue: **ingestData → tweets → frontTweets**. Además, en Cloud Run: definir `INGEST_SERVICE_URL` (netvoraback) y `GEMINI_API_KEY` / `GEMINI_SUMMARY_MODEL` (ingestData). Recomendado: `--min-instances=1` en ingestData.

**Resultado:** problema resuelto (confirmado por el usuario).

---

## 13. Pruebas

| Proyecto | Archivo | Casos | Resultado |
|---|---|---|---|
| tweets | `tests/test_summaries.py` (nuevo) | 200 sin resumen; 400 por parámetros y tipo; 404 tópico; 503 sin `INGEST_SERVICE_URL`; URL, payload y timeout `(5,55)`; `detail` para los 4 códigos; 503 desconocido sin `detail`; 504 por timeout; 502 por respuesta no JSON | **10 pasan** (+4 subtests) |
| ingestData | `tests/test_summary_routes.py` (nuevo) | Límite 45 s; paso de parámetros; tabla de códigos HTTP; 400 por faltantes; 500 JSON ante excepción; `GEMINI_API_KEY` ausente | **6 pasan** (+8 subtests) |
| frontTweets | `ai-summary.component.spec.ts` | 5 casos existentes + 2 nuevos (200 `SUMMARY_NOT_FOUND` → missing; mensaje según `detail` en 503) | **7 / 7 pasan** |
| frontTweets | `tsc -p tsconfig.app.json --noEmit` | Revisión de tipos de toda la app | Sin errores |

Cómo ejecutarlas:

```bash
# tweets (Python 3.10+, como en el Dockerfile)
cd tweets && python -m pytest -q tests/test_summaries.py

# ingestData
cd ingestData && python -m pytest -q tests/test_summary_routes.py

# frontTweets
cd frontTweets && npx ng test --watch=false --browsers=ChromeHeadless --include src/app/ai-summary
```

> El Python local es 3.8 y el código usa `zoneinfo`, así que las pruebas deben correr con 3.10 (por ejemplo `uv venv -p 3.10`).

---

## 14. Guía de diagnóstico

```bash
gcloud auth login
# Logs de resúmenes (ambos servicios)
gcloud logging read 'resource.type="cloud_run_revision" AND textPayload:"[summaries]"' \
  --freshness=1d --limit=50 --format='value(timestamp,resource.labels.service_name,textPayload)'
# Variable en netvoraback
gcloud run services describe netvoraback --region europe-west1 --format=yaml | grep -A1 INGEST_SERVICE_URL
```

| Línea de log / síntoma | Acción |
|---|---|
| `falta INGEST_SERVICE_URL` | Definir la variable en netvoraback |
| `ingest_error=GEMINI_CONFIGURATION` | Revisar `GEMINI_API_KEY` y `GEMINI_SUMMARY_MODEL` |
| `ingest_error=GEMINI_BILLING` | Activar la facturación del proyecto de Gemini |
| `ingest_error=GEMINI_QUOTA` | Esperar o aumentar la cuota |
| `ingest_error=EXECUTION_LIMIT` | Subir `SUMMARY_HTTP_MAX_SECONDS` y el timeout de tweets; `min-instances=1` |
| `http=504 SUMMARY_SERVICE_TIMEOUT` | Arranque en frío o Gemini lento → `min-instances`, revisar `GEMINI_SUMMARY_TIMEOUT` |
| `http=502 ... tipo=...` | ingestData caído, privado (403 sin token) o URL incorrecta |
| `respuesta_de_ingest_no_coincide` | Normalización de filtros distinta entre tweets e ingestData |
| `NO_SOURCES` (422) | El periodo no tiene tweets ni artículos resumidos → ejecutar `GET /summaries/articles` |
| 503 sin ninguna línea `[summaries]` | Lo devuelve Cloud Run: revisar el arranque del contenedor |

---

## 15. Pendientes y recomendaciones

1. **Guardar en git** `frontTweets/src/app/ai-summary/` y `services/summaries.service.ts` (hoy están sin rastrear) y hacer commit de los cambios y pruebas en los tres repos.
2. **`min-instances=1`** en ingestData para evitar timeouts por arranque en frío.
3. **Confirmar el modelo** `GEMINI_SUMMARY_MODEL` y fijarlo explícitamente en Cloud Run.
4. **Programar** `GET /summaries/articles` (por ejemplo con Cloud Scheduler) para que haya artículos resumidos; sin ellos, los resúmenes consolidados tienen menos evidencia.
5. **Un solo módulo** para la normalización de filtros y el `scope_hash`, compartido entre tweets e ingestData, o una prueba que compare ambos para evitar que se desalineen.
6. **Generación asíncrona** (opcional): si los periodos grandes siguen acercándose a 45 s, pasar a un modelo de "encolar y consultar".

---

## 16. Generación a pedido (2026-11-30)

### 16.1 Resumen de la noticia ("Ver resumen de la noticia")

Antes solo se mostraba lo que el job `GET /summaries/articles` había resumido. Ahora, al abrir el botón:

```
front  POST /summaries/article {tweetid, generate:true}
tweets  lee web_articles del tweet → si todo está READY responde al instante
        si hay alguno PENDING (o el tweet aún no tiene noticias registradas):
          POST {INGEST_SERVICE_URL}/summaries/tweet_articles {tweetid}   (timeout 5/55)
ingestData summarize_tweet_articles():
          GET_LOCK netvora_tweet_articles_<id> → _register_links del tweet
          → scraping inmediato (≤ 3 noticias, ≤ 20 s, mismas reglas que el job)
          → _summarize_batch(article_ids=…) con Gemini (resto del presupuesto de 45 s)
tweets  vuelve a leer y responde {articles[], generated, generation_error}
```

Cada artículo trae `state`: `READY` | `PENDING` | `UNAVAILABLE` (+ `unavailable_reason`: `ROBOTS_DISALLOWED`, `PAGE_BLOCKED`, `NOT_HTML`, `INSUFFICIENT_CONTENT`…). Solo se llama a ingestData si hay algo `PENDING`, así que los artículos bloqueados no gastan llamadas.

### 16.2 Resumen consolidado en Categoría y Tópicos

`<app-ai-summary [autoGenerate]="true">`: si la lectura devuelve `SUMMARY_NOT_FOUND` y el alcance es `CATEGORY` o `TOPIC`, se genera sin pulsar el botón. Los alcances `CUSTOM` (búsqueda o medios elegidos) mantienen el botón para no generar un resumen por cada cambio de filtro.

### 16.3 Prioridad

Los jobs de scraping y de resúmenes de artículos procesan ahora los artículos **más recientes primero** (`ORDER BY article_id DESC`).
