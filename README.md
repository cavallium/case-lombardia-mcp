# `case-lombardia-mcp`

Server MCP (Model Context Protocol) **unico e unificato** per la ricerca immobiliare, la due diligence catastale/OMI/idrogeologica/sismica, l'analisi geospaziale e la valutazione quantitativa di immobili in **Lombardia** (tutte le 12 province: `BG, BS, CO, CR, LC, LO, MB, MI, MN, PV, SO, VA`).

Funziona **out-of-the-box con zero chiavi API** grazie a fonti istituzionali aperte (Agenzia delle Entrate, Regione Lombardia, ISPRA, DPC, INGV), OpenStreetMap (Nominatim, Overpass, Valhalla FOSSGIS / FOSSGIS OSRM), Open-Meteo e Subito.it. Eventuali credenziali opzionali (`GOOGLE_MAPS_API_KEY`, `IDEALISTA_API_KEY`/`IDEALISTA_API_SECRET`, `APIFY_TOKEN`) potenziano singole capacità senza essere mai obbligatorie.

---

## Architettura

```text
                       ┌────────────────────────────┐
                       │   MCP Client (stdio)       │
                       └─────────────┬──────────────┘
                                     │
                       ┌─────────────▼──────────────┐
                       │  server.py (18 MCP tools)  │
                       │      orchestrator.py       │
                       └──┬──────┬──────┬───────┬───┘
                          │      │      │       │
        ┌─────────────────▼┐ ┌───▼────┐ ┌▼────┐ ┌▼────────────────┐
        │     portals/     │ │territo-│ │maps/│ │  intelligence/  │
        │ Subito, Immob.,  │ │ rial/  │ │ OSM │ │ Normalizer,     │
        │ Idealista, Casa, │ │Catasto │ │Open │ │ Dedup, RedFlags,│
        │ Offline Importer │ │OMI,Hyd │ │Meteo│ │ APE/EPBD, TCO,  │
        │                  │ │Seismic │ │GMaps│ │ Scoring, Short. │
        └─────────┬────────┘ └───┬────┘ └──┬──┘ └────────┬────────┘
                  └──────────────┴────┬────┴─────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │  Core: config, lombardia,   │
                       │  geo_math (pure-Python),    │
                       │  models (Pydantic v2),      │
                       │  db.py (SQLite WAL 11 tbl), │
                       │  http_client.py (redacted)  │
                       └─────────────────────────────┘
```

- **Zero dipendenze geospaziali C/GDAL (pyproj/shapely/GDAL):** proiezione WGS84↔UTM32N (`EPSG:32632`) e point-in-polygon ray-casting interamente in Python puro (`geo_math.py`), compatibile con Python `>=3.11` (incluso Python 3.13/3.14).
- **Persistenza SQLite WAL (`db.py`):** 11 tabelle canoniche (`property_clusters`, `listings`, `listing_snapshots`, `cluster_matches`, `buyer_profiles`, `shortlist_items`, `dataset_meta`, `seismic_comuni`, `omi_zones`, `omi_quotations`, `api_cache`) con lock asincrono `BEGIN IMMEDIATE`, single-flight dataset bootstrap e cache FIFO unificata.
- **Compliance & Sicurezza:** richieste HTTP rigorosamente oneste (nessun bypass CAPTCHA/DataDome/Cloudflare), redazione centralizzata dei segreti in `http_client.py`, `import_listings` offline-first (con unica eccezione allowlisted `source_type="subito_urn"` verso Subito Hades API; nessun fetch di URL arbitrari) con confinamento opzionale in `CASE_LOMBARDIA_IMPORT_DIR` (max 15 MiB, solo `.html`/`.htm`/`.json`).

---

## Esclusioni esplicite di perimetro

Per mantenere separazione netta tra server MCP dedicati, `case-lombardia-mcp` **esclude intenzionalmente**:

1. **Copertura Fibra / Banda Ultralarga (FTTH/FTTC/FWA, AGCOM, Infratel BUL, Open Fiber, FiberCop):** gestita dal server dedicato **`fibra-italia-mcp`**.
2. **Trasporto Pubblico Locale Lombardia (TPL, GTFS/GTFS-RT, ATM, Trenord, bus, metro, traghetti, routing `transit`):** gestito dal server dedicato **`tpl-lombardia-mcp`**. I tool di routing (`maps_commute_matrix`, `property_full_dossier` e `pro_score_and_rank`) supportano esclusivamente `drive`, `bike` e `walk`, rigettando incondizionatamente `transit` con un errore che rimanda a `tpl-lombardia-mcp`.

---

## I 18 Tool MCP Esposti

> Per il riferimento completo di **parametri, tipi, default, enum ammessi, campi di risposta e contratti di errore** di tutti i 18 tool consulta **[`docs/tools.md`](docs/tools.md)**.

| # | Tool | Dominio | Descrizione sintetica |
|---|---|---|---|
| 1 | `search_listings` | Portali + Pro | Ricerca multi-portale (`subito`, `immobiliare`, `idealista`, `casa`) con `portal_status` trasparente, deep-link pre-filtrati, auto-ingest SQLite (con `listings` idratati dal DB), deduplicazione e red-flag NLP. |
| 2 | `inspect_tracked_properties` | Portali + Pro | Ispezione di un URN Subito live (auto-ingested) o di un annuncio/cluster in SQLite, storico ribassi prezzo (`price_drops`), spread multi-agenzia attivi (`price_spreads`), possibili duplicati, relisting e `mark_removed`, con supporto completo dei filtri su tutti i sub-action. |
| 3 | `import_listings` | Portali + Pro | Import offline da HTML/JSON salvati, dati manuali, directory confinata `CASE_LOMBARDIA_IMPORT_DIR`, parser URL offline o URN Subito allowlisted. Zero fetch arbitrari. |
| 4 | `resolve_portal_location` | Portali | Risolve province lombarde, comuni Subito (ISTAT) e 18 zone di Milano, `idComune`/macrozone Immobiliare e genera deep-link canonici per tutti e 4 i portali (`property_type` tipizzato come `SearchPropertyType`). |
| 5 | `catasto_lookup_parcel` | Territorio | Foglio, particella e codice Belfiore da AdE INSPIRE WMS 1.3.0 (`EPSG:6706`, retry 5 m da strada, URL `GetMap` PNG) arricchito con poligono/area/qualità Regione Lombardia `catastoRL` (Layer 16, Layer 17 per PV/SO) e flag `geometry_stale_or_split`. |
| 6 | `omi_get_valuation` | Territorio | Fasce OMI 2026/1 (€/m² compravendita e locazione) con point-in-polygon su 11 province OMI (`MB -> MI`), validazione `semestre`/`destinazione` (alias `Terziario`/`Produttivo`), `fair_price_ratio` tarato su `contract_type` (`sale` vs `rent`) e fallback Milano CKAN + AdE `geopoi_omi`. |
| 7 | `hazard_assessment` | Territorio | Pericolosità idrogeologica (ISPRA IdroGEO v3.3.1 + RL `attestato_territorio_master` con PGRA, PAI, IFFI, Classe fattibilità geologica e fallback ISPRA WMS) e sismica (seed DPC Maggio 2025 su 1.502 comuni + RL `peric_sismica` `ag` puntuale). |
| 8 | `maps_geocode` | Mappe | Geocoding diretto e inverso in Lombardia (`limit <= 50`; Google Geocoding → Nominatim con viewbox dinamico Lombardia/confine su `allow_border_override`, rate limit 1.1s e fix precedenza Milano/Rodano). |
| 9 | `maps_neighborhood_audit` | Mappe | Audit servizi/rumore/criticità di quartiere (Overpass 4-mirror failover con budget 14s + Google Places opzionale con `include_ratings` → `rated_places`) + corridoi dei 5 aeroporti lombardi (`LIN`, `MXP`, `BGY`, `VBS`, `LIMB`) → `quietness_score` e `walkability_score` 0–100. |
| 10 | `maps_commute_matrix` | Mappe | Tempi e distanze multi-POI solo per **`drive`, `bike`, `walk`** (Google Routes v2 → Valhalla FOSSGIS → FOSSGIS OSRM). Rigetta `transit` (`tpl-lombardia-mcp`). |
| 11 | `maps_environment_check` | Mappe | Qualità aria (Google AQ → Open-Meteo CAMS + nota inversione Pianura Padana), irraggiamento solare, elevazione DEM, metadati Street View con `GOOGLE_MAPS_API_KEY` (altrimenti deep-link) e Radon RL `PRIM` (opzionale). |
| 12 | `pro_analyze_listing_risks` | Intelligence | NLP deterministico su 15 red-flag italiani con negazione limitata alla clausola e parametro `contract_type` (`sale`/`rent`, aggregato su tutti gli annunci attivi quando si passa `cluster_id`) + audit energetico APE / Direttiva EU EPBD 2024/1275 per Zona Climatica E (pianura) e F (`SO`). |
| 13 | `pro_calculate_tco_mortgage` | Intelligence | Costi rogito (Registro 2%/9% su 115,5x/126x rendita vs IVA 4%/10%/22%, agenzia, notaio, imposta sostitutiva), registro locazioni DPR 131/1986 ricorrente, ammortamento francese (sicuro per `base_tan_pct=0`), stress test `+50..+300 bps` (DTI/LTV), TCO 1/5/10 anni e buy-vs-rent con `equity_opportunity_rate_pct`. |
| 14 | `pro_buyer_profile` | Intelligence | CRUD profili acquirente/affittuario con validazione completa di dealbreaker hard, pesi soft, POI di pendolarismo e contesto finanziario (restituisce `found: false, ephemeral_default: true` se il profilo di default non è ancora salvato in SQLite). |
| 15 | `pro_score_and_rank` | Intelligence | Valutazione deterministica on-demand (0–100 con shrinkage neutro per dimensioni mancanti, `limit <= 500`) e ranking dei cluster attivi tracciati contro un profilo acquirente, con validazione incondizionata di `commute_mode`, motivazioni hard-rule e scomposizione dei subscore. |
| 16 | `pro_shortlist` | Intelligence | Gestione shortlist (`shortlisted`, `contacted`, `visited`, `offer_made`, `rejected`, `archived`), valutazioni 1–5, note e checklist italiana di due diligence per la visita. |
| 17 | `property_full_dossier` | Orchestrator | DAG concorrente a 3 stadi: risoluzione coordinate (con precedenza a `address` esplicito prima delle coordinate di cluster) → 7 branch paralleli con timeout dedicati (`catasto` 12s, `omi` 12s, `hydro` 12s, `seismic` 10s, `neighborhood` 16s, `environment` 12s, `commute` 12s) → sintesi rischi multi-annuncio, TCO (con fallback a `profile.financial_ctx`), punteggio e degrado parziale controllato. |
| 18 | `system_status_and_sync` | Operativo | Stato provider attivi, flag booleani per tutte le 10 env var (mai valori!), matrice capacità, statistiche SQLite/`api_cache` e sincronizzazione manuale OMI/sismica con pulizia cache scaduta (`expired_cache_purged`). |

---

## Configurazione: Zero-Key di Default vs Upgrade Opzionali

Tutte le funzionalità core operano **senza alcuna chiave API**. `case-lombardia-mcp` legge esclusivamente le variabili d'ambiente del processo (`os.environ`) e **non** carica automaticamente file `.env`: per abilitare upgrade opzionali, imposta le variabili nel blocco `env` del client MCP o nella shell, oppure copia `.env.example` in `.env` (mai committato) e passalo esplicitamente tramite `uv run --env-file .env`:

| Variabile | Default (Zero-Key) | Effetto se configurata |
|---|---|---|
| `CASE_LOMBARDIA_DB_PATH` | `~/.local/share/case-lombardia-mcp/case_lombardia.db` | Percorso personalizzato del database SQLite WAL. |
| `CASE_LOMBARDIA_IMPORT_DIR` | Disabilitato | Directory confinata consentita per `import_listings(source_type="file")`. |
| `GOOGLE_MAPS_API_KEY` | Nominatim / Overpass / Valhalla / Open-Meteo | Attiva Google Geocoding, Places Nearby v1 (incluso `rated_places` con `include_ratings=true`), Routes v2 (con traffico su `drive`), Air Quality, Solar, Elevation e Street View Metadata, con fallback automatico a OSM/Open-Meteo, o deep-link per Street View. |
| `IDEALISTA_API_KEY` | Deep-link + import offline | Chiave OAuth2 per Official Idealista.it API v3.5 (usata insieme a `IDEALISTA_API_SECRET`). |
| `IDEALISTA_API_SECRET` | Deep-link + import offline | Segreto OAuth2 per Official Idealista.it API v3.5 (usato insieme a `IDEALISTA_API_KEY`). |
| `APIFY_TOKEN` | Deep-link + import offline | Abilita il client generico `ApifyActorClient` per Immobiliare / Idealista / Casa. |
| `APIFY_MAX_CHARGE_USD` | `0.50` | Tetto massimo finito positivo per singola chiamata Apify (`maxTotalChargeUsd`). |
| `IMMOBILIARE_APIFY_ACTOR` | `datascrapers~immobiliare-it-scraper` | Override actor Apify per Immobiliare.it. |
| `IDEALISTA_APIFY_ACTOR` | `igolaizola~idealista-scraper` | Override actor Apify per Idealista.it. |
| `CASA_APIFY_ACTOR` | `memo23~casa-it-scraper` | Override actor Apify per Casa.it. |

---

## Installazione e Configurazione Client MCP

### Requisiti
- Python `>=3.11`
- [`uv`](https://docs.astral.sh/uv/)

### Setup locale
```bash
cd /percorso/a/case-lombardia-mcp
uv sync
```

### Snippet per client MCP (Claude Desktop / Cursor / Antigravity / MCP Hosts)

```json
{
  "mcpServers": {
    "case-lombardia-mcp": {
      "command": "uv",
      "args": [
        "--directory",
        "/percorso/a/case-lombardia-mcp",
        "run",
        "case-lombardia-mcp"
      ],
      "env": {
        "CASE_LOMBARDIA_IMPORT_DIR": "/percorso/opzionale/import-annunci"
      }
    }
  }
}
```

> **Nota sui file `.env`:** `case-lombardia-mcp` legge le variabili d'ambiente del processo (`os.environ`) e **non** carica automaticamente `.env`. Se preferisci usare un file `.env` invece del blocco `env` del client MCP (o dell'ambiente shell), aggiungi `"--env-file", ".env"` subito dopo `"run"` in `args`, oppure avvia da terminale con:
> ```bash
> uv --directory /percorso/a/case-lombardia-mcp run --env-file .env case-lombardia-mcp
> ```

---

## Test e Qualità del Codice

```bash
# Type check (Mypy)
uv run mypy src

# Lint (Ruff)
uv run ruff check src tests

# Suite offline deterministica (default — nessun accesso di rete richiesto)
uv run pytest -v

# Suite live integration contro endpoint reali (Subito, Immobiliare geo, AdE, RL, ISPRA, OSM, Valhalla, Open-Meteo)
uv run pytest -v -m live
```

---

## Attribuzioni Dati Aperti e Fonti Ufficiali

Ogni risposta territoriale e geospaziale include automaticamente l'elenco deduplicato delle attribuzioni pertinenti:

- **Agenzia delle Entrate – Cartografia Catastale** (CC-BY 4.0)
- **Agenzia delle Entrate – Osservatorio del Mercato Immobiliare (OMI)** (CC-BY 4.0) e mirror open-data `omi-portale` (CC-BY 4.0)
- **Comune di Milano Open Data – Zone OMI** (CC-BY 4.0)
- **Regione Lombardia – Geoportale & Open Data** (`CatastoRL`, `Attestato Territorio`, `Pericolosità Sismica`, `PRIM` Radon, Socrata `c4xr-erjg` – CC0)
- **ISPRA – IdroGEO** (IFFI / PAI / PGRA)
- **Dipartimento della Protezione Civile – Classificazione Sismica (Maggio 2025)** (CC-BY 4.0)
- **INGV – MPS04** (CC-BY 4.0)
- **OpenStreetMap contributors** (ODbL) – Nominatim, Overpass, Valhalla FOSSGIS, FOSSGIS OSRM
- **Open-Meteo** (CC-BY 4.0)
- **Google Maps Platform** (solo quando `GOOGLE_MAPS_API_KEY` è configurata)

---

## Licenza

MIT
