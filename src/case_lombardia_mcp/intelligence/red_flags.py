"""Deterministic Italian real-estate red-flag NLP (clause-bounded) & APE/EPBD 2024/1275 engine."""

from __future__ import annotations

import re
from dataclasses import dataclass

from case_lombardia_mcp.intelligence.normalizer import normalize_ape_class
from case_lombardia_mcp.lombardia import get_climatic_zone
from case_lombardia_mcp.models import (
    ApeAssessment,
    ContractType,
    Listing,
    RedFlag,
    RedFlagSeverity,
    RiskAnalysisResult,
    merge_red_flags,
)
from case_lombardia_mcp.shared_utils import validate_finite_float, validate_positive_float

# Clause delimiters: strictly bound negation scope to the current clause (DC-11)
# Protect decimal commas/thousands dots and common Italian abbreviations (mq., m2., n., nr., p.,
# ca., c.a., cat., p.zza., s.r.l., r.g.e., art., rif.) so phrases never split mid-expression.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:"
    r"[;:\n!?]"
    r"|(?!(?<=\d),(?=\d)),"
    r"|(?!(?<=\d)\.(?=\d))"
    r"(?!(?<=\bc)\.a\b)"
    r"(?!(?<=\bs)\.r\.l\b)"
    r"(?!(?<=\bs\.r)\.l\b)"
    r"(?!(?<=\br)\.g\.e\b)"
    r"(?!(?<=\br\.g)\.e\b)"
    r"(?<!\b[np])"
    r"(?<!\b(?:mq|m2|nr|ca))"
    r"(?<!\b(?:cat|art|rif|c\.a))"
    r"(?<!\b(?:p\.zza|s\.r\.l|r\.g\.e))"
    r"\."
    r")+|\b(?:ma|per[oò]|tuttavia|mentre|bens[iì])\b",
    re.IGNORECASE,
)

# Tight immediate prefix negation right before the matched trigger inside the SAME clause
_IMMEDIATE_NEGATION_RE = re.compile(
    r"(?:^|\s)(?:non(?:\s+(?:e|è|sono|ci\s+sono|risulta|risultano|piu|più|ha|presenta|e'|è'))?"
    r"|no|senza|mai|nessun[oa]?|privo\s+di|priva\s+di|esclus[oaie])\s+(?:un['’]?\s+|una\s+|il\s+|la\s+|lo\s+)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _RedFlagRule:
    code: str
    category: str
    severity: RedFlagSeverity
    score_penalty: float
    buyer_advice: str
    triggers: tuple[re.Pattern[str], ...]
    clause_negations: tuple[re.Pattern[str], ...] = ()
    allow_immediate_negation: bool = True


def _compile(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


_RED_FLAG_RULES: tuple[_RedFlagRule, ...] = (
    # --- CRITICAL ---
    _RedFlagRule(
        code="NUDA_PROPRIETA",
        category="legal",
        severity="CRITICAL",
        score_penalty=40.0,
        buyer_advice=(
            "Nuda proprietà / usufrutto: non ottieni il possesso dell'immobile fino al decesso "
            "dell'usufruttuario; non utilizzabile per uso abitativo immediato."
        ),
        triggers=_compile(r"\bnuda\s+propriet[aà]\b", r"\busufrutt\w*\b"),
        clause_negations=_compile(
            r"\bnon\s+(?:e|è|si\s+tratta\s+di)\s+(?:una\s+)?nuda\s+propriet[aà]\b",
            r"\bno\s+nuda\s+propriet[aà]\b",
            r"\bsenza\s+usufrutt\w*\b",
        ),
    ),
    _RedFlagRule(
        code="ASTA_GIUDIZIARIA",
        category="legal",
        severity="CRITICAL",
        score_penalty=40.0,
        buyer_advice=(
            "Asta giudiziaria / esecuzione immobiliare: niente mutuo standard pre-approvato, "
            "nessuna garanzia per vizi, possibili costi occulti di liberazione o sanatoria."
        ),
        triggers=_compile(
            r"\basta\s+giudiziaria\b",
            r"\besecuzione\s+immobiliare\b",
            r"\bvendita\s+(?:giudiziaria|forzata|senza\s+incanto|con\s+incanto)\b",
            r"\b(?:vendita\s+(?:giudiziaria|forzata|senza\s+incanto|con\s+incanto)|procedura\s+esecutiva|decreto\s+di\s+trasferimento|lotto\s+(?:unico|\d+)|r\.?\s*g\.?\s*e\.?|falliment\w*|esecuzion[ei]\s+immobiliar[ei]|delegato\s+alla\s+vendita|custode\s+giudiziario|giudice\s+dell['’]esecuzione)\b.{0,40}\btribunale\b",
            r"\btribunale\b.{0,40}\b(?:vendita\s+(?:giudiziaria|forzata|senza\s+incanto|con\s+incanto)|procedura\s+esecutiva|decreto\s+di\s+trasferimento|lotto\s+(?:unico|\d+)|r\.?\s*g\.?\s*e\.?|falliment\w*|esecuzion[ei]|delegato\s+alla\s+vendita|custode\s+giudiziario|giudice\s+dell['’]esecuzione|asta)\b",
            r"\bofferta\s+minima\b",
            r"\bsaldo\s+e\s+stralcio\b",
            r"\bprezzo\s+base\s+d['’]asta\b",
            r"\bbase\s+d['’]asta\b",
            r"\bvendita\s+all['’]asta\b",
            r"\ball['’]asta\b",
            r"\basta\s+(?:immobiliare|telematica|sincrona|asincrona|senza\s+incanto|con\s+incanto)\b",
            r"\bdata\s+(?:dell['’])?asta\b",
            r"\bin\s+asta\b",
        ),
        clause_negations=_compile(
            r"\bno\s+asta\b",
            r"\bnon\s+(?:e|è)\s+(?:un['’]?\s*)?asta\b",
            r"\bsenza\s+asta\b",
            r"\bfuori\s+asta\b",
        ),
    ),
    _RedFlagRule(
        code="NON_RESIDENTIAL_CAT",
        category="catasto",
        severity="CRITICAL",
        score_penalty=40.0,
        buyer_advice=(
            "Categoria catastale non residenziale (A/10, C/2, C/3, C/6) o cambio d'uso richiesto: "
            "niente agevolazioni prima casa, impossibile prendere residenza, conversione spesso "
            "bloccata da PGT/regolamento edilizio o altezze ASL."
        ),
        triggers=_compile(
            r"\bA\s*/\s*10\b",
            r"(?-i:\bA10\b)",
            r"\b(?:cat(?:egoria)?\.?|accatastat[oa](?:\s+come)?)\s*A\s*/?\s*10\b",
            r"\bC/[236]\b",
            r"\bcat(?:egoria)?\.?\s*C\s*/?\s*[236]\b",
            r"\buso\s+ufficio\b",
            r"\baccatastat[oa]\s+(?:come\s+)?(?:ufficio|laboratorio|magazzino|cantina|deposito|negozio)\b",
            r"\bcambio\s+di\s+destinazione\b",
        ),
        clause_negations=_compile(
            r"\bnon\s+(?:e|è)\s+(?:un\s+)?A\s*/?\s*10\b",
            r"\bno\s+A\s*/?\s*10\b",
            r"\bnon\s+uso\s+ufficio\b",
            r"\bcambio\s+di\s+destinazione\s+(?:gia|già)\s+(?:eseguito|effettuato|approvato|completato)\b",
        ),
    ),
    _RedFlagRule(
        code="OCCUPATO_A_REDDITO",
        category="occupancy",
        severity="CRITICAL",
        score_penalty=35.0,
        buyer_advice=(
            "Immobile locato/occupato a reddito: presente inquilino con contratto in essere (4+4 o 3+2); "
            "verifica data scadenza, canone e rischi di rilascio prima di fare offerte."
        ),
        triggers=_compile(
            r"\blocat[oa]\b",
            r"\baffittat[oa]\b",
            r"\ba\s+reddito\b",
            r"\bottimo\s+investimento.{0,40}\binquilin\w*",
            r"\boccupat[oa]\b",
            r"\bcon\s+contratto\s+di\s+locazione\b",
            r"\bcon\s+inquilin\w*\b",
        ),
        clause_negations=_compile(
            r"\bnon\s+(?:e\s+|è\s+)?(?:piu\s+|più\s+)?(?:locat[oa]|affittat[oa]|occupat[oa])\b",
            r"\bmai\s+(?:locat[oa]|affittat[oa]|occupat[oa])\b",
            r"\bsenza\s+inquilin\w*\b",
            r"\bno\s+inquilin\w*\b",
            r"\bliber[oa]\s+(?:subito|al\s+rogito|da\s+subito|immediatamente)\b",
            r"\b(?:da|per)\s+mettere\s+a\s+reddito\b",
            r"\bmessa\s+a\s+reddito\b",
            r"\bper\s+essere\s+mess[oa]\s+a\s+reddito\b",
            r"\boccupat[oa]\s+da(?:l|lla|i|lle)?\s+propriet(?:ari[oaie]?|[aà])\b",
        ),
    ),
    _RedFlagRule(
        code="DIRITTO_SUPERFICIE",
        category="legal",
        severity="CRITICAL",
        score_penalty=35.0,
        buyer_advice=(
            "Diritto di superficie / edilizia convenzionata (PEEP): non possiedi la piena proprietà "
            "del terreno (concessione 99 anni) e il prezzo di rivendita può essere vincolato salvo "
            "affrancazione / riscatto comunale."
        ),
        triggers=_compile(
            r"\bdiritto\s+di\s+superficie\b",
            r"\bedilizia\s+convenzionata\b",
            r"\bPEEP\b",
            r"\baffrancazione\b",
            r"\bprezzo\s+massimo\s+di\s+cessione\b",
        ),
        clause_negations=_compile(
            r"\b(?:gia|già)\s+affrancat[oa]\b",
            r"\baffrancazione\s+(?:gia|già)\s+(?:eseguita|pagata|completata|effettuata)\b",
            r"\bnon\s+(?:in\s+)?diritto\s+di\s+superficie\b",
            r"\bno\s+edilizia\s+convenzionata\b",
            r"\bterreno\s+(?:gia|già)\s+riscattat[oa]\b",
            r"\b(?:gia|già)\s+riscattat[oa]\b",
        ),
    ),
    _RedFlagRule(
        code="ABUSO_AGIBILITA",
        category="legal",
        severity="CRITICAL",
        score_penalty=40.0,
        buyer_advice=(
            "Difformità catastali/urbanistiche o assenza di agibilità: il perito della banca può "
            "bloccare l'erogazione del mutuo fino a completa regolarizzazione a carico del venditore."
        ),
        triggers=_compile(
            r"\bda\s+sanare\b",
            r"\bdifformit[aà]\s+(?:catastal[ie]|urbanistic(?:a|he))\b",
            r"\bsenza\s+agibilit[aà]\b",
            r"\bpriv[oa]\s+di\s+(?:agibilit[aà]|abitabilit[aà]|conformit[aà])\b",
            r"\babuso\s+edilizio\b",
        ),
        clause_negations=_compile(
            r"\bnessun[ao]?\s+difformit[aà]\b",
            r"\bsenza\s+difformit[aà]\b",
            r"\bassenza\s+di\s+difformit[aà]\b",
            r"\bnon\s+(?:ci\s+sono|presenta)\s+difformit[aà]\b",
            r"\b(?:gia|già)\s+sanat[oa]\b",
        ),
    ),
    # --- HIGH ---
    _RedFlagRule(
        code="SEMINTERRATO_INTERRATO",
        category="building",
        severity="HIGH",
        score_penalty=22.0,
        buyer_advice=(
            "Piano seminterrato/interrato: rischio umidità, scarsa luce naturale, vulnerabilità "
            "ad allagamenti (critico vicino a Seveso/Olona/Lambro) e minore rivendibilità."
        ),
        triggers=_compile(
            r"\bseminterrat[oa]\b",
            r"\bpiano\s+interrato\b",
            r"\bsottostrada\b",
            r"\btaverna\s+abitabile\b",
        ),
        clause_negations=_compile(
            r"\b(?:cantin[ae]|box(?:\s+auto)?|garage|post[oi]\s+auto|autorimess[ae]|(?:locale\s+)?deposito|taverna(?!\s+abitabile))\s+"
            r"(?:(?:di\s+(?:propriet[aà]|pertinenza)|"
            r"di\s+(?:circa\s+|ca\.?\s+|c\.a\.?\s+)?\d+(?:[.,]\d+)?\s*(?:mq\.?|m2\.?|m²)|"
            r"n\.?\s*\d+|nr\.?\s*\d+|pertinenzial[ei]|privat[oaie]|singol[oa]|doppi[oa]|ampi[oa]|comod[oa])\s+)*"
            r"(?:(?:post[oaie]|ubicat[oaie]|sitat[oaie]|collocat[oaie])\s+)?(?:al\s+)?"
            r"(?:(?:piano|p\.)\s+)?(?:seminterrato|interrato)\b",
            r"\bnon\s+(?:e|è)\s+(?:un\s+)?seminterrat[oa]\b",
            r"\bno\s+seminterrat[oa]\b",
        ),
    ),
    _RedFlagRule(
        code="NO_ELEVATOR_HIGH_FLOOR",
        category="building",
        severity="HIGH",
        score_penalty=22.0,
        buyer_advice=(
            "Assenza di ascensore su piano medio-alto: forte penalizzazione su comfort e "
            "rivendibilità (soprattutto dal 3° piano in su); verifica fattibilità installazione futura."
        ),
        triggers=_compile(
            r"\bsenza\s+ascensore\b",
            r"\bpriv[oa]\s+di\s+ascensore\b",
            r"\bno\s+ascensore\b",
            r"\bmancanza\s+di\s+ascensore\b",
            r"\bnon\s+(?:(?:e|è)\s+)?(?:dotat[oa]|munit[oa]|servit[oa])\s+(?:di|da)\s+ascensore\b",
            r"\bascensore\s+(?:assente|non\s+presente|mancante)\b",
        ),
        clause_negations=_compile(
            r"\bcon\s+ascensore\b",
            r"(?<!non\s)(?<!non\sè\s)(?<!non\se\s)\bdotat[oa]\s+di\s+ascensore\b",
            r"(?<!non\s)(?<!non\sè\s)(?<!non\se\s)\bmunit[oa]\s+di\s+ascensore\b",
            r"(?<!non\s)(?<!non\sè\s)(?<!non\se\s)\bservit[oa]\s+(?:di|da)\s+ascensore\b",
            r"\bnon\s+senza\s+ascensore\b",
        ),
        allow_immediate_negation=False,
    ),
    _RedFlagRule(
        code="FULL_RENOVATION_EUPHEMISM",
        category="condition",
        severity="HIGH",
        score_penalty=20.0,
        buyer_advice=(
            "Eufemismo per ristrutturazione completa ('da personalizzare', 'stato originario', "
            "'da ristrutturare'): metti a budget €900–€1.600/m² in Lombardia oltre ai tempi di cantiere."
        ),
        triggers=_compile(
            r"\bda\s+personalizzare\b",
            r"\ballo\s+stato\s+originario\b",
            r"\bfiniture\s+originali\b",
            r"\bda\s+ristrutturare\b",
            r"\bda\s+rivedere\b",
            r"\bal\s+grezzo\b",
            r"\bcompletamente\s+da\s+rifare\b",
        ),
        clause_negations=_compile(
            r"\bnon\s+(?:e\s+|è\s+)?da\s+ristrutturare\b",
            r"\b(?:appena|completamente|finemente|recentemente)\s+ristrutturat[oa]\b",
        ),
    ),
    _RedFlagRule(
        code="QUOTA_INDIVISA",
        category="legal",
        severity="HIGH",
        score_penalty=28.0,
        buyer_advice=(
            "Quota indivisa / comproprietà / multiproprietà: stai acquistando solo una frazione "
            "dell'immobile — quasi sempre non mutuabile e giuridicamente rischioso."
        ),
        triggers=_compile(
            r"\bquota\s+indivisa\b",
            r"\bcompropriet[aà]\b",
            r"\bmultipropriet[aà]\b",
        ),
        clause_negations=_compile(
            r"\bnon\s+(?:e|è)\s+(?:una\s+)?(?:quota\s+indivisa|multipropriet[aà])\b",
            r"\bno\s+multipropriet[aà]\b",
        ),
    ),
    # --- MEDIUM ---
    _RedFlagRule(
        code="CENTRAL_HEATING",
        category="running_costs",
        severity="MEDIUM",
        score_penalty=8.0,
        buyer_advice=(
            "Riscaldamento centralizzato / teleriscaldamento: verifica presenza di termovalvole e "
            "contabilizzazione del calore e chiedi consuntivo reale delle spese condominiali."
        ),
        triggers=_compile(
            r"\briscaldamento\s+centralizzato\b",
            r"\bteleriscaldamento\b",
            r"\briscaldamento\s+condominiale\b",
        ),
        clause_negations=_compile(
            r"\bnon\s+centralizzato\b",
            r"\briscaldamento\s+autonomo\b",
        ),
    ),
    _RedFlagRule(
        code="RINGHIERA_BALLATOIO",
        category="building",
        severity="MEDIUM",
        score_penalty=10.0,
        buyer_advice=(
            "Casa di ringhiera / ballatoio ('vecchia Milano'): fascino storico ma verifica "
            "privacy/rumore sulle finestre affacciate sul ballatoio e aerazione del bagno."
        ),
        triggers=_compile(
            r"\bcasa\s+di\s+ringhiera\b",
            r"\bballatoio\b",
            r"\bvecchia\s+milano\b",
        ),
        clause_negations=_compile(
            r"\bnon\s+(?:e|è)\s+(?:una\s+)?casa\s+di\s+ringhiera\b",
            r"\bno\s+ringhiera\b",
            r"\bsenza\s+ballatoio\b",
        ),
    ),
    _RedFlagRule(
        code="BLIND_BATH_OR_DARK",
        category="livability",
        severity="MEDIUM",
        score_penalty=10.0,
        buyer_advice=(
            "Bagno cieco o esposizione sfavorevole (interna/cortile/nord/piano terra su strada): "
            "verifica luminosità reale in orari diversi, aerazione forzata e rumore stradale."
        ),
        triggers=_compile(
            r"\bbagno\s+cieco\b",
            r"\besposizione\s+interna\b",
            r"\baffaccio\s+(?:su\s+)?cortile\b",
            r"\bmonoesposizione\s+nord\b",
            r"\bpiano\s+terra\s+su\s+strada\b",
        ),
        clause_negations=(),
    ),
    _RedFlagRule(
        code="CONDO_WORKS_RISK",
        category="condo",
        severity="MEDIUM",
        score_penalty=12.0,
        buyer_advice=(
            "Possibili lavori straordinari condominiali (facciata/tetto/deliberati): richiedi "
            "i verbali di assemblea degli ultimi 2 anni — i lavori già deliberati prima del "
            "rogito restano per legge a carico del venditore salvo diverso accordo."
        ),
        triggers=_compile(
            r"\bfacciata\s+da\s+rifare\b",
            r"\btetto\s+da\s+rifare\b",
            r"\blavori\s+straordinari\b",
            r"\bspese\s+straordinarie\s+deliberat[ei]\b",
            r"\blavori\s+(?:condominiali\s+)?deliberat[ei]\b",
        ),
        clause_negations=_compile(
            r"\bnessun[oi]?\s+lavor[oi]\s+straordinari[oi]?\b",
            r"\bnon\s+(?:ci\s+sono|sono\s+(?:previsti|deliberati))\s+lavori\s+straordinari\b",
            r"\blavori\s+straordinari\s+non\s+(?:previsti|deliberati)\b",
            r"\blavori\s+straordinari\s+(?:gia|già)\s+(?:eseguiti|completati|pagati|saldati|a\s+carico\s+del\s+venditore)\b",
            r"\bfacciata\s+(?:appena|gia|già)\s+rifatta\b",
        ),
    ),
    # --- INFO ---
    _RedFlagRule(
        code="LONG_POSSESSION",
        category="timing",
        severity="INFO",
        score_penalty=5.0,
        buyer_advice=(
            "Consegna differita: valuta costi di affitto ponte e durata validità della delibera "
            "di mutuo (tipicamente 6 mesi)."
        ),
        triggers=_compile(
            r"\blibero\s+al\s+rogito\s+tra\s+\d+\s+mesi\b",
            r"\bdisponibile\s+dal\s+202[7-9]\b",
            r"\bdisponibile\s+dal\s+203\d\b",
            r"\bconsegna\s+(?:prevista\s+)?(?:nel\s+|a\s+)?202[7-9]\b",
            r"\blibero\s+tra\s+(?:[6-9]|1\d|2\d)\s+mesi\b",
        ),
        clause_negations=_compile(r"\bliber[oa]\s+subito\b"),
    ),
)


def _split_clauses_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split text into clauses bounded by punctuation and Italian adversative conjunctions."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for sep in _CLAUSE_SPLIT_RE.finditer(text):
        if sep.start() > pos:
            spans.append((pos, sep.start(), text[pos : sep.start()]))
        pos = sep.end()
    if pos < len(text):
        spans.append((pos, len(text), text[pos:]))
    return spans


# Tight local context checks for NON_RESIDENTIAL_CAT C/[26] appurtenance suppression
# Under DPR 131/1986 & L. 160/2019, only C/2, C/6 (and C/7) are residential pertinenze; C/3 is NEVER suppressed.
_C_CAT_MATCH_RE = re.compile(r"^(?:cat(?:egoria)?\.?\s*)?C\s*/?\s*[26]$", re.IGNORECASE)
_APPURTENANCE_NOUN_RE = re.compile(
    r"\b(?:box(?:\s+auto)?|garage|post[oi]\s+auto|cantin[ae]|pertinenz\w*|solai[oi]?|autorimess[ae])\b",
    re.IGNORECASE,
)
_ACCATASTATO_PREFIX_RE = re.compile(r"\b(?:accatastat[oa]|come)\b", re.IGNORECASE)
_APPURTENANCE_BOUNDARY_RE = re.compile(
    r"\b(?:con|e|ed|o|oppure|pi[uù])\b|\+|\b(?:cat(?:egoria)?\.?\s*)?C\s*/?\s*[236]\b",
    re.IGNORECASE,
)


def _is_appurtenance_c_cat_match(clause: str, match: re.Match[str]) -> bool:
    """Return True only when a specific C/[26] span clearly refers to a residential appurtenance."""
    if not _C_CAT_MATCH_RE.match(match.group(0)):
        return False
    raw_before = clause[max(0, match.start() - 40) : match.start()]
    local_before = _APPURTENANCE_BOUNDARY_RE.split(raw_before)[-1]
    if _ACCATASTATO_PREFIX_RE.search(local_before):
        return False
    raw_after = clause[match.end() : min(len(clause), match.end() + 25)]
    local_after = _APPURTENANCE_BOUNDARY_RE.split(raw_after)[0]
    return bool(
        _APPURTENANCE_NOUN_RE.search(local_before)
        or _APPURTENANCE_NOUN_RE.search(local_after)
    )


_BLIND_BATH_TRIGGER_RE = re.compile(r"^bagno\s+cieco$", re.IGNORECASE)
_BLIND_BATH_NEG_RE = re.compile(
    r"\b(?:bagno\s+finestrato|non\s+(?:e|è)\s+(?:un\s+)?bagno\s+cieco|no\s+bagno\s+cieco)\b",
    re.IGNORECASE,
)
_REV_SEMINTERRATO_AL_RE = re.compile(
    r"\bal\s+(?:(?:piano|p\.)\s+)?(?:seminterrato|interrato)\b",
    re.IGNORECASE,
)
_REV_SEMINTERRATO_AFTER_APPURT_RE = re.compile(
    r"^\s*(?:(?:troviamo|si\s+trova|si\s+trovano|[eè]\s+presente|sono\s+presenti|"
    r"vi\s+[eè]|c['’][eè]|abbiamo|presente|dispone\s+di|di|un['’]?|una|un|il|la|lo|i|gli|le|"
    r"ampi[oaie]|comod[oaie]|grande|piccol[oa]|singol[oa]|doppi[oa]|locale)\s+){0,6}"
    r"(?:cantin[ae]|box(?:\s+auto)?|garage|taverna(?!\s+abitabile)|deposito|post[oi]\s+auto|autorimess[ae])\b",
    re.IGNORECASE,
)
_RESIDENTIAL_UNIT_NOUN_RE = re.compile(
    r"\b(?:appartament\w*|bilocal\w*|trilocal\w*|quadrilocal\w*|monolocal\w*|pentalocal\w*|"
    r"alloggi\w*|abitazion\w*|loft|mansard\w*|immobile)\b",
    re.IGNORECASE,
)
_APPURT_INTRO_RE = re.compile(
    r"\b(?:completa(?:no)?\s+la\s+propriet[aà]|pertinenz\w*|dispone|annessa|anness[oi]|corredat[oa])\b",
    re.IGNORECASE,
)
_COMMON_AREA_COMPROPRIETA_RE = re.compile(
    r"\b(?:cortil[ei]|giardin[oi]|parti\s+comuni|spazi\s+comuni|"
    r"lastrico(?:\s+solare)?|terrazz[oi]\s+condominial[ei]|are[ae]\s+comun[ei])"
    r"(?:\s+\w+){0,4}\s+in\s+compropriet[aà]$",
    re.IGNORECASE,
)
_PERSONALIZZARE_TRIGGER_RE = re.compile(r"^da\s+personalizzare$", re.IGNORECASE)
_PERSONALIZZARE_FINITURE_GUARD_RE = re.compile(
    r"\bfiniture\s+da\s+personalizzare\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?;\n]+")
_NEW_BUILD_CAPITOLATO_RE = re.compile(
    r"\b(?:nuova\s+costruzione|capitolat[oi])\b",
    re.IGNORECASE,
)
_NEW_BUILD_NEG_OR_ADJ_PREFIX_RE = re.compile(
    r"(?:^|\s)(?:"
    r"non\s+(?:[eè]|e'|è'|si\s+tratta\s+di|sono|risulta|ha|presenta)"
    r"|no|senza|nessun[oa]?"
    r"|(?:vicin[oaie]|adiacent[ei]|accanto|di\s+fronte|fronte|presso|nei\s+pressi\s+di|a\s+pochi\s+passi\s+da)"
    r"(?:\s+(?:a|ad|al|alla|allo|ai|agli|alle|da|dal|dalla))?"
    r")\s+(?:un['’]?\s+|una\s+|un\s+|il\s+|la\s+|lo\s+|del\s+|della\s+|di\s+)?$",
    re.IGNORECASE,
)
_NEW_BUILD_ADJ_SUFFIX_RE = re.compile(
    r"^\s*(?:accanto|adiacent[ei]|vicin[oa]|di\s+fronte)\b",
    re.IGNORECASE,
)


def _split_sentences_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentence spans delimited by `[.!?;\n]+`."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for sep in _SENTENCE_SPLIT_RE.finditer(text):
        if sep.start() > pos:
            spans.append((pos, sep.start(), text[pos : sep.start()]))
        pos = sep.end()
    if pos < len(text):
        spans.append((pos, len(text), text[pos:]))
    return spans


def _has_affirmative_new_build_in_sentence(sentence: str) -> bool:
    """Return True if the sentence affirms a new-build or capitolato (excluding negated/adjacent refs)."""
    for nb_m in _NEW_BUILD_CAPITOLATO_RE.finditer(sentence):
        prefix = sentence[max(0, nb_m.start() - 48) : nb_m.start()]
        if _NEW_BUILD_NEG_OR_ADJ_PREFIX_RE.search(prefix):
            continue
        suffix = sentence[nb_m.end() : min(len(sentence), nb_m.end() + 24)]
        if _NEW_BUILD_ADJ_SUFFIX_RE.match(suffix):
            continue
        return True
    return False


def _is_seminterrato_reversed_appurtenance(clause: str, match: re.Match[str]) -> bool:
    """Return True when 'al piano seminterrato/interrato ... <appurtenance>' refers only to a cellar/garage."""
    if match.group(0).lower().startswith("taverna"):
        return False
    for al_m in _REV_SEMINTERRATO_AL_RE.finditer(clause):
        if al_m.start() <= match.start() <= al_m.end():
            prefix = clause[: al_m.start()]
            if _RESIDENTIAL_UNIT_NOUN_RE.search(prefix) and not _APPURT_INTRO_RE.search(prefix):
                return False
            after = clause[al_m.end() :]
            if _REV_SEMINTERRATO_AFTER_APPURT_RE.match(after):
                return True
    return False


def _is_common_area_comproprieta(clause: str, match: re.Match[str]) -> bool:
    """Return True when 'comproprietà' only refers to shared common areas (cortile, giardino, parti comuni, ...)."""
    if not match.group(0).lower().startswith("compropriet"):
        return False
    return bool(_COMMON_AREA_COMPROPRIETA_RE.search(clause[: match.end()]))


def _is_negated_in_clause(rule: _RedFlagRule, clause: str, local_start: int) -> bool:
    """Evaluate flag-specific and immediate-prefix negations strictly inside the current clause."""
    for neg_pat in rule.clause_negations:
        if neg_pat.search(clause):
            return True
    if rule.allow_immediate_negation:
        prefix = clause[max(0, local_start - 24) : local_start]
        if _IMMEDIATE_NEGATION_RE.search(prefix):
            return True
    return False


def _context_snippet(text: str, start: int, end: int, radius: int = 40) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return re.sub(r"\s+", " ", text[lo:hi]).strip()


def _elevator_severity_and_penalty(floor_num: float | None) -> tuple[RedFlagSeverity, float]:
    if floor_num is not None and floor_num >= 3.0:
        return "HIGH", 22.0
    if floor_num is not None and floor_num < 2.0:
        return "INFO", 4.0
    return "MEDIUM", 12.0


def detect_red_flags(
    *,
    title: str = "",
    description: str = "",
    floor_num: float | None = None,
    has_elevator: bool | None = None,
    heating_type: str | None = None,
    contract_type: ContractType | None = None,
) -> list[RedFlag]:
    """Run deterministic clause-bounded Italian red-flag & euphemism detection."""
    if floor_num is not None:
        floor_num = validate_finite_float("floor_num", floor_num)
    combined = " . ".join(part.strip() for part in (title, description) if part and part.strip())
    clauses = _split_clauses_with_spans(combined) if combined else []
    sentences = _split_sentences_with_spans(combined) if combined else []

    def _sentence_for_offset(offset: int) -> str:
        for s_start, s_end, sent in sentences:
            if s_start <= offset < s_end:
                return sent
        return ""

    findings: dict[str, RedFlag] = {}

    for rule in _RED_FLAG_RULES:
        if rule.code == "OCCUPATO_A_REDDITO" and contract_type == "rent":
            continue
        matched: RedFlag | None = None
        for c_start, _c_end, clause in clauses:
            for trig in rule.triggers:
                for m in trig.finditer(clause):
                    if _is_negated_in_clause(rule, clause, m.start()):
                        continue
                    if rule.code == "NON_RESIDENTIAL_CAT" and _is_appurtenance_c_cat_match(
                        clause, m
                    ):
                        continue
                    if (
                        rule.code == "BLIND_BATH_OR_DARK"
                        and _BLIND_BATH_TRIGGER_RE.match(m.group(0))
                        and _BLIND_BATH_NEG_RE.search(clause)
                    ):
                        continue
                    if (
                        rule.code == "SEMINTERRATO_INTERRATO"
                        and _is_seminterrato_reversed_appurtenance(clause, m)
                    ):
                        continue
                    if rule.code == "QUOTA_INDIVISA" and _is_common_area_comproprieta(clause, m):
                        continue
                    if (
                        rule.code == "FULL_RENOVATION_EUPHEMISM"
                        and _PERSONALIZZARE_TRIGGER_RE.match(m.group(0))
                        and (
                            _PERSONALIZZARE_FINITURE_GUARD_RE.search(clause)
                            or _has_affirmative_new_build_in_sentence(
                                _sentence_for_offset(c_start + m.start())
                            )
                        )
                    ):
                        continue
                    severity = rule.severity
                    penalty = rule.score_penalty
                    if rule.code == "NO_ELEVATOR_HIGH_FLOOR":
                        severity, penalty = _elevator_severity_and_penalty(floor_num)
                    abs_start = c_start + m.start()
                    abs_end = c_start + m.end()
                    matched = RedFlag(
                        code=rule.code,
                        category=rule.category,
                        severity=severity,
                        matched_phrase=m.group(0),
                        context_snippet=_context_snippet(combined, abs_start, abs_end),
                        buyer_advice=rule.buyer_advice,
                        score_penalty=penalty,
                    )
                    break
                if matched is not None:
                    break
            if matched is not None:
                break
        if matched is not None:
            findings[rule.code] = matched

    # Structured-field fallbacks (when portal structured fields reveal risk even if text omits it)
    if "SEMINTERRATO_INTERRATO" not in findings and floor_num is not None and floor_num < 0:
        findings["SEMINTERRATO_INTERRATO"] = RedFlag(
            code="SEMINTERRATO_INTERRATO",
            category="building",
            severity="HIGH",
            matched_phrase=f"floor_num={floor_num}",
            context_snippet=f"Structured floor_num={floor_num}",
            buyer_advice=(
                "Piano seminterrato/interrato da campo strutturato: verifica umidità, luce "
                "naturale, abitabilità e rischio allagamenti."
            ),
            score_penalty=22.0,
        )

    if (
        "NO_ELEVATOR_HIGH_FLOOR" not in findings
        and has_elevator is False
        and floor_num is not None
        and floor_num >= 2.0
    ):
        sev, pen = _elevator_severity_and_penalty(floor_num)
        findings["NO_ELEVATOR_HIGH_FLOOR"] = RedFlag(
            code="NO_ELEVATOR_HIGH_FLOOR",
            category="building",
            severity=sev,
            matched_phrase=f"has_elevator=False, floor={floor_num:g}",
            context_snippet=f"Structured floor={floor_num:g} without elevator",
            buyer_advice=(
                "Assenza di ascensore su piano medio-alto: forte penalizzazione su comfort e "
                "rivendibilità (soprattutto dal 3° piano in su)."
            ),
            score_penalty=pen,
        )

    if "CENTRAL_HEATING" not in findings and heating_type:
        h_low = re.sub(r"\s+", " ", heating_type.strip().lower())
        if ("central" in h_low and "non central" not in h_low) or (
            "teleriscald" in h_low and "non teleriscald" not in h_low
        ):
            findings["CENTRAL_HEATING"] = RedFlag(
                code="CENTRAL_HEATING",
                category="running_costs",
                severity="MEDIUM",
                matched_phrase=heating_type,
                context_snippet=f"Structured heating_type={heating_type}",
                buyer_advice=(
                    "Riscaldamento centralizzato / teleriscaldamento: verifica contabilizzazione "
                    "del calore, termovalvole e spese condominiali annue effettive."
                ),
                score_penalty=8.0,
            )

    return merge_red_flags(findings.values())


# ---------------------------------------------------------------------
# APE & EU EPBD (Directive 2024/1275) Lombardia Zone E / Zone F Engine
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class _ApeZoneEProfile:
    epgl_range: tuple[float, float]
    cost_m2_yr: tuple[float, float]
    risk_tier: str
    mutuo_green: bool
    retrofit_eur: tuple[float, float]


_APE_ZONE_E_TABLE: dict[str, _ApeZoneEProfile] = {
    "A4": _ApeZoneEProfile((15.0, 35.0), (4.0, 5.5), "COMPLIANT_FUTUREPROOF", True, (0.0, 0.0)),
    "A3": _ApeZoneEProfile((35.0, 50.0), (5.0, 6.5), "COMPLIANT_FUTUREPROOF", True, (0.0, 0.0)),
    "A2": _ApeZoneEProfile((50.0, 65.0), (6.0, 7.5), "COMPLIANT_FUTUREPROOF", True, (0.0, 0.0)),
    "A1": _ApeZoneEProfile((65.0, 80.0), (7.0, 8.5), "COMPLIANT_FUTUREPROOF", True, (0.0, 0.0)),
    "B": _ApeZoneEProfile((80.0, 100.0), (8.0, 11.0), "LOW_RISK", True, (0.0, 0.0)),
    "C": _ApeZoneEProfile((100.0, 120.0), (11.0, 15.0), "LOW_TO_MODERATE", False, (5_000.0, 10_000.0)),
    "D": _ApeZoneEProfile((120.0, 160.0), (15.0, 20.0), "MODERATE", False, (12_000.0, 25_000.0)),
    "E": _ApeZoneEProfile((160.0, 200.0), (20.0, 26.0), "ELEVATED", False, (20_000.0, 40_000.0)),
    "F": _ApeZoneEProfile((200.0, 260.0), (26.0, 34.0), "HIGH_43PCT_WORST_STOCK", False, (30_000.0, 55_000.0)),
    "G": _ApeZoneEProfile((260.0, 360.0), (34.0, 48.0), "CRITICAL_43PCT_WORST_STOCK", False, (40_000.0, 75_000.0)),
}

_ZONE_F_COST_MULTIPLIER = 1.25
_ZONE_F_EPGL_MULTIPLIER = 1.15


def assess_ape_epbd(
    ape_class: str | None,
    *,
    provincia: str | None = None,
    sqm: float | None = None,
) -> ApeAssessment:
    """Assess Italian APE class & EU EPBD 2024/1275 compliance for Lombardia Zone E or F."""
    if sqm is not None:
        sqm = validate_positive_float("sqm", sqm)
    climatic_zone = get_climatic_zone(provincia)
    norm_ape = normalize_ape_class(ape_class)

    notes: list[str] = [
        (
            "EU EPBD 2024/1275 ('Direttiva Case Green'): nessun divieto automatico di vendita "
            "o affitto per singoli immobili F/G; l'Italia deve ridurre i consumi medi residenziali "
            "di >=16% entro il 2030 e 20-22% entro il 2035 (>=55% dai peggiori 43% degli edifici)."
        ),
        "Sussidi pubblici per caldaie a gas standalone terminati nel 2025; phase-out previsto 2040.",
    ]
    if climatic_zone == "F":
        notes.append(
            "Zona Climatica F (Sondrio / valli alpine): nessun limite stagionale di accensione "
            "riscaldamento — costi energetici stimati +25% rispetto alla Zona E."
        )
    else:
        notes.append(
            "Zona Climatica E (Lombardia pianura/colline): stagione termica 15 ott – 15 apr "
            "(fino a 14h/giorno)."
        )

    if norm_ape is None or norm_ape not in _APE_ZONE_E_TABLE:
        notes.append(
            "Classe APE non dichiarata o esente: richiedi copia dell'APE CENED Lombardia prima "
            "dell'offerta (obbligatoria per legge in annuncio e rogito)."
        )
        return ApeAssessment(
            ape_class=None,
            climatic_zone=climatic_zone,
            sqm=sqm,
            epbd_risk_tier="UNKNOWN",
            mutuo_green_eligible=False,
            notes=notes,
        )

    prof = _APE_ZONE_E_TABLE[norm_ape]
    cost_mult = _ZONE_F_COST_MULTIPLIER if climatic_zone == "F" else 1.0
    epgl_mult = _ZONE_F_EPGL_MULTIPLIER if climatic_zone == "F" else 1.0

    epgl_range = (
        round(prof.epgl_range[0] * epgl_mult, 1),
        round(prof.epgl_range[1] * epgl_mult, 1),
    )
    cost_range = (
        round(prof.cost_m2_yr[0] * cost_mult, 2),
        round(prof.cost_m2_yr[1] * cost_mult, 2),
    )

    est_annual: float | None = None
    est_monthly: float | None = None
    retrofit = prof.retrofit_eur
    if sqm is not None and sqm > 0:
        mid_cost = (cost_range[0] + cost_range[1]) / 2.0
        est_annual = round(mid_cost * sqm, 2)
        est_monthly = round(est_annual / 12.0, 2)
        if retrofit[1] > 0:
            scale = max(0.65, min(2.2, sqm / 95.0))
            retrofit = (round(retrofit[0] * scale, -2), round(retrofit[1] * scale, -2))

    if prof.mutuo_green:
        notes.append(
            "Idoneo per Mutuo Green (classi A4-B): tipicamente -20/-60 bps sullo spread bancario."
        )
    elif norm_ape in ("F", "G"):
        notes.append(
            "Rischio 'brown discount' e futuri interventi condominiali (cappotto/centrale termica): "
            "negozia il prezzo tenendo conto del capex di riqualificazione energetica."
        )

    return ApeAssessment(
        ape_class=norm_ape,
        climatic_zone=climatic_zone,
        sqm=sqm,
        epgl_nren_range_kwh_m2_yr=epgl_range,
        est_energy_cost_eur_m2_yr=cost_range,
        est_annual_energy_cost_eur=est_annual,
        est_monthly_energy_cost_eur=est_monthly,
        epbd_risk_tier=prof.risk_tier,
        mutuo_green_eligible=prof.mutuo_green,
        est_retrofit_cost_eur_range=retrofit,
        notes=notes,
    )


def analyze_listing_risks(
    *,
    title: str = "",
    description: str = "",
    listing: Listing | None = None,
    ape_class: str | None = None,
    provincia: str | None = None,
    sqm: float | None = None,
    floor_num: float | None = None,
    has_elevator: bool | None = None,
    heating_type: str | None = None,
    contract_type: ContractType | None = None,
) -> RiskAnalysisResult:
    """Combined deterministic Italian red-flag NLP + APE/EPBD 2024/1275 compliance audit."""
    if listing is not None:
        title = title or listing.title
        description = description or listing.description
        ape_class = ape_class if ape_class is not None else listing.ape_class
        provincia = provincia if provincia is not None else listing.provincia
        sqm = sqm if sqm is not None else listing.sqm
        floor_num = floor_num if floor_num is not None else listing.floor_num
        has_elevator = has_elevator if has_elevator is not None else listing.has_elevator
        heating_type = heating_type if heating_type is not None else listing.heating_type
        contract_type = contract_type if contract_type is not None else listing.contract_type

    flags = detect_red_flags(
        title=title,
        description=description,
        floor_num=floor_num,
        has_elevator=has_elevator,
        heating_type=heating_type,
        contract_type=contract_type,
    )
    ape = assess_ape_epbd(ape_class, provincia=provincia, sqm=sqm)

    crit = sum(1 for f in flags if f.severity == "CRITICAL")
    high = sum(1 for f in flags if f.severity == "HIGH")
    med = sum(1 for f in flags if f.severity == "MEDIUM")
    info = sum(1 for f in flags if f.severity == "INFO")
    total_penalty = round(sum(f.score_penalty for f in flags), 2)

    return RiskAnalysisResult(
        red_flags=flags,
        critical_count=crit,
        high_count=high,
        medium_count=med,
        info_count=info,
        total_penalty=total_penalty,
        ape_assessment=ape,
    )
