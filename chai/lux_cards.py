"""LUX record cards: the text LUX's vector index embeds for a record, built from a live middle tier.

``LuxCardDescriber`` takes a CSV row (or anything naming a LUX record IRI), fetches the record from a
LUX middle tier, and builds its card with the vector pipeline's own ``lux_embed.cards.CardBuilder``
(``qlever-middletier/lux_embed``), so a model reading the card sees what the vector index sees. The
card builder normally reads two LMDBs (records and labels); here both are answered over HTTP by the
middle tier -- a reference's label is the primary name of the record it points at, as in the label
store -- and the incoming facets (what other records say about an agent, place, set or work) come
from the QLever endpoint behind it, ranked as the vector build ranks them.

The result is one TEXT block: the record's current class, the class it is proposed to move to, and
the card, ``title: ... | text: ...`` -- shaped to fill a prompt's ``{text_input_0}``. The card's
title and text are also in its metadata, and its ``uri`` is the record's LUX IRI, so stored rows
downstream record the record they are about.

``ClassOverrideSubjects`` and ``ClassOverrideValue`` turn a model's ``change`` answer into rows of
LUX's ``class_override`` task (data-pipeline ``docs/ai-artifacts.md``; applied by
``lux_pipeline.artifacts.ai_classes.ClassOverride`` as entity judgments). LUX keys a judgment by a
source record's canonical URI, never by the LUX IRI (a YUID), so there is one row per source record
merged into the LUX record -- a class change alters the identity key, and a judgment on one member
alone would split the entity -- each with the value ``{"class": C, "was": C}``.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from functools import lru_cache

import requests

from .core import Component
from .describer import Describer
from .result import ItemResult, ListResult, Result

LUX_DATA = "https://lux.collections.yale.edu/data/"


def _import_lux_embed(path: str | None):
    if path and path not in sys.path:
        sys.path.insert(0, path)
    try:
        from lux_embed import cards, facets, linkedart, records  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "LuxCardDescriber needs the lux_embed package from qlever-middletier: set `lux_embed_path` "
            f"(or LUX_EMBED_PATH) to the qlever-middletier checkout ({e})"
        ) from e
    return cards, facets, linkedart, records


class MiddleTierRecords:
    """``RecordStore.get`` over a middle tier's ``/data/{class}/{uuid}``, IRIs made canonical again.

    The middle tier rewrites every ``https://lux.collections.yale.edu/data/`` IRI to its own address;
    the card builder only follows canonical ones, so they are mapped back before the record is used.
    """

    def __init__(self, base: str, verify: bool, timeout: float, cache_size: int = 1 << 16):
        self.base = base.rstrip("/")
        self.local_prefix = self.base + "/data/"
        self.verify, self.timeout = verify, timeout
        self.local = threading.local()
        self.get = lru_cache(maxsize=cache_size)(self._get)

    def _session(self) -> requests.Session:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def url(self, iri_or_uuid: str) -> str:
        path = iri_or_uuid[len(LUX_DATA):] if iri_or_uuid.startswith(LUX_DATA) else f"concept/{iri_or_uuid}"
        return f"{self.local_prefix}{path}"

    def _get(self, iri_or_uuid: str) -> dict | None:
        response = self._session().get(self.url(iri_or_uuid), verify=self.verify, timeout=self.timeout,
                                       headers={"Accept": "application/json"})
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return json.loads(response.text.replace(self.local_prefix, LUX_DATA))


class MiddleTierLabels:
    """``LabelStore`` read side: a record's label is its primary name, as the label store keeps it."""

    MAX_LABEL_CHARS = 200

    def __init__(self, records: MiddleTierRecords, primary_name):
        self.records, self.primary_name = records, primary_name

    def label(self, iri_or_uuid: str) -> str | None:
        try:
            record = self.records.get(iri_or_uuid)
        except requests.RequestException:
            return None
        name = self.primary_name(record) if record else None
        return name[: self.MAX_LABEL_CHARS] if name else None

    def labels(self, iris, limit: int | None = None) -> list[str]:
        out, seen = [], set()
        for iri in iris:
            label = self.label(iri)
            if label and label.casefold() not in seen:
                seen.add(label.casefold())
                out.append(label)
                if limit and len(out) == limit:
                    break
        return out


class LuxCardDescriber(Describer):
    """Builds a LUX record's vector card from the middle tier and frames the reclassification question.

    Input: a dict (a ``CsvFileProvider`` row) with the record's IRI and its current and proposed
    classes, or a bare IRI string. Output: a TEXT ``ItemResult`` -- the classes, then the card.

    Settings:
        - middletier: base URL of the middle tier (default ``https://localhost:5050``)
        - verify_tls: check the middle tier's certificate (default false: a local one is self-signed)
        - qlever: QLever endpoint for incoming facets, e.g. ``http://localhost:7010`` (default: none,
          so agent/place/set/work cards have only what the record itself says)
        - facet_cache: directory holding (or to hold) ``facet_df.json``, the per-dataset value
          frequencies facets are ranked by; counted on first use when absent, which takes minutes on
          full LUX (default ``cache/lux_facets``)
        - lux_embed_path: the qlever-middletier checkout that holds ``lux_embed`` (default LUX_EMBED_PATH)
        - uri_column / current_column / proposed_column: the row's columns (default ``lux_uri``,
          ``original_class``, ``proposed_class``)
        - note_words: cap on the notes at the end of a card (default 300, as the vector build)
        - timeout: seconds per middle tier request (default 30)
    """

    def __init__(self, tree, workflow, parent=None):
        super().__init__(tree, workflow, parent)
        s = self.settings
        cards, facets, linkedart, records = _import_lux_embed(s.get("lux_embed_path") or os.environ.get("LUX_EMBED_PATH"))
        self.scope_of_class = records.SCOPE_OF_CLASS
        self.records = MiddleTierRecords(s.get("middletier", "https://localhost:5050"),
                                         bool(s.get("verify_tls", False)), float(s.get("timeout", 30)))
        if not self.records.verify:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        labels = MiddleTierLabels(self.records, linkedart.primary_name)
        self.builder = cards.CardBuilder(self.records, labels, max_note_words=int(s.get("note_words", 300)))
        self.build_lock = threading.Lock()  # CardBuilder keeps per-card state; one card at a time
        self.facets_module = facets
        self.qlever = facets.QLever(s["qlever"], float(s.get("qlever_timeout", 120))) if s.get("qlever") else None
        self.facet_cache = s.get("facet_cache", "cache/lux_facets")
        self.facet_sources: dict[str, object] = {}
        self.facet_lock = threading.Lock()
        self.uri_column = s.get("uri_column", "lux_uri")
        self.current_column = s.get("current_column", "original_class")
        self.proposed_column = s.get("proposed_column", "proposed_class")

    def _facet_source(self, scope: str):
        """The ``lux_embed.facets.Facets`` for a scope, made on first use (None if it has no facets)."""
        if self.qlever is None or scope not in self.facets_module.SCOPE_FACETS:
            return None
        with self.facet_lock:
            if scope not in self.facet_sources:
                source = self.facets_module.Facets(self.qlever, scope, self.facet_cache)
                self.facet_sources[scope] = source if source.enabled else None
            return self.facet_sources[scope]

    def _process(self, input):
        row = input
        while isinstance(row, Result):
            row = row.value
        if isinstance(row, str):
            row = {self.uri_column: row}
        if not isinstance(row, dict) or not row.get(self.uri_column):
            raise ValueError(f"{self} needs a row with a {self.uri_column!r} column, got {row!r}")
        iri = row[self.uri_column].strip()
        if not iri.startswith(LUX_DATA):
            raise ValueError(f"{self}: {iri!r} is not a LUX record IRI")

        record = self.records.get(iri)
        if record is None:
            raise ValueError(f"{self}: {iri} is not in the middle tier at {self.records.base}")
        scope = self.scope_of_class.get(record.get("type", ""))
        source = self._facet_source(scope) if scope else None
        facets = (source.fetch([record["id"]]).get(record["id"], {}) if source else {})
        with self.build_lock:
            card = self.builder.card(record, facets)
        if card is None:
            raise ValueError(f"{self}: no card for {iri} (no primary name, or a class with no card)")
        title, text = card

        lines = []
        if row.get(self.current_column):
            lines.append(f"Current class: {row[self.current_column]}")
        if row.get(self.proposed_column):
            lines.append(f"Proposed class: {row[self.proposed_column]}")
        lines.append(f"Linked Art type: {record.get('type', '')}")
        lines += ["", "Record card:", f"title: {title} | text: {text}"]
        return ItemResult("\n".join(lines), input=input, processor=self, metadata={
            "type": "TEXT",
            "uri": iri,
            "card_title": title,
            "card_text": text,
            "record_type": record.get("type"),
            "current_class": row.get(self.current_column),
            "proposed_class": row.get(self.proposed_column),
            # the source records merged into this LUX record: what a judgment about it is keyed by
            "sources": [e["id"] for e in record.get("equivalent", []) if isinstance(e, dict) and e.get("id")],
            "scope": scope,
            "facets": sorted(k for k in facets) if facets else [],
        })


# LUX's record classes for the proposal CSV's classes; event and work_or_object name several, so a
# workflow proposing those must say which it means (``classes``)
DEFAULT_LUX_CLASSES = {"concept": "Type", "place": "Place", "person": "Person", "group": "Group"}
# LUX_RECORD_CLASSES: data-pipeline's ai_classes.RECORD_CLASSES, the classes a value may name
LUX_RECORD_CLASSES = ("Activity", "Currency", "DigitalObject", "Event", "Group", "HumanMadeObject",
                      "Language", "LinguisticObject", "Material", "MeasurementUnit", "Period",
                      "Person", "Place", "Set", "Type", "VisualItem")

_lux_configs: dict[str, object] = {}
_lux_configs_lock = threading.Lock()


def lux_canonicalizer(basepath: str | None):
    """LUX's own ``Config.canonicalize`` for the installation whose configuration is at *basepath*
    (its ``LUX_BASEPATH``), loaded once per process; None when no path is given."""
    if not basepath:
        return None
    with _lux_configs_lock:
        if basepath not in _lux_configs:
            try:
                from lux_pipeline.config import Config
            except ImportError as e:
                raise ImportError(f"lux_config needs data-pipeline's lux_pipeline importable ({e})") from e
            _lux_configs[basepath] = Config(basepath=basepath)
        return _lux_configs[basepath].canonicalize


def _made_by(result, component_id: str):
    """The nearest result up *result*'s input chain that component *component_id* made."""
    seen = set()
    while isinstance(result, Result) and id(result) not in seen:
        seen.add(id(result))
        if getattr(result.processor, "id", None) == component_id:
            return result
        result = result.input
    return None


class ClassOverrideSubjects(Component):
    """The source records a ``change`` answer is a class judgment about, one TEXT result each.

    Input: the model's answer (``{"decision": ..., ...}``), made from a ``LuxCardDescriber``'s card.
    For ``change``, a ``ListResult`` of the canonical URIs of the source records merged into the LUX
    record, each carrying ``class`` (the proposed class, as a LUX record class) and ``was`` (the
    class the model saw the record as) in its metadata; for any other answer, an empty list. Hand it
    to an ``Iterator`` running ``ClassOverrideValue`` and a storage whose ``lux`` setting names that
    iterator as the ``subject``.

    Settings:
        - card: id of the card component (default ``card``)
        - decision_key / change: the answer's key and the value that means "move it" (default
          ``decision`` / ``change``)
        - classes: proposal class -> LUX record class (default concept: Type, place: Place, person:
          Person, group: Group)
        - lux_config: the LUX installation's configuration directory (its ``LUX_BASEPATH``); subjects
          are made canonical by LUX's own rules and URIs in no configured source's namespace are
          dropped (default: none -- only LUX's own IRIs are dropped, and URIs are kept as they are)
    """

    def __init__(self, tree, workflow, parent=None):
        super().__init__(tree, workflow, parent)
        s = self.settings
        self.card_id = s.get("card", "card")
        self.decision_key, self.change = s.get("decision_key", "decision"), s.get("change", "change")
        self.classes = {**DEFAULT_LUX_CLASSES, **(s.get("classes") or {})}
        bad = sorted(c for c in self.classes.values() if c not in LUX_RECORD_CLASSES)
        if bad:
            raise ValueError(f"{self}: {bad} are not LUX record classes ({', '.join(LUX_RECORD_CLASSES)})")
        self.canonicalize = lux_canonicalizer(s.get("lux_config"))

    def subjects(self, uris) -> list[str]:
        out = []
        for uri in uris:
            if uri.startswith(LUX_DATA):
                continue  # a YUID: never a subject
            if self.canonicalize is not None:
                uri = self.canonicalize(uri)
            if uri and uri not in out:
                out.append(uri)
        return out

    def _process(self, input):
        answer = input.value if isinstance(input, Result) else input
        if not isinstance(answer, dict) or self.decision_key not in answer:
            raise ValueError(f"{self} needs an answer with a {self.decision_key!r} key, got {answer!r}")
        out = ListResult([], input=input, processor=self, metadata={"type": "TEXT"})
        if answer[self.decision_key] != self.change:
            return out
        card = _made_by(input, self.card_id)
        if card is None:
            raise ValueError(f"{self}: no result of {self.card_id!r} up the input chain")
        md = card.metadata
        was, proposed = md.get("record_type"), md.get("proposed_class")
        if was not in LUX_RECORD_CLASSES:
            raise ValueError(f"{self}: the record's class {was!r} is not a LUX record class")
        if proposed not in self.classes:
            raise ValueError(f"{self}: no LUX class for {proposed!r}: add it to `classes`")
        subjects = self.subjects(md.get("sources") or [])
        if not subjects:
            raise ValueError(f"{self}: {md.get('uri')} has no source record in a LUX source's namespace")
        for uri in subjects:
            out.value.append(ItemResult(uri, input=input, processor=self, metadata={
                "type": "TEXT", "class": self.classes[proposed], "was": was}))
        return out


class ClassOverrideValue(Component):
    """``{"class": C, "was": C}`` -- a ``class_override`` value -- for one subject from
    ``ClassOverrideSubjects`` (``class`` and ``was`` read from its metadata)."""

    def _process(self, input):
        md = input.metadata if isinstance(input, Result) else {}
        if not md.get("class") or not md.get("was"):
            raise ValueError(f"{self} needs a subject from ClassOverrideSubjects, got {input!r}")
        return ItemResult({"class": md["class"], "was": md["was"]}, input=input, processor=self,
                          metadata={"type": "DATA"})
