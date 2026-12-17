"""Results for LUX: the chai side of the contract in data-pipeline's ``docs/ai-artifacts.md``.

LUX (Yale's collections pipeline) reads results of chai workflows as artifacts. What it needs from
chai is small:

* **C2, a ``lux`` block** in a row's ``extra_data``: ``{"subject": URI, "task": name, "version": n}``.
  A storage's ``lux`` setting writes it (``lux_block``; checked when the workflow is built,
  ``lux_spec_problems``): ``task`` and ``version`` are given, ``subject`` names the component whose
  result holds the record's URI -- the record row a workflow read -- as ``sources`` does, with
  ``subject_key`` picking the URI out of a dict-valued result.
* **C1, one view, ``lux_results``**, over the RESULT and ANNOTATION tables, and an index on the task,
  so its tables can change without LUX's queries changing (``lux_statements``, part of
  ``schema_statements``; ``ensure_lux_view`` for a database made before). The view is named for the
  RESULT table: ``lux_`` + its name.
* **C4, replacing is a new row:** a correction keeps the original's ``extra_data`` (``correction_row``),
  so its ``lux`` block, unless one is given (an answer about the wrong record names the right one);
  a retraction is a correction whose value is null (``retract_lux_result``).
* **C5, rejection is the annotation flag ``rejected``** (``reject_lux_result``). Only a correction
  that stands -- successful, for LUX, not rejected -- supersedes what it corrects: when a correction
  fails or is rejected, the original is the answer again.
* **Decided item 9, the frozen final dump:** ``dump_lux_results`` writes a task's rows as LUX's
  ``lux artifact --type NAME --read FILE`` reads them.

LUX's database user should be able to read the view and nothing else (``lux_reader_statements``).
``scripts/lux_results.py`` does each of these from the command line.
"""

import gzip
import json
import re

from .postgres import _pg_connect, postgres_params, save_postgres_annotation, save_postgres_correction
from .provenance import source_value
from .records import as_uuid
from .schema import LUX_REJECTED as REJECTED, identifier, lux_statements, lux_view_name, table_names  # noqa: F401

TASK_PATTERN = re.compile(r"^[a-z0-9_]+$")
SPEC_KEYS = ("task", "version", "subject", "subject_key")
# The view casts the version to PostgreSQL's int: one row beyond it would break every read of the view.
MAX_VERSION = 2**31 - 1


# --- the lux block (C2) -------------------------------------------------------------------------


def lux_spec_problems(spec):
    """Why a storage's ``lux`` setting cannot make the block, as a list (empty when it can)."""
    if not isinstance(spec, dict):
        return [f"lux must be a dict of {', '.join(SPEC_KEYS)}, not {spec!r}"]
    problems = []
    unknown = sorted(set(spec) - set(SPEC_KEYS))
    if unknown:
        problems.append(f"lux: unknown keys {', '.join(unknown)} (known: {', '.join(SPEC_KEYS)})")
    task = spec.get("task")
    if not isinstance(task, str) or not TASK_PATTERN.match(task):
        problems.append(f"lux.task {task!r}: a name agreed with LUX, lower case [a-z0-9_]")
    version = spec.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= MAX_VERSION:
        problems.append(f"lux.version {version!r}: a whole number from 1 to {MAX_VERSION}, raised when the "
                        "value's shape changes")
    if not isinstance(spec.get("subject"), str) or not spec.get("subject"):
        problems.append("lux.subject: the id of the component whose result holds the record's URI")
    if "subject_key" in spec and not (isinstance(spec["subject_key"], str) and spec["subject_key"]):
        problems.append(f"lux.subject_key {spec['subject_key']!r}: the key of the URI in that result's value")
    return problems


def lux_subject(result, spec):
    """The record URI *result* is about: the value of the nearest ancestor result the ``subject``
    component made, or its ``subject_key`` when that value is a dict. ``None`` when there is none, or
    when what is found is not a single value (a dict with no ``subject_key``, a list): no URI."""
    value = source_value(result, spec["subject"])
    key = spec.get("subject_key")
    if key is not None:
        value = value.get(key) if isinstance(value, dict) else None
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return None
    return str(value).strip() or None


def lux_block(result, spec):
    """The ``lux`` block of *result*'s row: ``{"subject", "task", "version"}``."""
    return {"subject": lux_subject(result, spec), "task": spec["task"], "version": spec["version"]}


# --- the view (C1) ---------------------------------------------------------------------------


def ensure_lux_view(params=None, tables=None, **overrides):
    """Create the task index and the view in a database whose tables are already there (one made
    before they were part of the schema); returns the view's name. Needs the right to create them."""
    conn = _pg_connect(postgres_params(params, **overrides))
    try:
        cursor = conn.cursor()
        for statement in lux_statements(tables):
            cursor.execute(statement)
        conn.commit()
        return lux_view_name(tables)
    finally:
        conn.close()


def lux_reader_statements(role, tables=None):
    """What lets *role* (LUX's database user, made by whoever runs the server) read the view and
    nothing else: the view reads its tables with its owner's rights, so they need no grant."""
    role = identifier(role)
    return [
        f"GRANT USAGE ON SCHEMA public TO {role}",
        f"GRANT SELECT ON {lux_view_name(tables)} TO {role}",
    ]


def grant_lux_reader(role, params=None, tables=None, **overrides):
    """Run ``lux_reader_statements`` for *role*."""
    conn = _pg_connect(postgres_params(params, **overrides))
    try:
        cursor = conn.cursor()
        for statement in lux_reader_statements(role, tables):
            cursor.execute(statement)
        conn.commit()
    finally:
        conn.close()


# --- reading it ---------------------------------------------------------------------------------


def dump_lux_results(path, task, params=None, tables=None, **overrides):
    """Write every row of *task* in the view to *path* as JSON Lines (gzipped for ``.gz``), in the
    order chai made them: the frozen final dump of a project, or a copy for a machine that cannot
    reach chai. Each line is the view's row as PostgreSQL's ``row_to_json`` gives it, which is what
    LUX's ``--read`` takes. Returns the number of rows."""
    view = lux_view_name(tables)
    conn = _pg_connect(postgres_params(params, **overrides))
    opener = gzip.open if str(path).endswith(".gz") else open
    count = 0
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT row_to_json(r)::text FROM {view} r WHERE task = %s ORDER BY created, id", (task,)
        )
        with opener(path, "wt", encoding="utf-8") as fh:
            for (line,) in cursor:
                fh.write(line + "\n")
                count += 1
        return count
    finally:
        conn.close()


def lux_summary(params=None, tables=None, task=None, **overrides):
    """Per task and version: ``rows``, ``current`` (what a full pull takes), ``superseded``,
    ``rejected``, ``failed``, ``retracted`` (current with a null value) and ``no_subject``."""
    view = lux_view_name(tables)
    conn = _pg_connect(postgres_params(params, **overrides))
    try:
        cursor = conn.cursor()
        where, args = ("WHERE task = %s", (task,)) if task else ("", ())
        cursor.execute(
            f"""SELECT task, version, count(*),
                       count(*) FILTER (WHERE was_successful AND NOT superseded AND rejected_at IS NULL
                                        AND value IS NOT NULL AND value <> 'null'::jsonb),
                       count(*) FILTER (WHERE superseded),
                       count(*) FILTER (WHERE rejected_at IS NOT NULL),
                       count(*) FILTER (WHERE NOT was_successful),
                       count(*) FILTER (WHERE (value IS NULL OR value = 'null'::jsonb) AND previous_id IS NOT NULL),
                       count(*) FILTER (WHERE subject IS NULL)
                FROM {view} {where} GROUP BY task, version ORDER BY task, version""",
            args,
        )
        keys = ("task", "version", "rows", "current", "superseded", "rejected", "failed", "retracted", "no_subject")
        return [dict(zip(keys, row)) for row in cursor.fetchall()]
    finally:
        conn.close()


# --- changing it (C4, C5) -----------------------------------------------------------------------


def reject_lux_result(result_id, comment=None, user_id=None, params=None, tables=None, **overrides):
    """Flag *result_id* ``rejected``: LUX drops it at its next pull. Returns the annotation's id, or
    ``None`` when there is no such result."""
    return save_postgres_annotation(
        result_id, flag=REJECTED, comment=comment, user_id=user_id, params=params, tables=tables, **overrides
    )


def retract_lux_result(result_id, agent=None, metadata=None, params=None, tables=None, **overrides):
    """Withdraw *result_id* with nothing in its place: a correction whose value is null. Returns
    the new row's id, or ``None`` when there is no such result."""
    return save_postgres_correction(
        result_id, None, agent=agent, metadata=metadata, params=params, tables=tables, **overrides
    )


def correct_lux_result(result_id, value, agent=None, subject=None, metadata=None, params=None, tables=None,
                       **overrides):
    """Replace *result_id* with *value*: a correction row with the original's ``lux`` block, or with
    *subject* when the answer was about another record. Returns the new row's id, or ``None`` when
    there is no such result; a *subject* for a result that is not one for LUX (no ``lux`` block, so
    no task or version to keep) raises ``ValueError``."""
    extra = None
    if subject is not None:
        extra = {"lux": _original_lux(result_id, params, tables, overrides)}
        if extra["lux"] is None:
            return None
        if not extra["lux"]:
            raise ValueError(f"result {result_id} is not a result for LUX: it has no lux block to keep")
        extra["lux"]["subject"] = subject
    return save_postgres_correction(
        result_id, value, agent=agent, metadata=metadata, params=params, tables=tables,
        extra_data=extra, **overrides
    )


def _original_lux(result_id, params, tables, overrides):
    results = table_names(tables)["RESULT"]
    conn = _pg_connect(postgres_params(params, **overrides))
    try:
        cursor = conn.cursor()
        cursor.execute(f"SELECT extra_data FROM {results} WHERE id = %s::uuid", (as_uuid(result_id),))
        found = cursor.fetchone()
    finally:
        conn.close()
    if found is None:
        return None
    extra = found[0]
    if isinstance(extra, str):
        extra = json.loads(extra)
    return dict((extra or {}).get("lux") or {})
