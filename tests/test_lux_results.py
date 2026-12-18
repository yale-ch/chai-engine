"""Results for LUX (chai.persistence.lux): the lux block a storage writes, the lux_results view,
corrections, retractions and rejections as LUX reads them, the dump, and LUX's read-only role."""

import gzip
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
import uuid

import chai.persistence.schema as chai_schema
from chai.persistence import (
    correct_lux_result,
    dump_lux_results,
    ensure_lux_view,
    grant_lux_reader,
    lux_spec_problems,
    lux_summary,
    lux_view_name,
    reject_lux_result,
    retract_lux_result,
    save_correction,
    save_postgres_annotation,
)
from chai.persistence.lux import lux_subject
from chai.persistence.postgres import _pg_connect, postgres_params
from chai.result import ItemResult
from chai.storage import PostgresStorage
from chai.workflow import Workflow
from test_storage import HAS_POSTGRES, _ThrowawayDatabase

NAF = "http://id.loc.gov/authorities/names/"
SH = "http://id.loc.gov/authorities/subjects/"
SPEC = {"task": "class_override", "version": 1, "subject": "rows", "subject_key": "uri"}


def workflow():
    wf = Workflow({"id": "lux_wf", "type": "workflow.Workflow", "name": "LUX results", "project": "Tests"})
    rows = wf._make_step({"type": "describer.FileInfoDescriber", "id": "rows"}, wf)
    model = wf._make_step({"type": "describer.FileInfoDescriber", "id": "model"}, wf)
    return wf, rows, model


def answer(rows, model, uri, value):
    """A model's answer about the record row naming *uri*."""
    row = ItemResult({"uri": uri, "label": "a record"}, processor=rows)
    return ItemResult(value, processor=model, input=row)


class TestLuxSpec(unittest.TestCase):
    def test_a_good_spec_has_no_problems(self):
        self.assertEqual(lux_spec_problems(SPEC), [])
        self.assertEqual(lux_spec_problems({"task": "links", "version": 2, "subject": "rows"}), [])

    def test_each_problem_is_named(self):
        problems = lux_spec_problems({"task": "Links!", "version": "1", "subjekt": "rows"})
        self.assertTrue(any(p.startswith("lux: unknown keys subjekt") for p in problems))
        self.assertTrue(any(p.startswith("lux.task 'Links!'") for p in problems))
        self.assertTrue(any(p.startswith("lux.version '1'") for p in problems))
        self.assertTrue(any(p.startswith("lux.subject:") for p in problems))
        self.assertEqual(lux_spec_problems([]), ["lux must be a dict of task, version, subject, subject_key, not []"])
        self.assertTrue(lux_spec_problems({**SPEC, "version": True}))
        # the view casts the version to PostgreSQL's int: one beyond it would break every read
        self.assertEqual(lux_spec_problems({**SPEC, "version": 2**31 - 1}), [])
        self.assertTrue(lux_spec_problems({**SPEC, "version": 202612171200}))

    def test_a_subject_that_is_not_one_value_is_no_subject(self):
        wf, rows, model = workflow()
        spec = {"task": "links", "version": 1, "subject": "rows"}
        self.assertIsNone(lux_subject(answer(rows, model, SH + "sh1", {}), spec))
        self.assertEqual(lux_subject(answer(rows, model, SH + "sh1", {}), SPEC), SH + "sh1")
        as_list = ItemResult([SH + "sh1"], processor=rows)
        self.assertIsNone(lux_subject(ItemResult({}, processor=model, input=as_list), spec))
        as_text = ItemResult(SH + "sh1", processor=rows)
        self.assertEqual(lux_subject(ItemResult({}, processor=model, input=as_text), spec), SH + "sh1")

    def test_a_storage_refuses_a_bad_spec_when_the_workflow_is_built(self):
        wf, _, _ = workflow()
        with self.assertRaisesRegex(ValueError, "lux.version 0"):
            wf._make_step({"type": "storage.JsonLinesStorage", "settings": {"lux": {**SPEC, "version": 0}}}, wf)
        with self.assertRaisesRegex(ValueError, "lux needs RESULT rows"):
            wf._make_step({"type": "storage.JsonLinesStorage", "settings": {"lux": SPEC, "fields": ["value"]}}, wf)


class TestLuxFiles(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_json_lines_row_carries_the_block(self):
        wf, rows, model = workflow()
        path = os.path.join(self.dir, "run.jsonl")
        storage = wf._make_step({"type": "storage.JsonLinesStorage", "settings": {"file": path, "lux": SPEC}}, wf)
        storage.process(answer(rows, model, SH + "sh1", {"class": "Place", "was": "Type"}))
        with open(path) as fh:
            row = json.loads(fh.readline())
        self.assertEqual(row["extra_data"]["lux"], {"subject": SH + "sh1", "task": "class_override", "version": 1})

    def test_a_sqlite_correction_keeps_the_block(self):
        wf, rows, model = workflow()
        db = os.path.join(self.dir, "results.db")
        storage = wf._make_step({"type": "storage.SqliteStorage", "settings": {"database": db, "lux": SPEC}}, wf)
        res = answer(rows, model, SH + "sh1", {"class": "Place", "was": "Type"})
        storage.process(res)
        new = save_correction(db, res.id, {"class": "Group", "was": "Type"}, agent="a curator")
        conn = sqlite3.connect(db)
        try:
            extra = conn.execute("SELECT extra_data FROM results WHERE id = ?", (new,)).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(json.loads(extra)["lux"]["subject"], SH + "sh1")


@unittest.skipUnless(HAS_POSTGRES, "no PostgreSQL server to test against (PGHOST/PGPORT, default localhost:5432)")
class TestLuxPostgres(_ThrowawayDatabase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        suffix = uuid.uuid4().hex[:6]
        self.tables = {entity: f"{name}_{suffix}" for entity, name in chai_schema.TABLES.items()}
        self.view = lux_view_name(self.tables)
        self.wf, self.rows, self.model = workflow()
        self.storage = self.wf._make_step(
            {"type": "storage.PostgresStorage",
             "settings": {"tables": self.tables, "database": self.params["dbname"], "lux": SPEC,
                          "constants": {"batch": "b1"}}},
            self.wf,
        )

    def tearDown(self):
        self.storage.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def store(self, uri, value):
        res = answer(self.rows, self.model, uri, value)
        self.storage.process(res)
        return res.id

    def view_rows(self):
        return {r[0]: r[1:] for r in self.query(
            f"SELECT id::text, subject, task, version, value, previous_id::text, superseded, "
            f"rejected_at IS NOT NULL FROM {self.view}")}

    def lux(self, **kw):
        return {"params": self.params, "tables": self.tables, **kw}

    def test_rows_carry_the_block_and_the_view_shows_them(self):
        a = self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        b = self.store(NAF + "n1", {"class": "Group", "was": "Person"})
        rows = self.view_rows()
        self.assertEqual(rows[a], (SH + "sh1", "class_override", 1, {"class": "Place", "was": "Type"},
                                   None, False, False))
        self.assertEqual(rows[b][0], NAF + "n1")
        # sources and constants reach the database's rows too
        extra = self.query(f"SELECT extra_data FROM {self.tables['RESULT']} WHERE id = %s::uuid", (a,))[0][0]
        self.assertEqual(extra["batch"], "b1")
        # a row a storage without lux writes has no block, and is not in the view
        plain = self.wf._make_step(
            {"type": "storage.PostgresStorage",
             "settings": {"tables": self.tables, "database": self.params["dbname"]}}, self.wf)
        try:
            plain.process(ItemResult("not for LUX", processor=self.model))
        finally:
            plain.close()
        self.assertEqual(len(self.view_rows()), 2)
        self.assertEqual(self.view, f"lux_{self.tables['RESULT']}")

    def test_corrections_retractions_and_rejections_as_lux_reads_them(self):
        a = self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        b = self.store(SH + "sh2", {"class": "Place", "was": "Type"})
        c = self.store(SH + "sh3", {"class": "Place", "was": "Type"})
        d = self.store(SH + "sh4", {"class": "Place", "was": "Type"})

        fixed = correct_lux_result(a, {"class": "Group", "was": "Type"}, agent="a curator", **self.lux())
        moved = correct_lux_result(b, {"class": "Place", "was": "Type"}, subject=SH + "sh9", **self.lux())
        gone = retract_lux_result(c, agent="a curator", **self.lux())
        self.assertIsNotNone(reject_lux_result(d, comment="not a place", **self.lux()))

        rows = self.view_rows()
        # each replacement keeps the task and version, and is current; what it replaces is superseded
        self.assertEqual(rows[fixed][:5], (SH + "sh1", "class_override", 1, {"class": "Group", "was": "Type"}, a))
        self.assertTrue(rows[a][5])
        self.assertEqual(rows[moved][0], SH + "sh9")
        self.assertEqual((rows[gone][3], rows[gone][4]), (None, c))
        self.assertTrue(rows[c][5])
        self.assertTrue(rows[d][6])
        self.assertEqual(
            lux_summary(**self.lux()),
            [{"task": "class_override", "version": 1, "rows": 7, "current": 2, "superseded": 3, "rejected": 1,
              "failed": 0, "retracted": 1, "no_subject": 0}],
        )
        # nothing to change: None
        missing = str(uuid.uuid4())
        self.assertIsNone(reject_lux_result(missing, **self.lux()))
        self.assertIsNone(retract_lux_result(missing, **self.lux()))
        self.assertIsNone(correct_lux_result(missing, {}, subject=SH + "x", **self.lux()))
        # an id that is not a uuid is looked up as the other helpers look it up, and is not there
        self.assertIsNone(correct_lux_result("sh1-typo", {}, subject=SH + "x", **self.lux()))

    def test_a_rejected_or_failed_correction_gives_the_original_back(self):
        a = self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        b = self.store(SH + "sh2", {"class": "Place", "was": "Type"})
        bad = correct_lux_result(a, {"class": "Group", "was": "Type"}, agent="a model", **self.lux())
        failed = correct_lux_result(b, {"class": "Group", "was": "Type"}, agent="a model", **self.lux())
        self.assertTrue(self.view_rows()[a][5])
        reject_lux_result(bad, comment="wrong", **self.lux())
        conn = _pg_connect(self.params)
        try:
            conn.cursor().execute(
                f"UPDATE {self.tables['RESULT']} SET was_successful = false WHERE id = %s::uuid", (failed,))
            conn.commit()
        finally:
            conn.close()
        rows = self.view_rows()
        self.assertFalse(rows[a][5])
        self.assertFalse(rows[b][5])
        self.assertEqual(
            lux_summary(**self.lux()),
            [{"task": "class_override", "version": 1, "rows": 4, "current": 2, "superseded": 0, "rejected": 1,
              "failed": 1, "retracted": 0, "no_subject": 0}],
        )
        # a later correction that stands supersedes the original again
        correct_lux_result(a, {"class": "Concept", "was": "Type"}, agent="a curator", **self.lux())
        self.assertTrue(self.view_rows()[a][5])

    def test_a_new_subject_for_a_result_not_for_lux_is_refused(self):
        plain = self.wf._make_step(
            {"type": "storage.PostgresStorage",
             "settings": {"tables": self.tables, "database": self.params["dbname"]}}, self.wf)
        res = ItemResult("not for LUX", processor=self.model)
        try:
            plain.process(res)
        finally:
            plain.close()
        with self.assertRaisesRegex(ValueError, "no lux block"):
            correct_lux_result(res.id, "still not", subject=SH + "x", **self.lux())
        self.assertEqual(lux_summary(**self.lux()), [])

    def test_an_annotation_with_an_unknown_user_is_kept_without_one(self):
        a = self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        note = save_postgres_annotation(a, flag="needs_review", user_id=str(uuid.uuid4()), metadata={"why": "x"},
                                        **self.lux())
        found = self.query(f"SELECT flag, user_id, metadata FROM {self.tables['ANNOTATION']} WHERE id = %s::uuid",
                           (note,))
        self.assertEqual(found, [("needs_review", None, {"why": "x"})])
        self.assertFalse(self.view_rows()[a][6])  # only "rejected" rejects

    def test_a_result_with_no_record_has_no_subject(self):
        self.storage.process(ItemResult({"class": "Place", "was": "Type"}, processor=self.model))
        self.assertEqual(lux_summary(**self.lux())[0]["no_subject"], 1)

    def test_the_dump_is_the_views_rows_in_the_order_chai_made_them(self):
        a = self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        b = self.store(SH + "sh2", {"class": "Place", "was": "Type"})
        fixed = correct_lux_result(a, {"class": "Group", "was": "Type"}, **self.lux())
        path = os.path.join(self.dir, "class_override.jsonl.gz")

        self.assertEqual(dump_lux_results(path, "class_override", **self.lux()), 3)
        self.assertEqual(dump_lux_results(os.path.join(self.dir, "none.jsonl"), "links", **self.lux()), 0)

        with gzip.open(path, "rt") as fh:
            lines = [json.loads(line) for line in fh]
        self.assertEqual([r["id"] for r in lines], [a, b, fixed])
        self.assertEqual(set(lines[0]), {"id", "subject", "task", "version", "value", "was_successful",
                                         "previous_id", "created", "rejected_at", "superseded"})
        self.assertEqual((lines[0]["superseded"], lines[2]["previous_id"]), (True, a))

    def test_ensure_lux_view_mends_a_database_made_before_the_view(self):
        self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        results = self.tables["RESULT"]
        self.execute(f"DROP VIEW {self.view}")
        self.execute(f"DROP INDEX idx_{results}_lux_task")

        self.assertEqual(ensure_lux_view(self.params, self.tables), self.view)
        self.assertEqual(ensure_lux_view(self.params, self.tables), self.view)  # again: no change

        self.assertEqual(len(self.view_rows()), 1)
        indexes = self.query("SELECT indexname FROM pg_indexes WHERE tablename = %s", (results,))
        self.assertIn((f"idx_{results}_lux_task",), indexes)

    def test_a_reader_role_reads_the_view_and_nothing_else(self):
        self.store(SH + "sh1", {"class": "Place", "was": "Type"})
        role = f"lux_reader_{uuid.uuid4().hex[:6]}"
        self.execute(f"CREATE ROLE {role} LOGIN")
        try:
            grant_lux_reader(role, self.params, self.tables)
            try:
                conn = _pg_connect(postgres_params({"database": self.params["dbname"], "user": role}))
            except Exception as e:  # a server that will not let the role in without a password
                self.skipTest(f"cannot connect as a new role: {e}")
            try:
                cursor = conn.cursor()
                cursor.execute(f"SELECT subject FROM {self.view}")
                self.assertEqual(cursor.fetchall(), [(SH + "sh1",)])
                conn.rollback()
                with self.assertRaises(Exception) as caught:
                    cursor.execute(f"SELECT * FROM {self.tables['RESULT']}")
                self.assertIn("permission denied", str(caught.exception))
            finally:
                conn.close()
        finally:
            self.execute(f"DROP OWNED BY {role}")
            self.execute(f"DROP ROLE {role}")
