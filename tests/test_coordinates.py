import io
import json
import math
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from masslab import (CoordinateReader, Reader, coordinate_fixture,
                     coordinate_records, coordinate_text, evaluate, fixture,
                     load_batch, main, solve, step, symmetric_fixture,
                     validate_explicit)


def feed_all(data, chunk=None):
    parser = CoordinateReader()
    if chunk is None:
        return parser.feed(data, final=True), parser
    out = []
    for i in range(0, len(data), chunk):
        out.extend(parser.feed(data[i:i + chunk]))
    out.extend(parser.feed(b"", final=True))
    return out, parser


class CoordinateGeneral(unittest.TestCase):
    def test_full_coordinate_fixture_roundtrip(self):
        record = coordinate_fixture()          # 24x20, seed 18, every cell stated
        out, parser = feed_all(coordinate_text(record).encode())
        self.assertEqual(parser.errors, [])
        self.assertEqual(len(out), 1)
        parsed = out[0]
        self.assertEqual(parsed["id"], record["id"])
        self.assertEqual(len(parsed["cost"]), 24)
        self.assertTrue(all(len(row) == 20 for row in parsed["cost"]))
        for i in range(24):
            for j in range(20):
                self.assertEqual(parsed["cost"][i][j], record["cost"][i][j])
        result = evaluate(parsed)
        self.assertTrue(result["converged"])
        self.assertTrue(math.isfinite(result["gradient"]))

    def test_solve_matches_dense_reference(self):
        record = coordinate_fixture()
        parsed = feed_all(coordinate_text(record).encode())[0][0]
        reference = solve(record["cost"], record["a"], record["b"], record["epsilon"])
        direct = evaluate(parsed)
        self.assertEqual(direct["plan"], reference["plan"])
        self.assertEqual(direct["value"], reference["value"])

    def test_implicit_zero_is_not_forbidden(self):
        text = (b"problem z n 2 m 2 epsilon 0.3 entries 1\n"
                b"a 0.5 0.5\nb 0.5 0.5\n0 0 1.0\nend\n")
        parsed = feed_all(text)[0][0]
        self.assertEqual(parsed["cost"], [[1.0, 0.0], [0.0, 0.0]])
        plan = evaluate(parsed)["plan"]
        # Zero-cost edges still carry positive coupling mass.
        self.assertTrue(all(v > 0 for row in plan for v in row))

    def test_multiple_contributions_sum(self):
        text = (b"problem z n 2 m 2 epsilon 0.3 entries 3\n"
                b"a 0.5 0.5\nb 0.5 0.5\n"
                b"0 0 1.0\n0 0 2.5\n0 0 -0.25\nend\n")
        parsed = feed_all(text)[0][0]
        self.assertEqual(parsed["cost"][0][0], 3.25)

    def test_comments_and_arbitrary_whitespace(self):
        text = (b"# header comment\nproblem z n 2 m 2 epsilon 0.3 entries 1 # tail\n"
                b"a\t0.5   0.5\r\n\vb 0.5 0.5\n0 0 1.0 # note\nend\n")
        parsed, parser = feed_all(text)
        self.assertEqual(parser.errors, [])
        self.assertEqual(parsed[0]["cost"][0][0], 1.0)

    def test_byte_by_byte_equals_whole_feed(self):
        record = coordinate_fixture(6, 5)
        data = coordinate_text(record).encode()
        whole, _ = feed_all(data)
        bytewise, parser = feed_all(data, chunk=1)
        self.assertEqual(parser.errors, [])
        self.assertEqual(bytewise, whole)

    def test_exponent_spans_chunk_boundary(self):
        # One whitespace-free token split across a feed boundary.
        parts = [b"problem z n 1 m 1 epsilon 0.2 entries 1\na 1\nb 1\n0 0 1.5e+",
                 b"1\nend\n"]
        parser = CoordinateReader()
        out = []
        for part in parts:
            out.extend(parser.feed(part))
        out.extend(parser.feed(b"", final=True))
        self.assertEqual(parser.errors, [])
        self.assertEqual(out[0]["cost"][0][0], 15.0)
        # Byte-at-a-time gives the identical value.
        data = b"".join(parts)
        bytewise, bparser = feed_all(data, chunk=1)
        self.assertEqual(bparser.errors, [])
        self.assertEqual(bytewise[0]["cost"][0][0], 15.0)

    def test_negative_and_decimal_shapes(self):
        text = (b"problem z n 1 m 2 epsilon .5 entries 2\n"
                b"a 1\nb .5 .5\n0 0 -2.0\n0 1 +3.0\nend\n")
        parsed = feed_all(text)[0][0]
        self.assertEqual(parsed["cost"], [[-2.0, 3.0]])

    def test_zero_entries(self):
        text = b"problem z n 2 m 2 epsilon 0.3 entries 0\na .5 .5\nb .5 .5\nend\n"
        parsed = feed_all(text)[0][0]
        self.assertEqual(parsed["cost"], [[0.0, 0.0], [0.0, 0.0]])
        self.assertTrue(evaluate(parsed)["converged"])


class SymmetricSquare(unittest.TestCase):
    def test_fixture_roundtrip(self):
        record = symmetric_fixture()
        out, parser = feed_all(coordinate_text(record).encode())
        self.assertEqual(parser.errors, [])
        self.assertEqual(out[0]["cost"], record["cost"])
        self.assertTrue(evaluate(out[0])["converged"])

    def test_mirror_diagonal_and_both_halves(self):
        text = (b"problem q n 3 m 3 epsilon 0.3 symmetric entries 5\n"
                b"a 1 1 1\nb 1 1 1\n"
                b"0 0 1.0\n0 1 2.0\n1 0 3.0\n1 2 4.0\n2 2 5.0\nend\n")
        cost = feed_all(text)[0][0]["cost"]
        self.assertEqual(cost[0][0], 1.0)               # diagonal once
        self.assertEqual(cost[2][2], 5.0)
        # Both halves declared: each shared cell sums every actual contribution.
        self.assertEqual(cost[0][1], 2.0 + 3.0)
        self.assertEqual(cost[1][0], 2.0 + 3.0)
        self.assertEqual(cost[1][2], 4.0)
        self.assertEqual(cost[2][1], 4.0)
        self.assertEqual(cost[1][1], 0.0)               # never declared stays zero
        self.assertEqual(cost[0][2], 0.0)
        self.assertEqual(cost[2][0], 0.0)

    def test_single_off_diagonal_mirrors_to_transpose(self):
        # Only the upper triangle is declared: the value must appear in both
        # (i,j) and (j,i), and a diagonal statement counts just once.
        text = (b"problem q n 3 m 3 epsilon 0.3 symmetric entries 2\n"
                b"a 1 1 1\nb 1 1 1\n0 1 2.0\n2 2 5.0\nend\n")
        cost = feed_all(text)[0][0]["cost"]
        self.assertEqual(cost[0][1], 2.0)
        self.assertEqual(cost[1][0], 2.0)
        self.assertEqual(cost[2][2], 5.0)
        self.assertEqual(cost[0][0], 0.0)

    def test_repeated_diagonal_counts_once_per_statement(self):
        text = (b"problem q n 2 m 2 epsilon 0.3 symmetric entries 2\n"
                b"a .5 .5\nb .5 .5\n0 0 1.0\n0 0 2.0\nend\n")
        cost = feed_all(text)[0][0]["cost"]
        self.assertEqual(cost[0][0], 3.0)
        self.assertEqual(cost[0][1], 0.0)

    def test_symmetric_requires_square(self):
        text = (b"problem q n 2 m 3 epsilon 0.3 symmetric entries 0\n"
                b"a .5 .5\nb 1 1 1\nend\n")
        out, parser = feed_all(text)
        self.assertEqual(out, [])
        self.assertTrue(any("square" in e["error"] for e in parser.errors))


class Rejection(unittest.TestCase):
    def _rejected(self, text):
        out, parser = feed_all(text)
        self.assertEqual(out, [])
        self.assertTrue(parser.errors)
        return parser.errors

    def test_out_of_range_coordinate(self):
        text = (b"problem x n 2 m 2 epsilon .2 entries 1\na .5 .5\nb .5 .5\n"
                b"2 0 1\nend\n")
        self.assertTrue(any("outside" in e["error"] for e in self._rejected(text)))

    def test_declared_count_mismatch(self):
        text = (b"problem x n 2 m 2 epsilon .2 entries 2\na .5 .5\nb .5 .5\n"
                b"0 0 1\nend\n")
        self.assertTrue(any("count" in e["error"] for e in self._rejected(text)))

    def test_truncated_number(self):
        text = (b"problem x n 2 m 2 epsilon .2 entries 1\na .5 .5\nb .5 .5\n"
                b"0 0 1.2x\nend\n")
        self.assertTrue(any("number syntax" in e["error"] for e in self._rejected(text)))

    def test_nonfinite_sum_rejected(self):
        text = (b"problem x n 2 m 2 epsilon .2 entries 2\na .5 .5\nb .5 .5\n"
                b"0 0 1e308\n0 0 1e308\nend\n")
        self.assertTrue(any("nonfinite" in e["error"] for e in self._rejected(text)))

    def test_truncated_stream_is_hard_failure(self):
        data = (b"problem g n 1 m 1 epsilon .2 entries 1\na 1\nb 1\n0 0 9\nend\n"
                b"problem t n 1 m 1 epsilon .2 entries 1\na 1\nb 1\n0 0 1.5e")
        parser = CoordinateReader()
        good = parser.feed(data.split(b"problem t")[0], final=False)
        self.assertEqual([g["id"] for g in good], ["g"])
        with self.assertRaises(ValueError):
            parser.feed(b"problem t n 1 m 1 epsilon .2 entries 1\na 1\nb 1\n0 0 1.5e",
                        final=True)
        self.assertTrue(parser.failed)

    def test_previous_complete_problem_survives(self):
        stream = (
            b"problem g1 n 1 m 1 epsilon .2 entries 1\na 1\nb 1\n0 0 7\nend\n"
            b"problem bad n 2 m 2 epsilon .2 entries 9\na .5 .5\nb .5 .5\n0 0 1\nend\n"
            b"problem g2 n 1 m 1 epsilon .2 entries 0\na 1\nb 1\nend\n")
        out, parser = feed_all(stream)
        self.assertEqual([g["id"] for g in out], ["g1", "g2"])
        self.assertTrue(any("count" in e["error"] for e in parser.errors))

    def test_failed_reader_refuses_more(self):
        parser = CoordinateReader()
        with self.assertRaises(ValueError):
            parser.feed(b"problem x n 1 m 1 epsilon .2 entries 0\na 1\nb 1\n", final=True)
        with self.assertRaises(ValueError):
            parser.feed(b"problem y n 1 m 1 epsilon .2 entries 0\na 1\nb 1\nend\n")


class ExplicitValidation(unittest.TestCase):
    def test_accepts_record(self):
        record = coordinate_fixture(3, 2)
        self.assertIs(validate_explicit(record), record)

    def test_rejects_bad_shapes_and_values(self):
        good = coordinate_fixture(2, 2)
        for mutate in (
            lambda r: r["cost"][0].pop(),
            lambda r: r["cost"][0].__setitem__(0, math.nan),
            lambda r: r["a"].__setitem__(0, 0.0),
            lambda r: r.update(epsilon=0.0),
            lambda r: r.update(b=[0.6, 0.6]),
            lambda r: r.pop("id"),
        ):
            record = json.loads(json.dumps(good, allow_nan=True))
            mutate(record)
            with self.assertRaises(ValueError):
                validate_explicit(record)


class TrainingEquivalence(unittest.TestCase):
    def _explicit_from_embedding(self, embedding_record):
        # The explicit dense cost equals the embedding squared-distance matrix.
        from masslab import distances
        cost = distances(embedding_record)
        return dict(id=embedding_record["id"], cost=cost, a=embedding_record["a"],
                    b=embedding_record["b"], epsilon=embedding_record["epsilon"])

    def test_scale_update_equals_explicit_matrix_reference_to_tolerance(self):
        embedding = [fixture(5, 4, k) for k in (18, 19)]
        explicit = [self._explicit_from_embedding(row) for row in embedding]
        model = dict(theta=0.35, velocity=0.12, iteration=2)
        # Same math whether the cost surface arrives as embeddings, as an
        # explicit matrix, or as coordinate text.
        reference = step(model, explicit, 1)
        embedding_update = step(model, embedding, 1)
        text = b"".join(coordinate_text(row).encode() for row in explicit)
        parsed, parser = feed_all(text)
        self.assertEqual(parser.errors, [])
        text_update = step(model, parsed, 1)
        for key in ("theta", "velocity", "iteration"):
            self.assertAlmostEqual(reference[key], embedding_update[key], delta=1e-8)
            self.assertAlmostEqual(reference[key], text_update[key], delta=1e-8)

    def test_explicit_matrix_scaled_identically_to_distance(self):
        row = fixture(4, 3)
        explicit = self._explicit_from_embedding(row)
        theta = 0.4
        from_embedding = evaluate(row, theta)
        from_explicit = evaluate(explicit, theta)
        self.assertEqual(from_explicit["plan"], from_embedding["plan"])
        self.assertAlmostEqual(from_explicit["value"], from_embedding["value"], delta=1e-8)
        self.assertAlmostEqual(from_explicit["gradient"], from_embedding["gradient"],
                               delta=1e-8)

    def test_explicit_gradient_matches_finite_difference(self):
        # A non-distance explicit matrix still yields a valid scale gradient.
        record = coordinate_fixture(6, 5)
        h = 1e-5
        analytic = evaluate(record)["gradient"]
        finite = (evaluate(record, h)["value"]
                  - evaluate(record, -h)["value"]) / (2 * h)
        self.assertAlmostEqual(analytic, finite, places=7)

    def test_multiprocess_matches_single_process(self):
        explicit = [coordinate_fixture(4, 3, k) for k in (18, 19)]
        model = dict(theta=0.0, velocity=0.0, iteration=0)
        self.assertEqual(step(model, explicit, 1), step(model, explicit, 2))

    def test_source_target_order_preserved(self):
        record = coordinate_fixture(4, 3)
        parsed = feed_all(coordinate_text(record).encode())[0][0]
        self.assertEqual([len(row) for row in parsed["cost"]], [3, 3, 3, 3])
        # Row marginals follow source order (a), column marginals target order (b).
        plan = evaluate(parsed)["plan"]
        for i, mass in enumerate(record["a"]):
            self.assertAlmostEqual(sum(plan[i]), mass, places=9)
        for j, mass in enumerate(record["b"]):
            self.assertAlmostEqual(sum(row[j] for row in plan), mass, places=9)


class Cli(unittest.TestCase):
    def _run(self, argv, files):
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name, content in files.items():
                path = Path(directory) / name
                path.write_bytes(content)
                paths[name] = str(path)
            resolved = [paths[a] if a in paths else a for a in argv]
            with mock.patch("sys.argv", ["masslab.py"] + resolved):
                buf, err = io.StringIO(), io.StringIO()
                with redirect_stdout(buf), redirect_stderr(err):
                    try:
                        main()
                    except SystemExit as exit_code:
                        return buf.getvalue(), err.getvalue(), exit_code.code
            return buf.getvalue(), err.getvalue(), 0

    def test_coordinate_fixture_command(self):
        out, _, code = self._run(["coordinate-fixture"], {})
        self.assertEqual(code, 0)
        records, parser = feed_all(out.encode())
        self.assertEqual(parser.errors, [])
        self.assertEqual((len(records[0]["cost"]), len(records[0]["cost"][0])), (24, 20))

    def test_solve_autodetects_coordinate_text(self):
        record = coordinate_fixture(4, 3)
        out, err, code = self._run(["solve", "case.txt"],
                                   {"case.txt": coordinate_text(record).encode()})
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIsInstance(payload, list)
        self.assertTrue(payload[0]["converged"])

    def test_train_and_report(self):
        records = [coordinate_fixture(4, 3, k) for k in (18, 19)]
        text = b"".join(coordinate_text(r).encode() for r in records)
        out, _, code = self._run(["train", "cases.txt"], {"cases.txt": text})
        self.assertEqual(code, 0)
        trained = json.loads(out)
        self.assertEqual(trained["iteration"], 1)
        report, _, report_code = self._run(["report", "cases.txt"], {"cases.txt": text})
        self.assertEqual(report_code, 0)
        self.assertEqual(json.loads(report)["records"], 2)

    def test_rejected_block_exit_code(self):
        good = coordinate_text(coordinate_fixture(2, 2)).encode()
        bad = (b"problem broken n 2 m 2 epsilon .2 entries 9\n"
               b"a .5 .5\nb .5 .5\n0 0 1\nend\n")
        out, err, code = self._run(["report", "mixed.txt"], {"mixed.txt": good + bad})
        self.assertEqual(code, 2)
        self.assertIn("rejected", err)
        self.assertEqual(json.loads(out)["records"], 1)

class FileStreaming(unittest.TestCase):
    def test_coordinate_records_stream_from_file(self):
        records = [coordinate_fixture(4, 3, k) for k in (18, 19)]
        text = b"".join(coordinate_text(r).encode() for r in records)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.txt"
            path.write_bytes(text)
            streamed = list(coordinate_records(str(path), chunk=7))
        self.assertEqual([r["id"] for r in streamed],
                         [r["id"] for r in records])
        for parsed, original in zip(streamed, records):
            self.assertEqual(parsed["cost"], original["cost"])

    def test_load_batch_detects_format(self):
        with tempfile.TemporaryDirectory() as directory:
            coord_path = Path(directory) / "c.txt"
            coord_path.write_bytes(b"# leading comment\n"
                                   + coordinate_text(coordinate_fixture(2, 2)).encode())
            batch, errors = load_batch(str(coord_path))
            self.assertEqual(errors, [])
            self.assertIn("cost", batch[0])
            json_path = Path(directory) / "j.ndjson"
            json_path.write_text(json.dumps(fixture(2, 2)) + "\n")
            batch, errors = load_batch(str(json_path))
            self.assertEqual(errors, [])
            self.assertIn("x", batch[0])


class LegacyReaderUnchanged(unittest.TestCase):
    def test_json_reader_still_works(self):
        raw = (json.dumps(fixture(2, 3)) + "\n").encode()
        records = Reader().feed(raw, final=True)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], fixture(2, 3)["id"])


if __name__ == "__main__":
    unittest.main()
