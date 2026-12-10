import json
import statistics
import time
import resource
from masslab import (CoordinateReader, coordinate_fixture, coordinate_text,
                     evaluate, fixture, step, symmetric_fixture)

COORDINATE_LIMIT_MS = 0.86


def main():
    row = fixture(128, 96)
    runs = []
    for _ in range(5):
        start = time.perf_counter_ns()
        result = evaluate(row)
        runs.append(time.perf_counter_ns() - start)
    model = dict(theta=0., velocity=0., iteration=0)
    batch = [fixture(12, 9, k) for k in range(18, 22)]
    one = step(model, batch, 1)
    three = step(model, batch, 2)
    assert one == three

    # Seed-18 24x20 full-coordinate cost read from its coordinate text.
    record = coordinate_fixture()
    text = coordinate_text(record).encode()
    parsed = CoordinateReader().feed(text, final=True)
    assert len(parsed) == 1
    coord = parsed[0]
    assert coord["cost"] == record["cost"]
    coord_result = evaluate(coord)
    coord_runs = []
    for _ in range(3):
        start = time.perf_counter_ns()
        evaluate(coord)
        coord_runs.append((time.perf_counter_ns() - start) / 1e6)
    coord_median = statistics.median(coord_runs)
    assert coord_median <= COORDINATE_LIMIT_MS, coord_median

    # Symmetric text reproduces its dense matrix, including mirrored entries.
    sym = symmetric_fixture()
    sym_record = CoordinateReader().feed(coordinate_text(sym).encode(), final=True)[0]
    assert sym_record["cost"] == sym["cost"]

    print(json.dumps(dict(
        shape=[128, 96], times_ns=runs, median_ns=statistics.median(runs),
        residual=result["residual"], converged=result["converged"],
        multiprocess_exact=one == three,
        coordinate_shape=[24, 20], coordinate_seed=18,
        coordinate_converged=coord_result["converged"],
        coordinate_iterations=coord_result["iterations"],
        coordinate_solve_ms=coord_runs,
        coordinate_median_ms=coord_median,
        coordinate_limit_ms=COORDINATE_LIMIT_MS,
        symmetric_duplicate_exact=sym_record["cost"] == sym["cost"],
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ), indent=2))


if __name__ == "__main__":
    main()
