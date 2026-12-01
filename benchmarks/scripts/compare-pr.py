# SPDX-License-Identifier: Apache-2.0
"""Generate one TPC fixture and interleave two versions of the Parquet benchmark."""

import argparse
import csv
import json
import platform
from pathlib import Path
from statistics import median
import subprocess


SUITES = {"tpch": (8, 22), "tpcds": (24, 99)}
ARMS = ("base", "head")
PAIRS = 2
SAMPLES_PER_RUN = 2


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def generate(args):
    args.data.mkdir(parents=True)
    database = args.data.with_suffix(".duckdb")
    generate_sql = "dbgen" if args.suite == "tpch" else "dsdgen"
    duckdb = [str(args.duckdb.resolve()), "-batch", "-bail", "-no-stdin", str(database)]

    def run(sql):
        return subprocess.check_output([*duckdb, "-noheader", "-list", "-c", sql], text=True)

    run(f"LOAD {sql_string(args.extension.resolve())}; CALL {generate_sql}(sf={args.scale});")
    tables = run("SHOW TABLES;").splitlines()
    if len(tables) != SUITES[args.suite][0] or not all(table.isidentifier() for table in tables):
        raise ValueError(f"Unexpected {args.suite} tables: {tables}")
    writes = []
    for table in sorted(tables):
        path = args.data / f"{table}.parquet"
        writes.append(
            f'COPY "{table}" TO {sql_string(path)} '
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880);"
        )
    run("\n".join(writes))


def run_query(args, arm, query, pair):
    label = f"q{query:02d}-{pair + 1}-{arm}"
    samples = args.output / f"{label}.jsonl"
    log = args.output / f"{label}.log"
    command = [
        str(getattr(args, arm).resolve()), "--suite", args.suite, "--file", str(args.data),
        f"--{args.suite}-sql-dir", str(args.sql), "--arms", "vortex-parquet",
        "--queries", str(query - 1), "--cache", "flushed", "--warmup", "1",
        "--measured", str(SAMPLES_PER_RUN), "--samples-out", str(samples),
    ]
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=600)
    if result.returncode:
        raise RuntimeError(f"{label} exited with {result.returncode}\n{log.read_text()[-4000:]}")

    records = [json.loads(line) for line in samples.read_text().splitlines()]
    answers = [record for record in records if record["kind"] == "answer"]
    timings = [record for record in records if record["kind"] == "sample"]
    if (
        len(answers) != 1 or len(timings) != SAMPLES_PER_RUN
        or any(
            record["arm"] != "vortex-parquet" or record["label"] != f"q{query}"
            or record["failed"] for record in [*answers, *timings]
        )
        or any(
            timing["iteration"] != iteration or not isinstance(timing["ns"], int)
            or timing["ns"] <= 0 or timing["rows"] != answers[0]["rows"]
            for iteration, timing in enumerate(timings)
        )
    ):
        raise ValueError(f"Incomplete or invalid samples in {samples}")
    return answers[0], [timing["ns"] for timing in timings]


def verify(query, answers):
    if any(not isinstance(answer["rows"], int) for answer in answers):
        raise ValueError(f"Q{query} has no row count")
    if len({answer["rows"] for answer in answers}) != 1:
        raise ValueError(f"Q{query} has different row counts between runs")
    if any(answer["unstable"] or answer["digest"] is None for answer in answers):
        raise ValueError(f"Q{query} did not produce a stable answer digest")
    if len({answer["digest"] for answer in answers}) != 1:
        raise ValueError(f"Q{query} has different answer digests between runs")
    return "digest"


def compare(args):
    args.output.mkdir(parents=True)
    (args.output / "inputs.json").write_text(json.dumps({
        "suite": args.suite, "scale": args.scale, "base": args.base_sha, "head": args.head_sha,
        "platform": platform.platform(), "pairs": PAIRS, "timed_samples_per_run": SAMPLES_PER_RUN,
    }, indent=2) + "\n")

    count = SUITES[args.suite][1]
    rows = []
    for query in range(1, count + 1):
        answers = []
        times = {arm: [] for arm in ARMS}
        for pair in range(PAIRS):
            order = ARMS if (query + pair) % 2 else ARMS[::-1]
            for arm in order:
                answer, samples = run_query(args, arm, query, pair)
                answers.append(answer)
                times[arm].extend(samples)
        verification = verify(query, answers)
        base, head = (median(times[arm]) / 1e6 for arm in ARMS)
        change = (head / base - 1) * 100
        rows.append({
            "query": query, "base_ms": base, "head_ms": head,
            "change_percent": change, "verification": verification,
        })
        print(f"{args.suite} Q{query:02d} {base:.2f} → {head:.2f} ms ({change:+.1f}%)", flush=True)

    with (args.output / "comparison.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    base = sum(row["base_ms"] for row in rows) / 1000
    head = sum(row["head_ms"] for row in rows) / 1000
    summary = [
        f"### {args.suite.upper()} SF{args.scale} · DataFusion over vortex-parquet",
        "",
        f"Base {args.base_sha} · head {args.head_sha}",
        "",
        f"Sum of {count} per-query wall-time medians **{base:.2f} s → {head:.2f} s** "
        f"(**{(head / base - 1) * 100:+.2f}%**).",
        "",
        f"Verified {count} answer digests.",
        "",
        "| Query | Base | Head | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        summary.append(
            f"| Q{row['query']:02d} | {row['base_ms']:.2f} ms | {row['head_ms']:.2f} ms "
            f"| {row['change_percent']:+.2f}% |"
        )
    (args.output / "summary.md").write_text("\n".join(summary) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generator = commands.add_parser("generate")
    comparison = commands.add_parser("compare")
    for command in (generator, comparison):
        command.add_argument("--suite", choices=SUITES, required=True)
        command.add_argument("--scale", type=int, required=True)
        command.add_argument("--data", type=Path, required=True)
    for name in ("duckdb", "extension"):
        generator.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base", "head", "sql", "output"):
        comparison.add_argument(f"--{name}", type=Path, required=True)
    for arm in ARMS:
        comparison.add_argument(f"--{arm}-sha", required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
