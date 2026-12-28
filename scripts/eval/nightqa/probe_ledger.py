"""Run the sibling backend's V22/V23 ledger offline with H2, Java 21 and cached jars.

From fit-core-ai: python -m scripts.eval.nightqa.probe_ledger
No Spring application, backend build, Gradle task or real data source is started.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT.parent / "fit-core-backend" / "src/main"
PACKAGE = "com.fitcore.api.domain.trainer.cost"
SOURCE = BACKEND / "java" / PACKAGE.replace(".", "/")
TESTS = ROOT / "tests/evaluation"
CACHE = (
    Path(os.getenv("GRADLE_USER_HOME", Path.home() / ".gradle"))
    / "caches/modules-2/files-2.1"
)


def jar(group, name, version):
    files = list(
        (CACHE / group / name / version).glob("*/" + name + "-" + version + ".jar")
    )
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected one cached artifact {group}:{name}:{version}"
        )
    return str(files[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--daily", action="store_true", help="probe V21 daily quotas instead"
    )
    daily = parser.parse_args().daily
    jars = [
        jar("org.springframework", "spring-" + name, "7.0.7")
        for name in ["core", "beans", "context", "jdbc", "tx"]
    ]
    jars.extend(
        [
            jar("org.slf4j", "slf4j-api", "2.0.17"),
            jar("commons-logging", "commons-logging", "1.3.6"),
            jar("com.fasterxml.jackson.core", "jackson-annotations", "2.21"),
            jar("com.h2database", "h2", "2.4.240"),
        ]
    )
    processor = jar("org.projectlombok", "lombok", "1.18.46")
    files = sorted(
        p for p in SOURCE.glob("*.java") if p.name != "AiBudgetAdminController.java"
    )
    sql = [
        BACKEND / "resources/db/migration" / f
        for f in ["V22__ai_budget.sql", "V23__ai_dispatch_claims.sql"]
    ]
    entry = PACKAGE + ".BudgetProbe"
    probe = TESTS / "BudgetProbe.java"
    if daily:
        files = [
            SOURCE.parent / "paid" / (name + ".java")
            for name in ["PaidAiFeature", "PaidAiLedger"]
        ]
        sql = [BACKEND / "resources/db/migration/V21__ai_request_limits.sql"]
        entry = PACKAGE.rsplit(".", 1)[0] + ".paid.DailyQuotaProbe"
        probe = TESTS / "DailyQuotaProbe.java"
    fingerprint = sha256()
    for source in files + sql:
        fingerprint.update(source.read_bytes())
    print("Backend source digest:", fingerprint.hexdigest(), flush=True)
    scratch = TESTS / ".artifacts" / "nightqa"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as output:
        cp = os.pathsep.join([output, processor, *jars])
        run(
            [
                "javac",
                "--release",
                "21",
                "-encoding",
                "UTF-8",
                "-d",
                output,
                "-classpath",
                cp,
                "-processorpath",
                processor,
                *files,
                probe,
            ],
            check=True,
        )
        run(
            ["java", "-ea", "-classpath", cp, entry, *sql],
            check=True,
            timeout=60,
        )


if __name__ == "__main__":
    main()
