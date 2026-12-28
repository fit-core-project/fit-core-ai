"""Run a single H2 integration test in a temporary archive of the sibling BE HEAD.

No environment file, provider transport, production profile or external DB is used.
Requires Java 21 and Gradle 9.4.1 with cached dependencies. No wrapper download.
"""

import os
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from .corpus import EVAL, ROOT, RUNS

PROJECT = ROOT.parent / "fit-core-backend"
PROBE = "ConsentBudgetProbeTest"
PACKAGE = "com.fitcore.api.domain.trainer.paid"


def main():
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "PATHEXT",
            "SYSTEMROOT",
            "SYSTEMDRIVE",
            "COMSPEC",
            "WINDIR",
            "TEMP",
            "TMP",
            "JAVA_HOME",
            "USERPROFILE",
            "HOME",
            "HOMEDRIVE",
            "HOMEPATH",
            "GRADLE_USER_HOME",
            "LOCALAPPDATA",
            "APPDATA",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "NUMBER_OF_PROCESSORS",
        }
    }
    cache = Path(env.get("GRADLE_USER_HOME", Path.home() / ".gradle"))
    launcher = next(
        (cache / "wrapper/dists").glob(
            "gradle-9.4.1-bin/*/gradle-9.4.1/lib/gradle-launcher-9.4.1.jar"
        )
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True
    ).strip()
    print("Isolated backend", commit, flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RUNS) as tmp:
        root = Path(tmp)
        archive = root / "backend.zip"
        subprocess.run(
            [
                "git",
                "archive",
                "--format=zip",
                "--output=" + str(archive),
                commit,
                "--",
                "settings.gradle",
                "build.gradle",
                "src/main",
                "src/test/resources",
            ],
            cwd=PROJECT,
            check=True,
        )
        with ZipFile(archive) as snapshot:
            snapshot.extractall(root)
        config = (root / "src/test/resources/application-test.yml").read_text(
            encoding="utf-8"
        )
        if "jdbc:h2:mem:" not in config:
            raise ValueError("test profile must use H2")
        target = root / "src/test/java" / PACKAGE.replace(".", "/")
        target.mkdir(parents=True)
        shutil.copyfile(EVAL / (PROBE + ".java"), target / (PROBE + ".java"))
        result = subprocess.run(
            [
                "java",
                "-cp",
                str(launcher),
                "org.gradle.launcher.GradleMain",
                "--no-daemon",
                "--offline",
                "--max-workers=2",
                "--console=plain",
                "test",
                "--tests",
                PACKAGE + "." + PROBE,
            ],
            cwd=root,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        reports = list(
            (root / "build/test-results/test").glob("TEST-*" + PROBE + ".xml")
        )
        if not reports:
            for line in (result.stdout + result.stderr).splitlines():
                if re.search(
                    "error:|symbol:|location:|does not exist|Could not|^>|^Caused by:|^Exception|^Error:",
                    line,
                ):
                    print(line[:200])
            raise SystemExit("No isolated H2 report")
        suite = ElementTree.parse(reports[0]).getroot()
        print(
            {
                k: suite.get(k)
                for k in ("tests", "failures", "errors", "skipped", "time")
            }
        )
        if (
            result.returncode
            or suite.get("tests") != "1"
            or any(suite.get(k) != "0" for k in ("failures", "errors", "skipped"))
        ):
            for item in suite.iter("failure"):
                print(item.get("type"))
                for line in (item.text or "").splitlines():
                    if PROBE + ".java:" in line or re.search(
                        r"(expected|but was):\s*\d+", line
                    ):
                        print(line.strip()[:180])
            raise SystemExit(1)


if __name__ == "__main__":
    main()
