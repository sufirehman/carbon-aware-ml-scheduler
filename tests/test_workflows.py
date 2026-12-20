"""Operations guard rails (docs/OPERATIONS.md): only the manual workflow migrates production,
and dependency updates are grouped, monthly and never auto-merged."""
from pathlib import Path

import yaml

GITHUB = Path(__file__).resolve().parent.parent / ".github"


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # YAML 1.1 reads the key `on` as True
    return data


def test_only_the_manual_migrate_workflow_runs_migrations():
    workflows = (GITHUB / "workflows").glob("*.yml")
    migrating = {p.name for p in workflows if "upgrade head" in p.read_text(encoding="utf-8")}
    assert migrating == {"migrate.yml"}
    migrate = _load(GITHUB / "workflows" / "migrate.yml")
    assert set(migrate["on"]) == {"workflow_dispatch"}
    assert migrate["jobs"]["migrate"]["if"] == "inputs.confirm == 'migrate'"


def test_dependabot_monthly_grouped_no_auto_merge():
    config = yaml.safe_load((GITHUB / "dependabot.yml").read_text(encoding="utf-8"))
    for update in config["updates"]:
        assert update["schedule"]["interval"] == "monthly"
        assert update["groups"]
    workflows = " ".join(p.read_text(encoding="utf-8") for p in (GITHUB / "workflows").glob("*.yml"))
    assert "merge" not in workflows.lower()
