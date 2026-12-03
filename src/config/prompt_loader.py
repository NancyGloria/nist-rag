from pathlib import Path

import yaml
from langchain_core.prompts import ChatPromptTemplate

PROMPTS_FILE = Path(__file__).parent / "prompts.yaml"


def load_config():
    with open(PROMPTS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_decline_message():
    return load_config()["decline_message"]


def get_prompt(version=None):
    """Return (prompt, version_name). Uses active_version unless one is given."""
    cfg = load_config()
    version = version or cfg["active_version"]
    v = cfg["versions"][version]
    system = v["system"].replace("{decline_message}", cfg["decline_message"])
    prompt = ChatPromptTemplate.from_messages(
        [("system", system), ("human", v["human"])]
    )
    return prompt, version