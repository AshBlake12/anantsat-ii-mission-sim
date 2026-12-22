"""INI reader for config/sim.cfg.

"[section]" headers, "key = value" lines, '#' comments. Values are looked up as
"section.key". Ordered entries per section are kept for list-like sections
([targets], [mass_budget]). Keys read are tracked so unknown keys can be
reported.
"""
from __future__ import annotations


def parse_list(s: str) -> list[float]:
    return [float(x) for x in (p.strip() for p in s.split(",")) if x]


class Ini:
    """Minimal INI reader that remembers which keys were used."""
    def __init__(self, text: str = "", path: str = "config"):
        self.kv: dict[str, str] = {}
        self.sections: dict[str, list[tuple[str, str]]] = {}
        self.used: set[str] = set()
        self.raw = ""
        if text:
            self.parse(text, path)

    @classmethod
    def load(cls, path: str) -> "Ini":
        with open(path) as f:
            return cls(f.read(), path)

    def parse(self, text: str, path: str = "config"):
        self.raw = text
        sec = ""
        for ln, line in enumerate(text.splitlines(), 1):
            if "#" in line:
                line = line[: line.index("#")]
            line = line.strip()
            if not line:
                continue
            if line.startswith("["):
                sec = line[1: line.index("]")].strip()
                continue
            if "=" not in line:
                raise ValueError(f"{path}:{ln}: expected key = value")
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            self.kv[f"{sec}.{k}"] = v
            self.sections.setdefault(sec, []).append((k, v))

    def has(self, k: str) -> bool:
        return k in self.kv

    def str(self, k: str, default: str) -> str:
        self.used.add(k)
        return self.kv.get(k, default)

    def num(self, k: str, default: float) -> float:
        """Numeric value of section.key, or default."""
        self.used.add(k)
        if k not in self.kv:
            return float(default)
        try:
            return float(self.kv[k])
        except ValueError:
            raise ValueError(f"config: '{k}' is not a number: {self.kv[k]}") from None

    def flag(self, k: str, default: bool) -> bool:
        v = self.str(k, "true" if default else "false")
        return v in ("true", "1", "yes", "on")

    def list(self, k: str, default: list[float]) -> list[float]:
        self.used.add(k)
        return parse_list(self.kv[k]) if k in self.kv else list(default)

    def warn_unused(self, list_sections: set[str]) -> str:
        """Text listing keys that were set but never read."""
        out = ""
        for k in sorted(self.kv):
            sec = k.split(".", 1)[0]
            if sec in list_sections:
                continue
            if k not in self.used:
                out += f"warning: unknown config key '{k}'\n"
        return out
