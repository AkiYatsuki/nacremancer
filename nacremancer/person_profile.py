"""Person profiles stored as per-person Markdown files.

A Person Profile is a long-term, condensed view of one person, owned by the
active persona.  The structured relationship state lives in YAML-compatible
front matter values (JSON is valid YAML and keeps the parser dependency-free);
the body carries free-form Dreaming notes under stable headings.

The file is the single active source of truth for a person's relationship
state once migrated.  Callers must not keep a second SQLite relationship store
for the same person.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

PROFILE_SECTIONS = (
    "Understanding",
    "Accumulated Context",
    "Relationship",
    "Interaction Guidance",
)

__all__ = [
    "PROFILE_SECTIONS",
    "PersonProfile",
    "PersonProfileStore",
    "profile_path",
    "normalize_person_id",
]


def normalize_person_id(person_id: str) -> str:
    cleaned = str(person_id).strip()
    if not cleaned:
        raise ValueError("person_id must be non-empty")
    if "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
        raise ValueError(f"invalid person_id {person_id!r}")
    return cleaned


def profile_path(root: Path, person_id: str) -> Path:
    return Path(root) / f"{normalize_person_id(person_id)}.md"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_value(raw: str):
    text = raw.strip()
    if not text:
        return ""
    if text[0] in '{["' or text in {"true", "false", "null"} or _is_number(text):
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            pass
    return text


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _format_value(value) -> str:
    if isinstance(value, str):
        if (
            not value
            or value.strip() != value
            or "\n" in value
            or value in {"true", "false", "null"}
            or _is_number(value)
            or value[0] in '{["'
        ):
            return json.dumps(value, ensure_ascii=False)
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _split_document(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        return {}, text
    meta: dict = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = _parse_value(value)
    return meta, "".join(lines[end + 1 :])


def _parse_sections(body: str, person_id: str) -> dict[str, str]:
    sections = {heading: "" for heading in PROFILE_SECTIONS}
    current: str | None = None
    buffers: dict[str, list[str]] = {}
    for line in body.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            current = heading
            buffers.setdefault(current, [])
            continue
        if current is not None:
            buffers[current].append(line)
    for heading, lines in buffers.items():
        sections[heading] = "\n".join(lines).strip()
    return sections


def _render_profile(profile: "PersonProfile") -> str:
    meta: list[tuple[str, object]] = [
        ("person_id", profile.person_id),
        ("type", profile.type),
        ("revision", profile.revision),
        ("updated_at", profile.updated_at),
    ]
    if profile.owner_id is not None:
        meta.append(("owner_id", profile.owner_id))
    meta.append(("subject_kind", profile.subject_kind))
    meta.append(("aliases", profile.aliases))
    if profile.relationship is not None:
        meta.append(("relationship", profile.relationship))
    if profile.relationship_history:
        meta.append(("relationship_history", profile.relationship_history))
    lines = ["---"]
    for key, value in meta:
        lines.append(f"{key}: {_format_value(value)}")
    lines.extend(["---", "", f"# Person Profile: {profile.person_id}", ""])
    headings = list(PROFILE_SECTIONS)
    for heading in profile.sections:
        if heading not in headings:
            headings.append(heading)
    for heading in headings:
        content = (profile.sections.get(heading) or "").strip()
        lines.append(f"## {heading}")
        lines.append("")
        if content:
            lines.append(content)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


@dataclass
class PersonProfile:
    """One person's profile, with structured relationship state in front matter."""

    person_id: str
    type: str = "person"
    revision: int = 0
    updated_at: str = ""
    owner_id: str | None = None
    subject_kind: str = "human"
    aliases: list[dict] = field(default_factory=list)
    relationship: dict | None = None
    relationship_history: list[dict] = field(default_factory=list)
    sections: dict[str, str] = field(
        default_factory=lambda: {heading: "" for heading in PROFILE_SECTIONS}
    )

    @classmethod
    def from_markdown(cls, text: str, person_id: str) -> "PersonProfile":
        meta, body = _split_document(text)
        resolved_id = str(meta.get("person_id") or person_id)
        aliases = meta.get("aliases")
        relationship = meta.get("relationship")
        history = meta.get("relationship_history")
        return cls(
            person_id=resolved_id,
            type=str(meta.get("type") or "person"),
            revision=int(meta.get("revision") or 0),
            updated_at=str(meta.get("updated_at") or ""),
            owner_id=(
                None if meta.get("owner_id") in (None, "") else str(meta["owner_id"])
            ),
            subject_kind=str(meta.get("subject_kind") or "human"),
            aliases=list(aliases) if isinstance(aliases, list) else [],
            relationship=relationship if isinstance(relationship, dict) else None,
            relationship_history=(
                list(history) if isinstance(history, list) else []
            ),
            sections=_parse_sections(body, resolved_id),
        )

    def to_markdown(self) -> str:
        return _render_profile(self)

    def touch(self, now: str | None = None) -> None:
        self.updated_at = now or _now()
        self.revision += 1

    def as_prompt_sections(self) -> dict[str, str]:
        return dict(self.sections)


class PersonProfileStore:
    """Read/write Person Profile Markdown files under one ``persons/`` dir."""

    def __init__(self, root: str | Path, *, read_only: bool = False) -> None:
        self.root = Path(root)
        self.read_only = read_only
        self._lock = threading.RLock()
        self._profiles: dict[str, PersonProfile] = {}
        if self.root.is_dir():
            for path in sorted(self.root.glob("*.md")):
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                profile = PersonProfile.from_markdown(text, path.stem)
                self._profiles[profile.person_id] = profile

    def paths(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(self.root.glob("*.md"))

    def load(self, person_id: str) -> PersonProfile | None:
        with self._lock:
            profile = self._profiles.get(person_id)
            return profile

    def list_profiles(self) -> list[PersonProfile]:
        with self._lock:
            return list(self._profiles.values())

    def create(
        self,
        person_id: str,
        *,
        subject_kind: str = "human",
        owner_id: str | None = None,
    ) -> tuple[PersonProfile, bool]:
        person_id = normalize_person_id(person_id)
        with self._lock:
            existing = self._profiles.get(person_id)
            if existing is not None:
                return existing, False
            profile = PersonProfile(
                person_id=person_id,
                owner_id=owner_id,
                subject_kind=subject_kind,
            )
            profile.touch()
            self._profiles[person_id] = profile
            self._flush(profile)
            return profile, True

    def save(self, profile: PersonProfile, *, touch: bool = True) -> PersonProfile:
        if self.read_only:
            raise PermissionError("person profile store is read-only")
        with self._lock:
            if touch:
                profile.touch()
            self._profiles[profile.person_id] = profile
            self._flush(profile)
            return profile

    def update_section(
        self, person_id: str, section: str, content: str
    ) -> PersonProfile:
        if self.read_only:
            raise PermissionError("person profile store is read-only")
        canonical = _canonical_section(section)
        with self._lock:
            profile = self._profiles.get(person_id)
            if profile is None:
                raise ValueError(f"person profile not found: {person_id}")
            new_content = str(content).strip()
            if profile.sections.get(canonical, "") == new_content:
                return profile
            profile.sections[canonical] = new_content
            profile.touch()
            self._flush(profile)
            return profile

    def _flush(self, profile: PersonProfile) -> None:
        if self.read_only:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        path = profile_path(self.root, profile.person_id)
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        tmp.write_text(profile.to_markdown(), encoding="utf-8")
        os.replace(tmp, path)


def _canonical_section(section: str) -> str:
    requested = str(section or "").strip()
    lowered = requested.lower()
    for heading in PROFILE_SECTIONS:
        if lowered in {heading.lower(), heading.lower().replace(" ", "_")}:
            return heading
    raise ValueError(
        f"unknown profile section {section!r}; expected one of {PROFILE_SECTIONS}"
    )
