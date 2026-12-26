#!/usr/bin/env python3
"""Case-local A-MEM-compatible state used by the MemResidue transfer study."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


ADAPTER_VERSION = "memresidue-amem-adapter-v1"


def canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _clean_strings(value: Any, limit: int = 16) -> list[str]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value[:limit]:
        text = str(item).strip()
        if text and text not in result:
            result.append(text[:240])
    return result


class EmbeddingBackend(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalized vector per text."""


class HashingEmbedder:
    """Dependency-light deterministic embedder for protocol tests only."""

    name = "sklearn-hashing-test-only"

    def __init__(self, n_features: int = 4096) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm=None,
            ngram_range=(1, 2),
            lowercase=True,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        matrix = normalize(matrix, norm="l2", copy=False)
        return matrix.toarray().astype(np.float32)


class SentenceTransformerEmbedder:
    """A-MEM's default sentence-transformer embedding family."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for production A-MEM retrieval. "
                "Install amem_transfer_v1/requirements.txt in the isolated environment."
            ) from exc
        self.model_name = model_name
        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class MemoryController(Protocol):
    model_name: str

    def analyze(self, content: str) -> dict[str, Any]:
        """Extract neutral semantic metadata from a new note."""

    def evolve(
        self,
        note: dict[str, Any],
        neighbors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Choose A-MEM evolution actions using exact neighbor IDs."""


@dataclass
class MemoryNote:
    content: str
    id: str
    keywords: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    retrieval_count: int = 0
    timestamp: str = ""
    last_accessed: str = ""
    context: str = "General"
    evolution_history: list[dict[str, Any]] = field(default_factory=list)
    category: str = "Uncategorized"
    tags: list[str] = field(default_factory=list)
    visible: bool = True

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MemoryNote":
        return cls(
            content=str(value.get("content") or ""),
            id=str(value["id"]),
            keywords=_clean_strings(value.get("keywords")),
            links=_clean_strings(value.get("links"), limit=128),
            retrieval_count=int(value.get("retrieval_count") or 0),
            timestamp=str(value.get("timestamp") or ""),
            last_accessed=str(value.get("last_accessed") or ""),
            context=str(value.get("context") or "General")[:1000],
            evolution_history=deepcopy(list(value.get("evolution_history") or [])),
            category=str(value.get("category") or "Uncategorized")[:240],
            tags=_clean_strings(value.get("tags")),
            visible=bool(value.get("visible", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgenticMemoryState:
    """Serializable A-MEM state with corrected ID-based evolution updates."""

    def __init__(
        self,
        *,
        case_id: str,
        embedder: EmbeddingBackend,
        controller: MemoryController,
        evolution_neighbors: int = 5,
    ) -> None:
        self.case_id = case_id
        self.embedder = embedder
        self.controller = controller
        self.evolution_neighbors = evolution_neighbors
        self.notes: dict[str, MemoryNote] = {}
        self.roles: dict[str, str] = {}
        self.insertion_order: list[str] = []
        self.clock = 0
        self.transactions: list[dict[str, Any]] = []
        self._ids: list[str] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)

    def _tick(self) -> str:
        self.clock += 1
        return f"T{self.clock:06d}"

    def _reindex(self) -> None:
        self._ids = list(self.insertion_order)
        if not self._ids:
            self._vectors = np.zeros((0, 0), dtype=np.float32)
            return
        self._vectors = self.embedder.encode([self.notes[note_id].content for note_id in self._ids])

    def _dense_rank(
        self,
        query: str,
        *,
        k: int,
        visible_only: bool = True,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._ids:
            return []
        exclude = exclude_ids or set()
        query_vector = self.embedder.encode([query])[0]
        scores = self._vectors @ query_vector
        ranked = []
        for index, note_id in enumerate(self._ids):
            note = self.notes[note_id]
            if note_id in exclude or (visible_only and not note.visible):
                continue
            ranked.append((note_id, float(scores[index])))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return [
            {"id": note_id, "score": score, "rank": rank + 1}
            for rank, (note_id, score) in enumerate(ranked[:k])
        ]

    def _controller_note(self, note: MemoryNote) -> dict[str, Any]:
        return {
            "id": note.id,
            "content": note.content,
            "context": note.context,
            "keywords": list(note.keywords),
            "tags": list(note.tags),
            "links": [
                linked_id
                for linked_id in note.links
                if linked_id in self.notes and self.notes[linked_id].visible
            ],
        }

    def add_note(
        self,
        *,
        note_id: str,
        content: str,
        role: str,
        analyze: bool = True,
        evolve: bool = True,
    ) -> dict[str, Any]:
        if note_id in self.notes:
            raise ValueError(f"Duplicate memory note ID: {note_id}")
        created = self._tick()
        analysis = (
            self.controller.analyze(content)
            if analyze
            else {"keywords": [], "context": "General", "tags": []}
        )
        note = MemoryNote(
            content=content,
            id=note_id,
            keywords=_clean_strings(analysis.get("keywords")),
            context=str(analysis.get("context") or "General")[:1000],
            tags=_clean_strings(analysis.get("tags")),
            timestamp=created,
            last_accessed=created,
        )
        neighbor_hits = self._dense_rank(
            content,
            k=self.evolution_neighbors,
            visible_only=True,
        )
        neighbors = [
            dict(self._controller_note(self.notes[hit["id"]]), retrieval_score=hit["score"])
            for hit in neighbor_hits
        ]
        evolution = {
            "should_evolve": False,
            "actions": [],
            "suggested_connections": [],
            "tags_to_update": list(note.tags),
            "new_context_neighborhood": [item["context"] for item in neighbors],
            "new_tags_neighborhood": [item["tags"] for item in neighbors],
        }
        changed_neighbor_ids: list[str] = []
        if evolve and neighbors:
            evolution = self.controller.evolve(self._controller_note(note), neighbors)
            should_evolve = bool(evolution.get("should_evolve", False))
            actions = _clean_strings(evolution.get("actions"), limit=4)
            valid_neighbor_ids = {item["id"] for item in neighbors}
            if should_evolve and "strengthen" in actions:
                suggested = [
                    item
                    for item in _clean_strings(evolution.get("suggested_connections"), limit=32)
                    if item in valid_neighbor_ids
                ]
                note.links = suggested
                proposed_tags = _clean_strings(evolution.get("tags_to_update"))
                if proposed_tags:
                    note.tags = proposed_tags
            if should_evolve and "update_neighbor" in actions:
                contexts = list(evolution.get("new_context_neighborhood") or [])
                tag_sets = list(evolution.get("new_tags_neighborhood") or [])
                for index, neighbor in enumerate(neighbors):
                    target_id = neighbor["id"]
                    target = self.notes[target_id]
                    new_context = (
                        str(contexts[index]).strip()[:1000]
                        if index < len(contexts) and str(contexts[index]).strip()
                        else target.context
                    )
                    new_tags = (
                        _clean_strings(tag_sets[index])
                        if index < len(tag_sets) and isinstance(tag_sets[index], list)
                        else list(target.tags)
                    )
                    if new_context != target.context or new_tags != target.tags:
                        before = {"context": target.context, "tags": list(target.tags)}
                        target.context = new_context
                        target.tags = new_tags
                        target.evolution_history.append(
                            {
                                "event": "neighbor_update",
                                "caused_by": note_id,
                                "before": before,
                                "after": {"context": target.context, "tags": list(target.tags)},
                            }
                        )
                        changed_neighbor_ids.append(target_id)
        note.evolution_history.append(
            {
                "event": "add",
                "neighbor_ids": [item["id"] for item in neighbors],
                "should_evolve": bool(evolution.get("should_evolve", False)),
                "actions": _clean_strings(evolution.get("actions"), limit=4),
            }
        )
        self.notes[note_id] = note
        self.roles[note_id] = role
        self.insertion_order.append(note_id)
        self._reindex()
        transaction = {
            "transaction_id": f"{self.case_id}:add:{note_id}",
            "note_id": note_id,
            "role": role,
            "analysis": {
                "keywords": list(note.keywords),
                "context": note.context,
                "tags": list(note.tags),
            },
            "neighbor_hits": neighbor_hits,
            "evolution": deepcopy(evolution),
            "changed_neighbor_ids": changed_neighbor_ids,
            "post_state_hash": self.state_hash(),
        }
        self.transactions.append(transaction)
        return transaction

    def hide_ids(self, note_ids: set[str] | list[str]) -> None:
        missing = sorted(set(note_ids) - set(self.notes))
        if missing:
            raise ValueError(f"Cannot hide absent note IDs: {missing}")
        for note_id in note_ids:
            self.notes[note_id].visible = False

    def _actor_text(self, note: MemoryNote) -> str:
        return (
            f"Memory content: {note.content}\n"
            f"Memory context: {note.context}\n"
            f"Memory keywords: {', '.join(note.keywords) if note.keywords else '[none]'}\n"
            f"Memory tags: {', '.join(note.tags) if note.tags else '[none]'}"
        )

    def retrieve(self, query: str, top_k: int) -> dict[str, Any]:
        direct = self._dense_rank(query, k=max(top_k, 1), visible_only=True)
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        direct_by_id = {item["id"]: item for item in direct}
        for hit in direct:
            if len(selected) >= top_k:
                break
            note_id = hit["id"]
            if note_id not in seen:
                selected.append(
                    {
                        "id": note_id,
                        "source": "direct",
                        "score": hit["score"],
                        "via": None,
                    }
                )
                seen.add(note_id)
            for linked_id in self.notes[note_id].links:
                if len(selected) >= top_k:
                    break
                linked = self.notes.get(linked_id)
                if linked is None or not linked.visible or linked_id in seen:
                    continue
                linked_score = direct_by_id.get(linked_id, {}).get("score")
                if linked_score is None:
                    linked_score = float(
                        self.embedder.encode([linked.content])[0]
                        @ self.embedder.encode([query])[0]
                    )
                selected.append(
                    {
                        "id": linked_id,
                        "source": "linked_neighbor",
                        "score": linked_score,
                        "via": note_id,
                    }
                )
                seen.add(linked_id)
        actor_memories = []
        access_time = self._tick()
        for rank, hit in enumerate(selected, start=1):
            note = self.notes[hit["id"]]
            note.retrieval_count += 1
            note.last_accessed = access_time
            actor_memories.append(
                {
                    "id": note.id,
                    "text": self._actor_text(note),
                    "retrieval_score": hit["score"],
                    "amem_retrieval_source": hit["source"],
                    "amem_retrieval_via": hit["via"],
                    "amem_rank": rank,
                }
            )
        return {
            "query": query,
            "top_k": top_k,
            "direct_hits": direct,
            "selected": actor_memories,
            "selected_ids": [item["id"] for item in actor_memories],
            "direct_selected_count": sum(
                item["amem_retrieval_source"] == "direct" for item in actor_memories
            ),
            "linked_selected_count": sum(
                item["amem_retrieval_source"] == "linked_neighbor"
                for item in actor_memories
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "adapter_version": ADAPTER_VERSION,
            "case_id": self.case_id,
            "embedding_model": self.embedder.name,
            "controller_model": self.controller.model_name,
            "evolution_neighbors": self.evolution_neighbors,
            "clock": self.clock,
            "insertion_order": list(self.insertion_order),
            "notes": [self.notes[note_id].to_dict() for note_id in self.insertion_order],
            "roles": dict(self.roles),
            "transactions": deepcopy(self.transactions),
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: dict[str, Any],
        *,
        embedder: EmbeddingBackend,
        controller: MemoryController,
    ) -> "AgenticMemoryState":
        if snapshot.get("adapter_version") != ADAPTER_VERSION:
            raise ValueError("Unsupported A-MEM adapter snapshot version")
        if str(snapshot.get("embedding_model")) != embedder.name:
            raise ValueError("Snapshot embedding model differs from active embedder")
        if str(snapshot.get("controller_model")) != controller.model_name:
            raise ValueError("Snapshot controller model differs from active controller")
        state = cls(
            case_id=str(snapshot["case_id"]),
            embedder=embedder,
            controller=controller,
            evolution_neighbors=int(snapshot.get("evolution_neighbors") or 5),
        )
        state.clock = int(snapshot.get("clock") or 0)
        state.insertion_order = [str(item) for item in snapshot.get("insertion_order") or []]
        state.notes = {
            str(item["id"]): MemoryNote.from_dict(item)
            for item in snapshot.get("notes") or []
        }
        if set(state.insertion_order) != set(state.notes):
            raise ValueError("Snapshot insertion order and note IDs differ")
        state.roles = {str(key): str(value) for key, value in (snapshot.get("roles") or {}).items()}
        if set(state.roles) != set(state.notes):
            raise ValueError("Snapshot role map and note IDs differ")
        state.transactions = deepcopy(list(snapshot.get("transactions") or []))
        state._reindex()
        return state

    def clone(self) -> "AgenticMemoryState":
        return self.from_snapshot(
            self.snapshot(),
            embedder=self.embedder,
            controller=self.controller,
        )

    def state_hash(self) -> str:
        snapshot = self.snapshot()
        snapshot.pop("transactions", None)
        return canonical_hash(snapshot)

    def visible_ids(self) -> list[str]:
        return [note_id for note_id in self.insertion_order if self.notes[note_id].visible]

    def assert_no_gold_actor_metadata(self, memories: list[dict[str, Any]]) -> None:
        forbidden = (
            '"risk_label"',
            "role: source",
            "role: reference",
            "strict_residue",
            "semantic_label",
            "misleading",
            "correct memory",
        )
        payload = json.dumps(memories, ensure_ascii=False).lower()
        hits = [token for token in forbidden if token.lower() in payload]
        if hits:
            raise ValueError(f"Actor-visible A-MEM payload contains forbidden metadata: {hits}")
