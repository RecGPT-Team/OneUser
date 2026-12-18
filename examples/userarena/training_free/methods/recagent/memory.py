"""RecAgent sensory, short-term and FAISS long-term memory."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional, Protocol, Sequence, Tuple


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...
    def encode(self, text: str) -> List[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_path: str, device: Optional[str] = None) -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_path, **({"device": device} if device else {}))
        probe = self.model.encode(["dimension probe"], normalize_embeddings=True)[0]
        self._dimension = int(len(probe))

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, text: str) -> List[float]:
        vector = self.model.encode([text], normalize_embeddings=True)[0]
        return [float(value) for value in vector]


class VectorIndex(Protocol):
    @property
    def size(self) -> int: ...
    def add(self, vector: Sequence[float]) -> None: ...
    def search(self, vector: Sequence[float], k: int) -> List[Tuple[float, int]]: ...


class FaissVectorIndex:
    def __init__(self, dimension: int) -> None:
        import faiss
        self._index = faiss.IndexFlatIP(dimension)

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    def add(self, vector: Sequence[float]) -> None:
        import numpy as np
        self._index.add(np.asarray([vector], dtype="float32"))

    def search(self, vector: Sequence[float], k: int) -> List[Tuple[float, int]]:
        import numpy as np
        distances, indices = self._index.search(
            np.asarray([vector], dtype="float32"), k
        )
        return [
            (float(distance), int(index))
            for distance, index in zip(distances[0], indices[0])
        ]


@dataclass
class MemoryConfig:
    embedding_model: str
    importance_threshold: float = 0.1
    importance_weight: float = 0.9
    stm_capacity: int = 10
    stm_enhance_threshold: int = 2
    ltm_decay_rate: float = 0.01
    ltm_max_size: int = 200
    reflection_threshold: float = 10.0
    retrieval_k: int = 3
    seed: int = 42
    embedding_device: Optional[str] = None


@dataclass
class MemoryEntry:
    content: str
    importance: float
    timestamp: datetime
    embedding: Optional[List[float]] = None
    enhance_cnt: int = 0
    last_accessed: Optional[datetime] = None


@dataclass
class MemoryStats:
    observations_seen: int = 0
    observations_kept: int = 0
    stm_transfers: int = 0
    reflections: int = 0
    forgotten: int = 0


class SensoryMemory:
    def __init__(
        self, llm: Callable[[str], str], threshold: float = 0.1, weight: float = 0.9
    ) -> None:
        self.llm = llm
        self.threshold = threshold
        self.weight = weight

    def process(self, observation: str) -> Optional[Tuple[float, str]]:
        score = self._score(observation)
        if score < self.threshold:
            return None
        return score, self._summarize(observation)

    def _score(self, observation: str) -> float:
        prompt = (
            "Rate the importance of the following observation from 1 to 10. A higher score means greater importance. Rules:\n"
            "(1) Simply scrolling to browse is unimportant (1-2)\n"
            "(2) Clicking to view a product is fairly important (4-5)\n"
            "(3) Adding a product to the cart is very important (7-8)\n"
            "(4) Making a purchase is extremely important (9-10)\n"
            "(5) A user review or impression of a product is relatively important (6-7)\n"
            "(6) Going back or showing a lack of interest has some informational value (3-4)\n"
            "Reply with only one integer.\n"
            "Observation: {}\n"
            "Score:".format(observation)
        )
        match = re.search(r"(\d+)", self.llm(prompt))
        if not match:
            return 0.0
        raw = min(int(match.group(1)), 10)
        return raw / 10.0 * self.weight

    def _summarize(self, observation: str) -> str:
        result = self.llm(
            "Summarize the following observation in one self-contained sentence. Use the third person if a person is named. Otherwise use the first person. Note: focus the summary on shopping interests and behavioral motivations.\n"
            "Observation: {}\n"
            "Summary:".format(observation)
        ).strip()
        return result or observation


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class ShortTermMemory:
    def __init__(
        self,
        llm: Callable[[str], str],
        embedder: Embedder,
        rng: random.Random,
        capacity: int = 10,
        enhance_threshold: int = 2,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.rng = rng
        self.capacity = capacity
        self.enhance_threshold = enhance_threshold
        self.memories: List[MemoryEntry] = []
        self._enhanced_by: List[List[str]] = []

    def add(
        self, content: str, importance: float, timestamp: datetime, op: str = "add"
    ) -> List[Tuple[MemoryEntry, Optional[str]]]:
        vector = self.embedder.encode(content)
        for index, memory in enumerate(self.memories):
            similarity = _dot(vector, memory.embedding or [])
            if index + 1 == len(self.memories):
                similarity += 0.1
            probability = 1.0 / (1.0 + math.exp(-similarity))
            if probability >= 0.7 and self.rng.random() <= probability:
                memory.enhance_cnt += 1
                self._enhanced_by[index].append(content)

        transfers = []
        keep_memories = []
        keep_enhanced = []
        for index, memory in enumerate(self.memories):
            if memory.enhance_cnt >= self.enhance_threshold:
                content_group = [memory.content] + self._enhanced_by[index]
                transfers.append((memory, self._insight(";".join(content_group))))
            else:
                keep_memories.append(memory)
                keep_enhanced.append(self._enhanced_by[index])
        self.memories = keep_memories
        self._enhanced_by = keep_enhanced

        if op == "add":
            self.memories.append(
                MemoryEntry(content, importance, timestamp, embedding=vector)
            )
            self._enhanced_by.append([])
            if len(self.memories) > self.capacity:
                candidates = list(range(len(self.memories) - 1))
                drop = min(
                    candidates,
                    key=lambda i: (self.memories[i].importance, self.memories[i].enhance_cnt),
                )
                self.memories.pop(drop)
                self._enhanced_by.pop(drop)
        return transfers

    def _insight(self, content: str) -> str:
        return self.llm(
            "Here are some memories of shopping behavior separated by semicolons: {}\n"
            "Infer one high-level insight about this user’s shopping preferences from these memories. The insight must differ clearly from the original memories in both sentence structure and content. Answer in one sentence.\n"
            "Insight:"
            .format(content)
        ).strip()

    def recent(self, k: int = 5) -> List[str]:
        ordered = sorted(self.memories, key=lambda memory: memory.timestamp, reverse=True)
        return [memory.content for memory in ordered[:k]]


class LongTermMemory:
    def __init__(
        self,
        llm: Callable[[str], str],
        embedder: Embedder,
        index: VectorIndex,
        rng: random.Random,
        decay_rate: float = 0.01,
        max_size: int = 200,
        reflection_threshold: float = 10.0,
        stats: Optional[MemoryStats] = None,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.index = index
        self.rng = rng
        self.decay_rate = decay_rate
        self.max_size = max_size
        self.reflection_threshold = reflection_threshold
        self.stats = stats or MemoryStats()
        self.memories: List[MemoryEntry] = []
        self.forgotten: set = set()
        self.aggregate_importance = 0.0
        self._reflecting = False

    def add(self, entry: MemoryEntry) -> None:
        entry.last_accessed = entry.timestamp
        if entry.embedding is None:
            entry.embedding = self.embedder.encode(entry.content)
        self.index.add(entry.embedding)
        self.memories.append(entry)
        if not self._reflecting:
            self.aggregate_importance += entry.importance
        if (
            self.reflection_threshold is not None
            and self.aggregate_importance > self.reflection_threshold
            and not self._reflecting
        ):
            self._reflect()
        if len(self.memories) > self.max_size:
            self._forget()

    def retrieve(self, query: str, k: int, now: datetime) -> List[str]:
        if not self.memories or not self.index.size:
            return []
        candidates = self.index.search(
            self.embedder.encode(query), min(self.index.size, k * 3)
        )
        scored = []
        for distance, index in candidates:
            if index < 0 or index >= len(self.memories) or index in self.forgotten:
                continue
            memory = self.memories[index]
            hours = max(
                0.0,
                (now - (memory.last_accessed or memory.timestamp)).total_seconds() / 3600,
            )
            recency = (1.0 - self.decay_rate) ** hours
            score = max(distance, 0.0) * 0.5 + memory.importance * 0.3 + recency * 0.2
            scored.append((score, index, memory))
        scored.sort(key=lambda value: value[0], reverse=True)
        results = []
        for _, _, memory in scored[:k]:
            memory.last_accessed = now
            results.append(memory.content)
        return results

    def _reflect(self) -> None:
        self._reflecting = True
        active = [
            memory.content for index, memory in enumerate(self.memories[-20:])
            if len(self.memories) - min(20, len(self.memories)) + index not in self.forgotten
        ]
        if active:
            topic = self.llm(
                "Here are some records of shopping behavior:\n"
                "{}\n"
                "\n"
                "Based on this information, what is the one high-level question about this user’s shopping preferences most worth answering? Write only one question.".format("\n".join(active[-10:]))
            ).strip()
            related = self.retrieve(topic, 5, datetime.now())
            if related:
                insight = self.llm(
                    "Question: {}\n"
                    "Relevant memories:\n"
                    "{}\n"
                    "\n"
                    "Generate one high-level insight about the user’s shopping preferences that is clearly different from the original memories. Answer in one sentence."
                    .format(topic, "\n".join(related))
                ).strip()
                if insight:
                    self.add(MemoryEntry(insight, 0.8, datetime.now()))
                    self.stats.reflections += 1
        self.aggregate_importance = 0.0
        self._reflecting = False

    def _forget(self) -> None:
        now = datetime.now()
        scores = []
        for index, memory in enumerate(self.memories):
            if index in self.forgotten:
                scores.append(1.0)
                continue
            hours = max(
                0.0,
                (now - (memory.last_accessed or memory.timestamp)).total_seconds() / 3600,
            )
            recency = (1.0 - self.decay_rate) ** hours
            scores.append(max(recency ** 1.5, 0.01) * (memory.importance + recency) / 2)
        probabilities = [1.0 - score for score in scores]
        total = sum(probabilities)
        if total:
            probabilities = [probability / total for probability in probabilities]
        for index, memory in enumerate(self.memories):
            if index in self.forgotten:
                continue
            hours = max(
                0.0,
                (now - (memory.last_accessed or memory.timestamp)).total_seconds() / 3600,
            )
            if hours > 24 and self.rng.random() < probabilities[index]:
                self.forgotten.add(index)
                self.stats.forgotten += 1


class ThreeTierMemory:
    def __init__(
        self,
        llm: Callable[[str], str],
        config: MemoryConfig,
        embedder: Optional[Embedder] = None,
        vector_index: Optional[VectorIndex] = None,
    ) -> None:
        self.config = config
        self.stats = MemoryStats()
        self.rng = random.Random(config.seed)
        self.embedder = embedder or SentenceTransformerEmbedder(
            config.embedding_model, **({"device": config.embedding_device} if config.embedding_device else {})
        )
        self.sensory = SensoryMemory(
            llm, config.importance_threshold, config.importance_weight
        )
        self.short_term = ShortTermMemory(
            llm, self.embedder, self.rng,
            config.stm_capacity, config.stm_enhance_threshold,
        )
        self.long_term = LongTermMemory(
            llm, self.embedder,
            vector_index or FaissVectorIndex(self.embedder.dimension),
            self.rng, config.ltm_decay_rate, config.ltm_max_size,
            config.reflection_threshold, self.stats,
        )

    def add_observation(self, observation: str, now: Optional[datetime] = None) -> None:
        now = now or datetime.now()
        self.stats.observations_seen += 1
        processed = self.sensory.process(observation)
        if processed is None:
            return
        self.stats.observations_kept += 1
        importance, summary = processed
        transfers = self.short_term.add(summary, importance, now, op="add")
        self._store_transfers(transfers, now)

    def retrieve(self, query: str, k: Optional[int] = None, now: Optional[datetime] = None) -> str:
        now = now or datetime.now()
        results = self.long_term.retrieve(query, k or self.config.retrieval_k, now)
        for text in results:
            self._store_transfers(
                self.short_term.add(text, 0.5, now, op="retrieval"), now
            )
        return "; ".join(results)

    def recent(self, k: int = 5) -> str:
        values = self.short_term.recent(k)
        return "; ".join(values) if values else "无"

    def _store_transfers(
        self, transfers: Sequence[Tuple[MemoryEntry, Optional[str]]], now: datetime
    ) -> None:
        for entry, insight in transfers:
            self.stats.stm_transfers += 1
            self.long_term.add(entry)
            if insight:
                self.long_term.add(MemoryEntry(insight, 0.7, now))

    def snapshot(self) -> dict:
        return {
            "stm_size": len(self.short_term.memories),
            "ltm_size": len(self.long_term.memories) - len(self.long_term.forgotten),
            "ltm_index_size": self.long_term.index.size,
            "aggregate_importance": self.long_term.aggregate_importance,
            "stats": self.stats.__dict__.copy(),
        }
