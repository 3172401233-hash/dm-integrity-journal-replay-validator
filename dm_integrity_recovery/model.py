"""In-memory dm-integrity device, metadata and cache model.

The model deliberately represents the safety-critical on-disk concepts as
plain Python objects.  It makes resize generations, journal entries, tags,
bad-block remaps and physical allocation ownership deterministic in tests.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


JOURNAL_MAGIC = "DM-INTEGRITY-JOURNAL-V1"
DIGEST_PREFIX = b"dm-integrity-journal-replay-validator-v1\n"


def encode_payload(payload: bytes | str) -> bytes:
    if isinstance(payload, str):
        return payload.encode("utf-8")
    return bytes(payload)


def integrity_digest(
    payload: bytes | str,
    block_id: int | None = None,
    generation: int | None = None,
) -> str:
    """Return a deterministic keyed-by-coordinate integrity digest."""

    digest = hashlib.sha256()
    digest.update(DIGEST_PREFIX)
    if block_id is not None:
        digest.update(b"block=")
        digest.update(str(int(block_id)).encode("ascii"))
        digest.update(b"\0")
    if generation is not None:
        digest.update(b"generation=")
        digest.update(str(int(generation)).encode("ascii"))
        digest.update(b"\0")
    digest.update(encode_payload(payload))
    return digest.hexdigest()


class FailureReason(str, Enum):
    """Stable machine-readable failure codes."""

    UNKNOWN_DEVICE = "unknown_device"
    DEVICE_REJECTED = "device_rejected"
    DEVICE_OFFLINE = "device_offline"
    JOURNAL_HEADER_INVALID = "journal_header_invalid"
    JOURNAL_COMMIT_MISMATCH = "journal_commit_mismatch"
    JOURNAL_ENTRY_INVALID = "journal_entry_invalid"
    HEADER_DATA_INCONSISTENT = "header_data_inconsistent"
    JOURNAL_LIMIT_EXCEEDED = "journal_limit_exceeded"
    TAG_LIMIT_EXCEEDED = "tag_limit_exceeded"
    REMAP_LIMIT_EXCEEDED = "remap_limit_exceeded"
    PENDING_BLOCK_LIMIT_EXCEEDED = "pending_block_limit_exceeded"
    DEVICE_LIMIT_EXCEEDED = "device_limit_exceeded"
    CACHE_LIMIT_EXCEEDED = "cache_limit_exceeded"
    RECOVERY_DEADLINE = "recovery_deadline"
    BLOCK_OUT_OF_RANGE = "block_out_of_range"
    GEOMETRY_EPOCH_MISMATCH = "geometry_epoch_mismatch"
    UNKNOWN_GEOMETRY_EPOCH = "unknown_geometry_epoch"
    STALE_JOURNAL_GENERATION = "stale_journal_generation"
    STALE_MAPPING_OVERWRITE = "stale_mapping_overwrite"
    STALE_ENTRY_CONFLICT = "stale_entry_conflict"
    BLOCK_NOT_MAPPED = "block_not_mapped"
    MAPPING_CONFLICT = "mapping_conflict"
    REMAP_ALLOCATION_CONFLICT = "remap_allocation_conflict"
    REMAP_STATE_INCONSISTENT = "remap_state_inconsistent"
    BAD_BLOCK_UNREADABLE = "bad_block_unreadable"
    TAG_PARTIAL_WRITE = "tag_partial_write"
    TAG_CORRUPT = "tag_corrupt"
    TAG_MISSING = "tag_missing"
    TAG_GENERATION_MISMATCH = "tag_generation_mismatch"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    SECTOR_UNREADABLE = "sector_unreadable"


class DeviceState(str, Enum):
    READY = "ready"
    RECOVERING = "recovering"
    ONLINE = "online"
    RECOVERED = "recovered"
    REJECTED = "rejected"


class RecoveryStatus(str, Enum):
    RECOVERED = "recovered"


class TagState(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    CORRUPT = "corrupt"


class AllocationOwner(str, Enum):
    FREE = "free"
    DATA = "data"
    FILESYSTEM = "filesystem"
    TAG = "tag"
    JOURNAL = "journal"
    BAD = "bad"


class RemapState(str, Enum):
    PENDING = "pending"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


class IntegrityValidatorError(Exception):
    """Base class for all validator failures."""


class IntegrityChecksumError(IntegrityValidatorError):
    """A durable block or tag failed integrity verification."""

    def __init__(
        self,
        reason: FailureReason | str,
        block_id: int,
        detail: str,
        *,
        expected: str | None = None,
        actual: str | None = None,
    ) -> None:
        self.reason = reason if isinstance(reason, FailureReason) else FailureReason(reason)
        self.block_id = block_id
        self.detail = detail
        self.expected = expected
        self.actual = actual
        super().__init__(f"{self.reason.value} for block {block_id}: {detail}")


class DeviceRejected(IntegrityValidatorError):
    """Recovery cannot establish a safe, unique device state."""

    def __init__(
        self,
        reason: FailureReason | str,
        detail: str,
        device_id: str | None = None,
    ) -> None:
        self.reason = reason if isinstance(reason, FailureReason) else FailureReason(reason)
        self.detail = detail
        self.device_id = device_id
        suffix = f" on device {device_id}" if device_id is not None else ""
        super().__init__(f"{self.reason.value}{suffix}: {detail}")


class DeviceNotReady(IntegrityValidatorError):
    """I/O was attempted against a rejected or disabled device."""

    def __init__(self, reason: FailureReason | str, detail: str, device_id: str) -> None:
        self.reason = reason if isinstance(reason, FailureReason) else FailureReason(reason)
        self.device_id = device_id
        super().__init__(f"{self.reason.value} on device {device_id}: {detail}")


@dataclass
class GeometryEpoch:
    """Coordinate space visible at one online-layout generation."""

    epoch: int
    block_count: int
    physical_sector_count: int


@dataclass
class Geometry:
    """Logical block geometry and all retired coordinate epochs."""

    epoch: int = 1
    logical_block_count: int = 8
    physical_sector_count: int = 32
    block_size: int = 512
    epochs: dict[int, GeometryEpoch] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.logical_block_count <= 0:
            raise ValueError("logical_block_count must be positive")
        if self.physical_sector_count < self.logical_block_count:
            raise ValueError("physical_sector_count cannot be smaller than logical blocks")
        if self.epoch <= 0:
            raise ValueError("geometry epoch must be positive")
        if not self.epochs:
            self.epochs[self.epoch] = GeometryEpoch(
                self.epoch,
                self.logical_block_count,
                self.physical_sector_count,
            )

    def contains(self, block_id: int, epoch: int | None = None) -> bool:
        geometry_epoch = self.epochs.get(self.epoch if epoch is None else epoch)
        if geometry_epoch is None:
            return False
        return 0 <= block_id < geometry_epoch.block_count

    def resize(
        self,
        new_block_count: int,
        new_physical_sector_count: int | None = None,
    ) -> GeometryEpoch:
        if new_block_count <= self.logical_block_count:
            raise ValueError("online resize must grow the logical block count")
        if new_physical_sector_count is None:
            new_physical_sector_count = max(
                self.physical_sector_count + (new_block_count - self.logical_block_count),
                new_block_count + 8,
            )
        if new_physical_sector_count < new_block_count:
            raise ValueError("physical sector count cannot be smaller than logical blocks")

        previous = GeometryEpoch(
            self.epoch,
            self.logical_block_count,
            self.physical_sector_count,
        )
        self.epochs[previous.epoch] = previous
        self.epoch += 1
        self.logical_block_count = new_block_count
        self.physical_sector_count = new_physical_sector_count
        self.epochs[self.epoch] = GeometryEpoch(
            self.epoch,
            self.logical_block_count,
            self.physical_sector_count,
        )
        return previous


@dataclass
class PhysicalSector:
    payload: bytes = b""
    readable: bool = True


@dataclass
class SectorAllocation:
    sector: int
    owner: AllocationOwner = AllocationOwner.DATA
    logical_block: int | None = None
    generation: int = 1
    label: str = ""


@dataclass
class IntegrityTag:
    block_id: int
    checksum: str
    generation: int
    sequence: int = 1
    state: TagState = TagState.COMPLETE
    commit_id: int | None = None


@dataclass
class JournalEntry:
    entry_id: str
    sequence: int
    logical_block: int
    payload: bytes
    journal_generation: int = 1
    geometry_epoch: int = 1
    tag_generation: int = 1
    mapping_generation: int = 1
    commit_id: int = 1
    complete: bool = True
    tag_checksum: str | None = None
    mac: str | None = None

    def seal(self) -> JournalEntry:
        self.tag_checksum = integrity_digest(
            self.payload,
            self.logical_block,
            self.tag_generation,
        )
        self.mac = journal_entry_mac(self)
        return self


def journal_entry_mac(entry: JournalEntry) -> str:
    canonical = "|".join(
        (
            entry.entry_id,
            str(entry.sequence),
            str(entry.logical_block),
            str(entry.journal_generation),
            str(entry.geometry_epoch),
            str(entry.tag_generation),
            str(entry.mapping_generation),
            str(entry.commit_id),
            str(int(entry.complete)),
        )
    ).encode("utf-8")
    return integrity_digest(canonical + b"\0" + encode_payload(entry.payload))


@dataclass
class JournalSection:
    section_id: int
    entries: list[JournalEntry] = field(default_factory=list)
    commit_id: int = 1
    sector_commit_ids: list[int] = field(default_factory=list)
    complete: bool = True

    def commit_consistent(self) -> bool:
        if not self.complete:
            return False
        if self.sector_commit_ids and any(
            commit_id != self.commit_id for commit_id in self.sector_commit_ids
        ):
            return False
        return True


@dataclass
class JournalHeader:
    magic: str = JOURNAL_MAGIC
    journal_generation: int = 1
    geometry_epoch: int = 1
    head_sequence: int = 0
    tail_sequence: int = 0
    entry_count: int = 0
    section_count: int = 0
    commit_id: int = 1
    replayed_sequence: int = 0
    consistent: bool = True
    checksum: str | None = None


@dataclass
class Journal:
    header: JournalHeader = field(default_factory=JournalHeader)
    sections: list[JournalSection] = field(default_factory=list)
    applied_entry_ids: set[str] = field(default_factory=set)
    replay_completed: bool = False
    quarantined: bool = False

    def all_entries(self) -> list[JournalEntry]:
        return [entry for section in self.sections for entry in section.entries]


@dataclass
class RemapRecord:
    remap_id: str
    logical_block: int
    old_sector: int
    new_sector: int
    generation: int
    state: RemapState = RemapState.PENDING
    reason: str = "integrity_check_failure"
    entry_id: str | None = None
    created_sequence: int = 0


@dataclass
class PendingBlockRecovery:
    block_id: int
    reason: str
    generation: int
    remap_id: str | None = None


@dataclass
class BlockOwnership:
    block_id: int
    physical_sector: int
    generation: int
    tag_generation: int
    mapping_generation: int
    latest_sequence: int = 0
    tag_sequence: int = 1
    active: bool = True


@dataclass
class CachedBlock:
    block_id: int
    payload: bytes
    checksum: str
    generation: int
    tag_sequence: int


@dataclass
class BlockCache:
    max_entries: int = 1024
    entries: dict[int, CachedBlock] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    invalidations: int = 0

    def get(self, block_id: int) -> CachedBlock | None:
        cached = self.entries.get(block_id)
        if cached is None:
            self.misses += 1
        else:
            self.hits += 1
        return cached

    def put(self, cached: CachedBlock) -> None:
        self.entries[cached.block_id] = cached
        while len(self.entries) > self.max_entries:
            oldest = next(iter(self.entries))
            del self.entries[oldest]

    def invalidate(self, block_id: int | None = None) -> None:
        if block_id is None:
            self.invalidations += len(self.entries)
            self.entries.clear()
            return
        if block_id in self.entries:
            del self.entries[block_id]
            self.invalidations += 1

    def clear(self) -> None:
        self.entries.clear()


@dataclass
class IntegrityDevice:
    device_id: str
    geometry: Geometry = field(default_factory=Geometry)
    state: DeviceState = DeviceState.READY
    io_enabled: bool = True
    sectors: dict[int, PhysicalSector] = field(default_factory=dict)
    tags: dict[int, IntegrityTag] = field(default_factory=dict)
    allocation: dict[int, SectorAllocation] = field(default_factory=dict)
    ownership: dict[int, BlockOwnership] = field(default_factory=dict)
    journal: Journal | None = None
    remaps: dict[str, RemapRecord] = field(default_factory=dict)
    pending_blocks: dict[int, PendingBlockRecovery] = field(default_factory=dict)
    cache: BlockCache = field(default_factory=BlockCache)
    mismatch_count: int = 0
    recovery_count: int = 0
    last_recovery: Any | None = None

    def ensure_io_ready(self) -> None:
        if self.state is DeviceState.REJECTED or not self.io_enabled:
            raise DeviceNotReady(
                FailureReason.DEVICE_REJECTED,
                "device is explicitly rejected or I/O is disabled",
                self.device_id,
            )

    def read_block(self, block_id: int, *, use_cache: bool = True) -> bytes:
        self.ensure_io_ready()
        ownership = self.ownership.get(block_id)
        if ownership is None:
            raise IntegrityChecksumError(
                FailureReason.BLOCK_NOT_MAPPED,
                block_id,
                "no committed logical-to-physical mapping exists",
            )

        if use_cache:
            self.cache.get(block_id)

        sector = self.sectors.get(ownership.physical_sector)
        if sector is None or not sector.readable:
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.SECTOR_UNREADABLE,
                block_id,
                f"physical sector {ownership.physical_sector} is missing or unreadable",
            )

        tag = self.tags.get(block_id)
        if tag is None:
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.TAG_MISSING,
                block_id,
                f"tag for physical sector {ownership.physical_sector} is absent",
            )
        if tag.state is TagState.PARTIAL:
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.TAG_PARTIAL_WRITE,
                block_id,
                "tag update was only partially persisted",
            )
        if tag.state is TagState.CORRUPT:
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.TAG_CORRUPT,
                block_id,
                "tag storage failed its own consistency state",
            )
        if tag.generation != ownership.tag_generation or tag.sequence != ownership.tag_sequence:
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.TAG_GENERATION_MISMATCH,
                block_id,
                "durable tag generation does not match committed block ownership",
                expected=str((ownership.tag_generation, ownership.tag_sequence)),
                actual=str((tag.generation, tag.sequence)),
            )

        expected_checksum = integrity_digest(sector.payload, block_id, tag.generation)
        if not hmac.compare_digest(expected_checksum, tag.checksum):
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.CHECKSUM_MISMATCH,
                block_id,
                "data payload does not match the durable integrity tag",
                expected=expected_checksum,
                actual=tag.checksum,
            )

        allocation = self.allocation.get(ownership.physical_sector)
        if allocation is not None and allocation.logical_block not in (None, block_id):
            self.mismatch_count += 1
            self.cache.invalidate(block_id)
            raise IntegrityChecksumError(
                FailureReason.MAPPING_CONFLICT,
                block_id,
                f"physical sector {ownership.physical_sector} is owned by block "
                f"{allocation.logical_block}",
            )

        self.cache.put(
            CachedBlock(
                block_id=block_id,
                payload=sector.payload,
                checksum=tag.checksum,
                generation=tag.generation,
                tag_sequence=tag.sequence,
            )
        )
        return bytes(sector.payload)

    def write_block(self, block_id: int, payload: bytes | str) -> IntegrityTag:
        self.ensure_io_ready()
        data = encode_payload(payload)
        ownership = self.ownership.get(block_id)
        if ownership is None:
            raise DeviceNotReady(
                FailureReason.BLOCK_NOT_MAPPED,
                f"block {block_id} has no mapping",
                self.device_id,
            )

        new_generation = max(ownership.generation, ownership.tag_generation) + 1
        ownership.generation = new_generation
        ownership.tag_generation = new_generation
        ownership.tag_sequence += 1

        sector = self.sectors.get(ownership.physical_sector)
        if sector is None:
            sector = PhysicalSector()
            self.sectors[ownership.physical_sector] = sector
        sector.payload = data
        sector.readable = True

        tag = IntegrityTag(
            block_id=block_id,
            checksum=integrity_digest(data, block_id, new_generation),
            generation=new_generation,
            sequence=ownership.tag_sequence,
            state=TagState.COMPLETE,
        )
        self.tags[block_id] = tag
        self.allocation[ownership.physical_sector] = SectorAllocation(
            sector=ownership.physical_sector,
            owner=AllocationOwner.DATA,
            logical_block=block_id,
            generation=new_generation,
        )
        self.cache.put(
            CachedBlock(
                block_id=block_id,
                payload=data,
                checksum=tag.checksum,
                generation=tag.generation,
                tag_sequence=tag.sequence,
            )
        )
        return tag

    def invalidate_cache(self, block_id: int | None = None) -> None:
        self.cache.invalidate(block_id)

    def restart(self) -> None:
        self.cache.clear()
        self.state = DeviceState.READY
        self.io_enabled = True


@dataclass
class DeviceFleet:
    devices: dict[str, IntegrityDevice] = field(default_factory=dict)

    def add(self, device: IntegrityDevice) -> None:
        if device.device_id in self.devices:
            raise ValueError(f"duplicate device id: {device.device_id}")
        self.devices[device.device_id] = device

    def get(self, device_id: str) -> IntegrityDevice:
        return self.devices[device_id]
