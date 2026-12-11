"""Fail-closed journal replay, remap reconciliation and recovery orchestration."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable

from .model import (
    AllocationOwner,
    DeviceFleet,
    DeviceRejected,
    DeviceState,
    FailureReason,
    IntegrityChecksumError,
    IntegrityDevice,
    IntegrityTag,
    JournalEntry,
    PhysicalSector,
    RecoveryStatus,
    RemapState,
    SectorAllocation,
    TagState,
    integrity_digest,
    journal_entry_mac,
)

Clock = Callable[[], float]


@dataclass(frozen=True)
class RecoveryLimits:
    """Hard resource and latency bounds for one recovery attempt."""

    deadline_seconds: float = 5.0
    max_journal_entries: int = 10_000
    max_journal_sections: int = 1_024
    max_tags: int = 1_000_000
    max_remaps: int = 10_000
    max_pending_blocks: int = 10_000
    max_devices: int = 256
    max_cache_entries: int = 10_000

    def __post_init__(self) -> None:
        positive_integer_fields = (
            "max_journal_entries",
            "max_journal_sections",
            "max_tags",
            "max_remaps",
            "max_pending_blocks",
            "max_devices",
            "max_cache_entries",
        )
        for name in positive_integer_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.deadline_seconds, (int, float)) or self.deadline_seconds <= 0:
            raise ValueError("deadline_seconds must be positive")


@dataclass
class RecoveryResult:
    device_id: str
    status: RecoveryStatus = RecoveryStatus.RECOVERED
    elapsed_seconds: float = 0.0
    entries_scanned: int = 0
    entries_applied: int = 0
    entries_skipped_idempotent: int = 0
    partial_sections_skipped: int = 0
    tags_verified: int = 0
    remaps_committed: int = 0
    pending_blocks_resolved: int = 0
    cache_invalidations: int = 0
    io_restored: bool = True
    replayed_entry_ids: tuple[str, ...] = ()
    stats: dict[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def recover_device(
    device: IntegrityDevice,
    limits: RecoveryLimits | None = None,
    clock: Clock | None = None,
) -> RecoveryResult:
    """Recover one device transactionally and restore or explicitly reject it."""

    active_limits = limits or RecoveryLimits()
    active_clock = clock or time.monotonic
    started_at = active_clock()

    if device.state is DeviceState.REJECTED or not device.io_enabled:
        raise DeviceRejected(
            FailureReason.DEVICE_REJECTED,
            "refusing to replay a device that was already explicitly rejected",
            device.device_id,
        )

    draft = deepcopy(device)
    engine = _RecoveryEngine(draft, active_limits, active_clock, started_at)

    try:
        result = engine.run()
    except DeviceRejected as exc:
        cleanup_failed_recovery(device)
        device.state = DeviceState.REJECTED
        device.io_enabled = False
        raise
    except IntegrityChecksumError as exc:
        cleanup_failed_recovery(device)
        device.state = DeviceState.REJECTED
        device.io_enabled = False
        raise DeviceRejected(
            exc.reason,
            f"unverified block during recovery: {exc.detail}",
            device.device_id,
        ) from exc

    device.__dict__.clear()
    device.__dict__.update(draft.__dict__)
    return result


def recover_fleet(
    fleet: DeviceFleet,
    device_id: str,
    limits: RecoveryLimits | None = None,
    clock: Clock | None = None,
) -> RecoveryResult:
    """Recover one fleet member without mutating any other device."""

    active_limits = limits or RecoveryLimits()
    if len(fleet.devices) > active_limits.max_devices:
        raise DeviceRejected(
            FailureReason.DEVICE_LIMIT_EXCEEDED,
            f"fleet has {len(fleet.devices)} devices; limit is "
            f"{active_limits.max_devices}",
        )

    device = fleet.devices.get(device_id)
    if device is None:
        raise DeviceRejected(
            FailureReason.UNKNOWN_DEVICE,
            f"no device named {device_id!r} in fleet",
        )

    return recover_device(device, active_limits, clock)


def cleanup_failed_recovery(device: IntegrityDevice) -> None:
    """Compensate interrupted remap transactions after a failed recovery.

    The replay engine works on a deep draft, so journal application either
    commits atomically or leaves the original journal untouched.  This cleanup
    resolves the older interrupted remap records that a crash could have left
    in the image and ensures no pending recovery queue or cache alias survives
    an explicit rejection.
    """

    for remap in device.remaps.values():
        if remap.state is RemapState.PENDING:
            allocation = device.allocation.get(remap.new_sector)
            if allocation is not None and allocation.label == f"remap:{remap.remap_id}":
                del device.allocation[remap.new_sector]
            remap.state = RemapState.ROLLED_BACK
            continue

        if remap.state is not RemapState.COMMITTED:
            continue

        allocation = device.allocation.get(remap.new_sector)
        conflicts = allocation is not None and (
            allocation.owner is AllocationOwner.FILESYSTEM
            or (
                allocation.logical_block is not None
                and allocation.logical_block != remap.logical_block
            )
        )
        ownership = device.ownership.get(remap.logical_block)
        if conflicts and ownership is not None:
            ownership.physical_sector = remap.old_sector
            remap.state = RemapState.ROLLED_BACK

    device.pending_blocks.clear()
    device.cache.clear()
    if device.journal is not None:
        device.journal.quarantined = True


class _RecoveryEngine:
    def __init__(
        self,
        device: IntegrityDevice,
        limits: RecoveryLimits,
        clock: Clock,
        started_at: float,
    ) -> None:
        self.device = device
        self.limits = limits
        self.clock = clock
        self.started_at = started_at
        self.deadline_at = started_at + limits.deadline_seconds
        self.stats: dict[str, int] = {}
        self.warnings: list[str] = []
        self.entries: list[JournalEntry] = []
        self.scanned_entries = 0
        self.partial_sections = 0
        self.touched_blocks: set[int] = set()
        self.latest_entry_by_block: dict[int, JournalEntry] = {}
        self.applied_entry_ids: list[str] = []
        self.skipped_entry_ids: list[str] = []

    def run(self) -> RecoveryResult:
        self.tick()
        self.device.state = DeviceState.RECOVERING
        self.enforce_limits()
        self.validate_geometry()
        self.collect_journal()
        self.reconcile_remaps()
        self.replay_entries()
        self.finalize_journal()
        self.verify_all_blocks()
        self.tick()

        self.device.state = DeviceState.ONLINE
        self.device.io_enabled = True
        self.device.recovery_count += 1

        elapsed = max(0.0, self.clock() - self.started_at)
        result = RecoveryResult(
            device_id=self.device.device_id,
            elapsed_seconds=elapsed,
            entries_scanned=self.scanned_entries,
            entries_applied=self.stat("entries_applied"),
            entries_skipped_idempotent=self.stat("entries_skipped_idempotent"),
            partial_sections_skipped=self.partial_sections,
            tags_verified=self.stat("tags_verified"),
            remaps_committed=self.stat("remaps_committed"),
            pending_blocks_resolved=self.stat("pending_blocks_resolved"),
            cache_invalidations=self.device.cache.invalidations,
            io_restored=True,
            replayed_entry_ids=tuple(self.applied_entry_ids + self.skipped_entry_ids),
            stats=dict(sorted(self.stats.items())),
            warnings=tuple(self.warnings),
        )
        self.device.last_recovery = result
        return result

    def tick(self) -> None:
        now = self.clock()
        if now > self.deadline_at:
            raise DeviceRejected(
                FailureReason.RECOVERY_DEADLINE,
                f"recovery did not finish within {self.limits.deadline_seconds:.3f} seconds",
                self.device.device_id,
            )

    def stat(self, name: str) -> int:
        return self.stats.get(name, 0)

    def increment(self, name: str, amount: int = 1) -> None:
        self.stats[name] = self.stats.get(name, 0) + amount

    def enforce_limits(self) -> None:
        self.tick()
        journal = self.device.journal
        if journal is not None:
            if len(journal.sections) > self.limits.max_journal_sections:
                raise DeviceRejected(
                    FailureReason.JOURNAL_LIMIT_EXCEEDED,
                    f"{len(journal.sections)} journal sections exceed "
                    f"{self.limits.max_journal_sections}",
                    self.device.device_id,
                )
            entry_count = len(journal.all_entries())
            if entry_count > self.limits.max_journal_entries:
                raise DeviceRejected(
                    FailureReason.JOURNAL_LIMIT_EXCEEDED,
                    f"{entry_count} journal entries exceed "
                    f"{self.limits.max_journal_entries}",
                    self.device.device_id,
                )

        if len(self.device.tags) > self.limits.max_tags:
            raise DeviceRejected(
                FailureReason.TAG_LIMIT_EXCEEDED,
                f"{len(self.device.tags)} tags exceed {self.limits.max_tags}",
                self.device.device_id,
            )
        if len(self.device.remaps) > self.limits.max_remaps:
            raise DeviceRejected(
                FailureReason.REMAP_LIMIT_EXCEEDED,
                f"{len(self.device.remaps)} remaps exceed {self.limits.max_remaps}",
                self.device.device_id,
            )
        if len(self.device.pending_blocks) > self.limits.max_pending_blocks:
            raise DeviceRejected(
                FailureReason.PENDING_BLOCK_LIMIT_EXCEEDED,
                f"{len(self.device.pending_blocks)} pending blocks exceed "
                f"{self.limits.max_pending_blocks}",
                self.device.device_id,
            )
        if len(self.device.cache.entries) > self.limits.max_cache_entries:
            raise DeviceRejected(
                FailureReason.CACHE_LIMIT_EXCEEDED,
                f"{len(self.device.cache.entries)} cache entries exceed "
                f"{self.limits.max_cache_entries}",
                self.device.device_id,
            )

    def validate_geometry(self) -> None:
        geometry = self.device.geometry
        current = geometry.epochs.get(geometry.epoch)
        if current is None or current.block_count <= 0:
            raise DeviceRejected(
                FailureReason.GEOMETRY_EPOCH_MISMATCH,
                f"current geometry epoch {geometry.epoch} is missing or invalid",
                self.device.device_id,
            )
        for block_id in self.device.ownership:
            if not geometry.contains(block_id):
                raise DeviceRejected(
                    FailureReason.BLOCK_OUT_OF_RANGE,
                    f"ownership references block {block_id} outside current geometry",
                    self.device.device_id,
                )
        for block_id in self.device.tags:
            if not geometry.contains(block_id):
                raise DeviceRejected(
                    FailureReason.BLOCK_OUT_OF_RANGE,
                    f"tag references block {block_id} outside current geometry",
                    self.device.device_id,
                )

    def collect_journal(self) -> None:
        journal = self.device.journal
        if journal is None:
            return

        header = journal.header
        if header.magic != "DM-INTEGRITY-JOURNAL-V1":
            raise DeviceRejected(
                FailureReason.JOURNAL_HEADER_INVALID,
                "journal header has an invalid magic",
                self.device.device_id,
            )
        if not header.consistent:
            raise DeviceRejected(
                FailureReason.HEADER_DATA_INCONSISTENT,
                "journal header is marked inconsistent with the journal data area",
                self.device.device_id,
            )
        if header.section_count != len(journal.sections):
            raise DeviceRejected(
                FailureReason.HEADER_DATA_INCONSISTENT,
                f"header reports {header.section_count} sections but data area has "
                f"{len(journal.sections)}",
                self.device.device_id,
            )

        all_entries = journal.all_entries()
        self.scanned_entries = len(all_entries)
        if header.entry_count != len(all_entries):
            raise DeviceRejected(
                FailureReason.HEADER_DATA_INCONSISTENT,
                f"header reports {header.entry_count} entries but data area has "
                f"{len(all_entries)}",
                self.device.device_id,
            )
        if all_entries:
            sequences = [entry.sequence for entry in all_entries]
            if header.head_sequence != min(sequences) or header.tail_sequence != max(sequences):
                raise DeviceRejected(
                    FailureReason.HEADER_DATA_INCONSISTENT,
                    "journal header sequence range does not match entry sequences",
                    self.device.device_id,
                )

        for section in journal.sections:
            self.tick()
            if not section.commit_consistent():
                self.partial_sections += 1
                self.increment("partial_sections_skipped")
                self.warnings.append(
                    f"journal section {section.section_id} has a partial commit id"
                )
                continue

            for entry in section.entries:
                self.tick()
                if not entry.complete:
                    self.increment("partial_entries_skipped")
                    continue
                if entry.commit_id != section.commit_id:
                    raise DeviceRejected(
                        FailureReason.JOURNAL_COMMIT_MISMATCH,
                        f"entry {entry.entry_id} commit id does not match section "
                        f"{section.section_id}",
                        self.device.device_id,
                    )
                if entry.mac is not None and not _constant_time_equal(
                    entry.mac, journal_entry_mac(entry)
                ):
                    raise DeviceRejected(
                        FailureReason.JOURNAL_ENTRY_INVALID,
                        f"journal entry {entry.entry_id} failed its MAC",
                        self.device.device_id,
                    )
                expected_tag = integrity_digest(
                    entry.payload,
                    entry.logical_block,
                    entry.tag_generation,
                )
                if entry.tag_checksum is not None and not _constant_time_equal(
                    entry.tag_checksum, expected_tag
                ):
                    raise DeviceRejected(
                        FailureReason.JOURNAL_ENTRY_INVALID,
                        f"journal entry {entry.entry_id} contains an invalid tag",
                        self.device.device_id,
                    )
                self.entries.append(entry)

        self.entries.sort(key=lambda entry: (entry.sequence, entry.entry_id))
        for entry in self.entries:
            self.latest_entry_by_block[entry.logical_block] = entry

    def reconcile_remaps(self) -> None:
        self.validate_allocation_graph()
        for remap in sorted(
            self.device.remaps.values(),
            key=lambda item: (item.created_sequence, item.remap_id),
        ):
            self.tick()
            if remap.state is RemapState.COMMITTED:
                ownership = self.device.ownership.get(remap.logical_block)
                if ownership is None or ownership.physical_sector != remap.new_sector:
                    raise DeviceRejected(
                        FailureReason.REMAP_STATE_INCONSISTENT,
                        f"committed remap {remap.remap_id} does not match ownership",
                        self.device.device_id,
                    )
                self.increment("remaps_committed")
                continue

            if remap.state is not RemapState.PENDING:
                continue

            self.complete_pending_remap(remap)
        self.validate_allocation_graph()

    def validate_allocation_graph(self) -> None:
        for remap in self.device.remaps.values():
            allocation = self.device.allocation.get(remap.new_sector)
            if allocation is not None:
                if allocation.owner is AllocationOwner.FILESYSTEM:
                    raise DeviceRejected(
                        FailureReason.REMAP_ALLOCATION_CONFLICT,
                        f"remap {remap.remap_id} targets sector {remap.new_sector} "
                        "already allocated to the filesystem",
                        self.device.device_id,
                    )
                if allocation.logical_block is not None and (
                    allocation.logical_block != remap.logical_block
                ):
                    raise DeviceRejected(
                        FailureReason.REMAP_ALLOCATION_CONFLICT,
                        f"remap {remap.remap_id} targets sector {remap.new_sector} "
                        f"owned by block {allocation.logical_block}",
                        self.device.device_id,
                    )

        sector_to_block: dict[int, int] = {}
        for block_id, ownership in self.device.ownership.items():
            sector = ownership.physical_sector
            existing_block = sector_to_block.get(sector)
            if existing_block is not None and existing_block != block_id:
                raise DeviceRejected(
                    FailureReason.MAPPING_CONFLICT,
                    f"blocks {existing_block} and {block_id} both map to sector {sector}",
                    self.device.device_id,
                )
            sector_to_block[sector] = block_id

            allocation = self.device.allocation.get(sector)
            if allocation is None:
                raise DeviceRejected(
                    FailureReason.MAPPING_CONFLICT,
                    f"block {block_id} maps to unallocated sector {sector}",
                    self.device.device_id,
                )
            if allocation.logical_block is not None and allocation.logical_block != block_id:
                raise DeviceRejected(
                    FailureReason.REMAP_ALLOCATION_CONFLICT,
                    f"block {block_id} mapping conflicts with sector allocation for "
                    f"block {allocation.logical_block}",
                    self.device.device_id,
                )

        for remap in self.device.remaps.values():
            if remap.state is not RemapState.PENDING:
                continue
            owner_block = sector_to_block.get(remap.new_sector)
            if owner_block is not None and owner_block != remap.logical_block:
                raise DeviceRejected(
                    FailureReason.REMAP_ALLOCATION_CONFLICT,
                        f"pending remap {remap.remap_id} targets sector "
                        f"{remap.new_sector} already mapped to block {owner_block}",
                        self.device.device_id,
                    )

    def complete_pending_remap(self, remap) -> None:
        block_id = remap.logical_block
        ownership = self.device.ownership.get(block_id)
        if ownership is None:
            raise DeviceRejected(
                FailureReason.BLOCK_NOT_MAPPED,
                f"remap {remap.remap_id} has no ownership record",
                self.device.device_id,
            )

        authoritative_entry = self.latest_entry_by_block.get(block_id)
        payload: bytes | None = None
        source_sector = self.device.sectors.get(remap.old_sector)
        source_tag = self.device.tags.get(block_id)
        if (
            source_sector is not None
            and source_sector.readable
            and source_tag is not None
            and source_tag.state is TagState.COMPLETE
            and source_tag.generation == ownership.tag_generation
            and source_tag.sequence == ownership.tag_sequence
            and _constant_time_equal(
                source_tag.checksum,
                integrity_digest(source_sector.payload, block_id, source_tag.generation),
            )
        ):
            payload = bytes(source_sector.payload)

        if payload is None and authoritative_entry is not None:
            if authoritative_entry.mapping_generation < remap.generation:
                raise DeviceRejected(
                    FailureReason.STALE_MAPPING_OVERWRITE,
                    f"journal entry for block {block_id} predates remap {remap.remap_id}",
                    self.device.device_id,
                )
            payload = bytes(authoritative_entry.payload)

        if payload is None:
            raise DeviceRejected(
                FailureReason.BAD_BLOCK_UNREADABLE,
                f"block {block_id} has a failed checksum and no authoritative journal "
                "payload for remap",
                self.device.device_id,
            )

        target_generation = remap.generation
        target_sequence = (
            authoritative_entry.sequence
            if authoritative_entry is not None
            and authoritative_entry.sequence > ownership.tag_sequence
            else ownership.tag_sequence + 1
        )

        self.device.sectors[remap.new_sector] = PhysicalSector(
            payload=payload,
            readable=True,
        )
        self.device.allocation[remap.new_sector] = SectorAllocation(
            sector=remap.new_sector,
            owner=AllocationOwner.DATA,
            logical_block=block_id,
            generation=target_generation,
            label=f"remap:{remap.remap_id}",
        )
        old_allocation = self.device.allocation.get(remap.old_sector)
        if old_allocation is None:
            self.device.allocation[remap.old_sector] = SectorAllocation(
                sector=remap.old_sector,
                owner=AllocationOwner.BAD,
                logical_block=block_id,
                generation=remap.generation,
                label=f"bad:{remap.remap_id}",
            )
        else:
            old_allocation.owner = AllocationOwner.BAD
            old_allocation.generation = remap.generation
        if source_sector is not None:
            source_sector.readable = False

        ownership.physical_sector = remap.new_sector
        ownership.generation = max(ownership.generation, remap.generation)
        ownership.mapping_generation = remap.generation
        ownership.tag_generation = target_generation
        ownership.tag_sequence = target_sequence
        if authoritative_entry is not None:
            ownership.latest_sequence = max(
                ownership.latest_sequence,
                authoritative_entry.sequence,
            )

        self.device.tags[block_id] = IntegrityTag(
            block_id=block_id,
            checksum=integrity_digest(payload, block_id, target_generation),
            generation=target_generation,
            sequence=target_sequence,
            state=TagState.COMPLETE,
            commit_id=remap.generation,
        )
        remap.state = RemapState.COMMITTED
        self.device.pending_blocks.pop(block_id, None)
        self.device.cache.invalidate(block_id)
        self.touched_blocks.add(block_id)
        self.increment("remaps_committed")
        self.increment("pending_blocks_resolved")

    def replay_entries(self) -> None:
        journal = self.device.journal
        if journal is None:
            return

        for entry in self.entries:
            self.tick()
            block_id = entry.logical_block
            ownership = self.device.ownership.get(block_id)
            if ownership is None:
                raise DeviceRejected(
                    FailureReason.BLOCK_NOT_MAPPED,
                    f"journal entry {entry.entry_id} references unmapped block {block_id}",
                    self.device.device_id,
                )

            already_applied = (
                entry.entry_id in journal.applied_entry_ids
                or entry.sequence <= ownership.latest_sequence
            )
            if already_applied:
                if self.state_matches_entry(block_id, ownership, entry):
                    journal.applied_entry_ids.add(entry.entry_id)
                    self.skipped_entry_ids.append(entry.entry_id)
                    self.touched_blocks.add(block_id)
                    self.increment("entries_skipped_idempotent")
                    continue
                raise DeviceRejected(
                    FailureReason.STALE_ENTRY_CONFLICT,
                    f"replay of {entry.entry_id} would change committed block {block_id}",
                    self.device.device_id,
                )

            self.check_geometry_epoch(entry)
            self.check_fencing(entry, ownership)
            self.apply_entry(entry, ownership)

    def check_geometry_epoch(self, entry: JournalEntry) -> None:
        geometry = self.device.geometry
        if entry.geometry_epoch == geometry.epoch:
            return
        retired_epoch = geometry.epochs.get(entry.geometry_epoch)
        if retired_epoch is None:
            raise DeviceRejected(
                FailureReason.UNKNOWN_GEOMETRY_EPOCH,
                f"entry {entry.entry_id} references unknown geometry epoch "
                f"{entry.geometry_epoch}",
                self.device.device_id,
            )
        if entry.logical_block >= retired_epoch.block_count:
            raise DeviceRejected(
                FailureReason.GEOMETRY_EPOCH_MISMATCH,
                f"entry {entry.entry_id} uses block {entry.logical_block} beyond old "
                f"geometry size {retired_epoch.block_count} after resize to epoch "
                f"{geometry.epoch}",
                self.device.device_id,
            )
        raise DeviceRejected(
            FailureReason.GEOMETRY_EPOCH_MISMATCH,
            f"entry {entry.entry_id} belongs to retired geometry epoch "
            f"{entry.geometry_epoch}; current epoch is {geometry.epoch}",
            self.device.device_id,
        )

    def check_fencing(self, entry: JournalEntry, ownership) -> None:
        if entry.journal_generation < ownership.generation:
            raise DeviceRejected(
                FailureReason.STALE_JOURNAL_GENERATION,
                f"entry {entry.entry_id} generation {entry.journal_generation} is older "
                f"than committed generation {ownership.generation} for block "
                f"{entry.logical_block}",
                self.device.device_id,
            )
        if entry.tag_generation < ownership.tag_generation:
            raise DeviceRejected(
                FailureReason.STALE_JOURNAL_GENERATION,
                f"entry {entry.entry_id} tag generation {entry.tag_generation} is older "
                f"than current tag generation {ownership.tag_generation}",
                self.device.device_id,
            )
        if entry.mapping_generation < ownership.mapping_generation:
            raise DeviceRejected(
                FailureReason.STALE_MAPPING_OVERWRITE,
                f"entry {entry.entry_id} mapping generation {entry.mapping_generation} "
                f"predates current mapping generation {ownership.mapping_generation}",
                self.device.device_id,
            )

    def state_matches_entry(self, block_id: int, ownership, entry: JournalEntry) -> bool:
        sector = self.device.sectors.get(ownership.physical_sector)
        tag = self.device.tags.get(block_id)
        if sector is None or not sector.readable or tag is None:
            return False
        if tag.state is not TagState.COMPLETE:
            return False
        if tag.generation != ownership.tag_generation or tag.sequence != ownership.tag_sequence:
            return False
        if sector.payload != entry.payload:
            return False
        expected = integrity_digest(sector.payload, block_id, tag.generation)
        return _constant_time_equal(tag.checksum, expected)

    def apply_entry(self, entry: JournalEntry, ownership) -> None:
        block_id = entry.logical_block
        target_sector = ownership.physical_sector
        allocation = self.device.allocation.get(target_sector)
        if allocation is not None and allocation.logical_block not in (None, block_id):
            raise DeviceRejected(
                FailureReason.REMAP_ALLOCATION_CONFLICT,
                f"journal entry {entry.entry_id} target sector {target_sector} is "
                f"allocated to block {allocation.logical_block}",
                self.device.device_id,
            )

        self.device.sectors[target_sector] = PhysicalSector(
            payload=bytes(entry.payload),
            readable=True,
        )
        checksum = entry.tag_checksum or integrity_digest(
            entry.payload,
            block_id,
            entry.tag_generation,
        )
        self.device.tags[block_id] = IntegrityTag(
            block_id=block_id,
            checksum=checksum,
            generation=entry.tag_generation,
            sequence=entry.sequence,
            state=TagState.COMPLETE,
            commit_id=entry.commit_id,
        )
        ownership.generation = max(ownership.generation, entry.journal_generation)
        ownership.tag_generation = entry.tag_generation
        ownership.mapping_generation = max(
            ownership.mapping_generation,
            entry.mapping_generation,
        )
        ownership.latest_sequence = entry.sequence
        ownership.tag_sequence = entry.sequence
        ownership.active = True
        self.device.allocation[target_sector] = SectorAllocation(
            sector=target_sector,
            owner=AllocationOwner.DATA,
            logical_block=block_id,
            generation=entry.journal_generation,
        )
        self.device.pending_blocks.pop(block_id, None)
        self.device.cache.invalidate(block_id)

        journal = self.device.journal
        if journal is not None:
            journal.applied_entry_ids.add(entry.entry_id)
        self.applied_entry_ids.append(entry.entry_id)
        self.touched_blocks.add(block_id)
        self.increment("entries_applied")

    def finalize_journal(self) -> None:
        journal = self.device.journal
        if journal is None:
            return
        if self.entries:
            latest_sequence = max(entry.sequence for entry in self.entries)
            journal.header.replayed_sequence = max(
                journal.header.replayed_sequence,
                latest_sequence,
            )
        journal.replay_completed = True

    def verify_all_blocks(self) -> None:
        for block_id in sorted(self.device.ownership):
            self.tick()
            self.device.read_block(block_id)
            self.increment("tags_verified")


def _constant_time_equal(left: str, right: str) -> bool:
    import hmac

    return hmac.compare_digest(left, right)
