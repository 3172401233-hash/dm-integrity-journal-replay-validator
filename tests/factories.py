"""Deterministic builders for dm-integrity crash and recovery scenarios."""

from __future__ import annotations

from dm_integrity_recovery import (
    AllocationOwner,
    CachedBlock,
    BlockOwnership,
    DeviceFleet,
    Geometry,
    IntegrityDevice,
    IntegrityTag,
    Journal,
    JournalEntry,
    JournalHeader,
    JournalSection,
    PhysicalSector,
    PendingBlockRecovery,
    RemapRecord,
    RemapState,
    SectorAllocation,
    TagState,
    integrity_digest,
)


def payload_bytes(payload: bytes | str) -> bytes:
    if isinstance(payload, str):
        return payload.encode("utf-8")
    return bytes(payload)


def make_tag(
    block_id: int,
    payload: bytes | str,
    generation: int = 1,
    sequence: int = 1,
    state: TagState = TagState.COMPLETE,
    commit_id: int | None = None,
) -> IntegrityTag:
    data = payload_bytes(payload)
    return IntegrityTag(
        block_id=block_id,
        checksum=integrity_digest(data, block_id, generation),
        generation=generation,
        sequence=sequence,
        state=state,
        commit_id=commit_id,
    )


def make_ownership(
    block_id: int,
    physical_sector: int | None = None,
    generation: int = 1,
    tag_generation: int | None = None,
    mapping_generation: int = 1,
    latest_sequence: int = 0,
    tag_sequence: int = 1,
) -> BlockOwnership:
    return BlockOwnership(
        block_id=block_id,
        physical_sector=block_id if physical_sector is None else physical_sector,
        generation=generation,
        tag_generation=generation if tag_generation is None else tag_generation,
        mapping_generation=mapping_generation,
        latest_sequence=latest_sequence,
        tag_sequence=tag_sequence,
    )


def make_device(
    device_id: str = "integrity0",
    block_count: int = 8,
    physical_sector_count: int = 32,
    *,
    generation: int = 1,
    payload_prefix: str = "initial-data",
) -> IntegrityDevice:
    geometry = Geometry(
        epoch=1,
        logical_block_count=block_count,
        physical_sector_count=physical_sector_count,
    )
    device = IntegrityDevice(device_id=device_id, geometry=geometry)
    for block_id in range(block_count):
        data = f"{payload_prefix}-{device_id}-{block_id}".encode("utf-8")
        device.sectors[block_id] = PhysicalSector(payload=data, readable=True)
        device.tags[block_id] = make_tag(block_id, data, generation=generation)
        device.allocation[block_id] = SectorAllocation(
            sector=block_id,
            owner=AllocationOwner.DATA,
            logical_block=block_id,
            generation=generation,
            label="identity",
        )
        device.ownership[block_id] = make_ownership(
            block_id,
            physical_sector=block_id,
            generation=generation,
        )
    return device


def make_entry(
    entry_id: str = "entry-1",
    sequence: int = 1,
    block_id: int = 0,
    payload: bytes | str = b"journal-payload",
    *,
    journal_generation: int = 1,
    geometry_epoch: int = 1,
    tag_generation: int | None = None,
    mapping_generation: int = 1,
    commit_id: int = 1,
    complete: bool = True,
    seal: bool = True,
) -> JournalEntry:
    data = payload_bytes(payload)
    effective_tag_generation = journal_generation if tag_generation is None else tag_generation
    entry = JournalEntry(
        entry_id=entry_id,
        sequence=sequence,
        logical_block=block_id,
        payload=data,
        journal_generation=journal_generation,
        geometry_epoch=geometry_epoch,
        tag_generation=effective_tag_generation,
        mapping_generation=mapping_generation,
        commit_id=commit_id,
        complete=complete,
    )
    if seal:
        entry.seal()
    return entry


def make_section(
    section_id: int = 0,
    entries: list[JournalEntry] | None = None,
    *,
    commit_id: int = 1,
    sector_count: int = 8,
    complete: bool = True,
    sector_commit_ids: list[int] | None = None,
) -> JournalSection:
    return JournalSection(
        section_id=section_id,
        entries=list(entries or []),
        commit_id=commit_id,
        sector_commit_ids=(
            list(sector_commit_ids)
            if sector_commit_ids is not None
            else [commit_id] * sector_count
        ),
        complete=complete,
    )


def make_journal(
    entries: list[JournalEntry],
    *,
    journal_generation: int = 1,
    geometry_epoch: int = 1,
    commit_id: int = 1,
    section_id: int = 0,
    header_consistent: bool = True,
    section_complete: bool = True,
    sector_commit_ids: list[int] | None = None,
    head_sequence: int | None = None,
    tail_sequence: int | None = None,
    entry_count: int | None = None,
    section_count: int = 1,
) -> Journal:
    ordered = sorted(entries, key=lambda entry: (entry.sequence, entry.entry_id))
    section = make_section(
        section_id,
        ordered,
        commit_id=commit_id,
        complete=section_complete,
        sector_commit_ids=sector_commit_ids,
    )
    header = JournalHeader(
        journal_generation=journal_generation,
        geometry_epoch=geometry_epoch,
        head_sequence=min((entry.sequence for entry in ordered), default=0)
        if head_sequence is None
        else head_sequence,
        tail_sequence=max((entry.sequence for entry in ordered), default=0)
        if tail_sequence is None
        else tail_sequence,
        entry_count=len(ordered) if entry_count is None else entry_count,
        section_count=section_count,
        commit_id=commit_id,
        consistent=header_consistent,
    )
    return Journal(header=header, sections=[section])


def attach_journal(
    device: IntegrityDevice,
    entries: list[JournalEntry],
    **kwargs: object,
) -> Journal:
    journal = make_journal(entries, **kwargs)  # type: ignore[arg-type]
    device.journal = journal
    return journal


def resize_filesystem(device: IntegrityDevice, new_block_count: int = 16,
                      new_physical_sector_count: int = 64) -> int:
    previous_epoch = device.geometry.resize(
        new_block_count,
        new_physical_sector_count,
    ).epoch
    for block_id in range(device.geometry.epochs[previous_epoch].block_count, new_block_count):
        data = f"filesystem-new-sector-{block_id}".encode("utf-8")
        generation = 2
        device.sectors[block_id] = PhysicalSector(payload=data, readable=True)
        device.tags[block_id] = make_tag(block_id, data, generation=generation, sequence=1)
        device.allocation[block_id] = SectorAllocation(
            sector=block_id,
            owner=AllocationOwner.FILESYSTEM,
            logical_block=block_id,
            generation=generation,
            label="filesystem-growth",
        )
        device.ownership[block_id] = make_ownership(
            block_id,
            physical_sector=block_id,
            generation=generation,
            tag_generation=generation,
            mapping_generation=generation,
            tag_sequence=1,
        )
    return previous_epoch


def corrupt_payload(device: IntegrityDevice, block_id: int) -> bytes:
    ownership = device.ownership[block_id]
    sector = device.sectors[ownership.physical_sector]
    sector.payload = b"CORRUPTED-PAYLOAD"
    return sector.payload


def corrupt_tag_checksum(device: IntegrityDevice, block_id: int) -> None:
    device.tags[block_id].checksum = "0" * 64


def make_tag_partial(device: IntegrityDevice, block_id: int) -> None:
    device.tags[block_id].state = TagState.PARTIAL


def make_sector_unreadable(device: IntegrityDevice, block_id: int) -> None:
    ownership = device.ownership[block_id]
    device.sectors[ownership.physical_sector].readable = False


def populate_cache(
    device: IntegrityDevice,
    block_id: int,
    payload: bytes | str | None = None,
    *,
    checksum: str | None = None,
    generation: int | None = None,
    tag_sequence: int | None = None,
) -> None:
    ownership = device.ownership[block_id]
    tag = device.tags[block_id]
    data = device.sectors[ownership.physical_sector].payload if payload is None else payload_bytes(payload)
    device.cache.put(
        CachedBlock(
            block_id=block_id,
            payload=data,
            checksum=tag.checksum if checksum is None else checksum,
            generation=tag.generation if generation is None else generation,
            tag_sequence=tag.sequence if tag_sequence is None else tag_sequence,
        )
    )


def add_conflicting_remap(
    device: IntegrityDevice,
    *,
    bad_block: int = 2,
    target_sector: int = 12,
    generation: int = 3,
    state: RemapState = RemapState.PENDING,
) -> RemapRecord:
    ownership = device.ownership[bad_block]
    remap = RemapRecord(
        remap_id="remap-conflict-1",
        logical_block=bad_block,
        old_sector=ownership.physical_sector,
        new_sector=target_sector,
        generation=generation,
        state=state,
        reason="checksum_failure",
        created_sequence=100,
    )
    device.remaps[remap.remap_id] = remap
    if state is RemapState.PENDING:
        device.pending_blocks[bad_block] = PendingBlockRecovery(
            block_id=bad_block,
            reason="checksum_failure",
            generation=generation,
            remap_id=remap.remap_id,
        )
    if state is RemapState.COMMITTED:
        ownership.physical_sector = target_sector
        ownership.mapping_generation = generation
        ownership.tag_generation = generation
    return remap


def add_safe_journal_remap(
    device: IntegrityDevice,
    *,
    bad_block: int = 2,
    target_sector: int = 20,
    generation: int = 3,
    payload: bytes = b"repaired-bad-block-from-journal",
) -> tuple[RemapRecord, JournalEntry]:
    corrupt_tag_checksum(device, bad_block)
    entry = make_entry(
        entry_id="remap-journal-entry",
        sequence=10,
        block_id=bad_block,
        payload=payload,
        journal_generation=generation,
        tag_generation=generation,
        mapping_generation=generation,
    )
    attach_journal(device, [entry], journal_generation=generation)
    remap = RemapRecord(
        remap_id="remap-safe-1",
        logical_block=bad_block,
        old_sector=device.ownership[bad_block].physical_sector,
        new_sector=target_sector,
        generation=generation,
        state=RemapState.PENDING,
        reason="checksum_failure",
        entry_id=entry.entry_id,
        created_sequence=10,
    )
    device.remaps[remap.remap_id] = remap
    device.pending_blocks[bad_block] = PendingBlockRecovery(
        block_id=bad_block,
        reason="checksum_failure",
        generation=generation,
        remap_id=remap.remap_id,
    )
    return remap, entry


def make_fleet_with_pair() -> tuple[DeviceFleet, IntegrityDevice, IntegrityDevice]:
    fleet = DeviceFleet()
    target = make_device("integrity-target", block_count=8)
    peer = make_device("integrity-peer", block_count=4, payload_prefix="peer-data")
    fleet.add(target)
    fleet.add(peer)
    return fleet, target, peer
