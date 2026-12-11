"""Boundary and defensive-path coverage for malformed or partial metadata."""

import pytest

from dm_integrity_recovery import (
    AllocationOwner,
    BlockCache,
    BlockOwnership,
    CachedBlock,
    DeviceFleet,
    DeviceNotReady,
    DeviceRejected,
    FailureReason,
    Geometry,
    GeometryEpoch,
    IntegrityChecksumError,
    Journal,
    JournalHeader,
    PendingBlockRecovery,
    RemapRecord,
    RemapState,
    SectorAllocation,
    TagState,
    cleanup_failed_recovery,
    recover_device,
)
from tests.factories import (
    add_safe_journal_remap,
    attach_journal,
    make_device,
    make_entry,
    make_journal,
    make_tag,
    payload_bytes,
)


def test_payload_encoder_accepts_string_and_bytes():
    assert payload_bytes("abc") == b"abc"
    assert payload_bytes(b"abc") == b"abc"


def test_geometry_validates_constructor_inputs():
    with pytest.raises(ValueError):
        Geometry(logical_block_count=0)
    with pytest.raises(ValueError):
        Geometry(logical_block_count=4, physical_sector_count=2)
    with pytest.raises(ValueError):
        Geometry(epoch=0)

    geometry = Geometry(
        epoch=1,
        logical_block_count=4,
        physical_sector_count=8,
        epochs={1: GeometryEpoch(1, 4, 8)},
    )
    assert geometry.contains(0)
    assert not geometry.contains(4)
    assert not geometry.contains(0, epoch=99)


def test_geometry_resize_defaults_physical_capacity_and_rejects_bad_growth():
    geometry = Geometry(logical_block_count=8, physical_sector_count=32)
    previous = geometry.resize(10)

    assert previous.block_count == 8
    assert geometry.epoch == 2
    assert geometry.physical_sector_count == 34
    assert geometry.epochs[2].physical_sector_count == 34

    with pytest.raises(ValueError):
        geometry.resize(1)
    with pytest.raises(ValueError):
        geometry.resize(100, new_physical_sector_count=50)


def test_incomplete_section_reports_commit_failure():
    from tests.factories import make_section

    section = make_section(complete=False)
    assert section.commit_consistent() is False


def test_cache_eviction_invalidation_and_device_alias():
    cache = BlockCache(max_entries=2)
    cache.put(CachedBlock(0, b"a", "c0", 1, 1))
    cache.put(CachedBlock(1, b"b", "c1", 1, 1))
    cache.put(CachedBlock(2, b"c", "c2", 1, 1))

    assert set(cache.entries) == {1, 2}
    cache.invalidate(1)
    assert 1 not in cache.entries
    cache.invalidate()
    assert cache.entries == {}
    assert cache.invalidations == 2

    device = make_device()
    device.invalidate_cache(0)
    assert 0 not in device.cache.entries
    device.invalidate_cache()
    assert device.cache.entries == {}


def test_fleet_rejects_duplicate_device_and_lookup_returns_device():
    fleet = DeviceFleet()
    device = make_device()
    fleet.add(device)

    with pytest.raises(ValueError):
        fleet.add(device)
    assert fleet.get("integrity0") is device


def test_read_without_ownership_is_checksum_error():
    device = make_device()
    del device.ownership[0]

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)
    assert exc_info.value.reason is FailureReason.BLOCK_NOT_MAPPED


def test_read_with_missing_tag_is_explicit_error():
    device = make_device()
    del device.tags[0]

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)
    assert exc_info.value.reason is FailureReason.TAG_MISSING
    assert 0 not in device.cache.entries


def test_read_with_corrupt_tag_state_is_explicit_error():
    device = make_device()
    device.tags[0].state = TagState.CORRUPT

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)
    assert exc_info.value.reason is FailureReason.TAG_CORRUPT


def test_read_detects_allocation_owner_conflict():
    device = make_device()
    sector = device.ownership[0].physical_sector
    device.allocation[sector] = SectorAllocation(
        sector=sector,
        owner=AllocationOwner.DATA,
        logical_block=99,
    )

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)
    assert exc_info.value.reason is FailureReason.MAPPING_CONFLICT


def test_write_without_mapping_raises_device_not_ready():
    device = make_device()

    with pytest.raises(DeviceNotReady):
        device.write_block(99, b"data")


def test_write_recreates_missing_sector_and_verifies():
    device = make_device()
    sector = device.ownership[0].physical_sector
    del device.sectors[sector]

    tag = device.write_block(0, "new string payload")

    assert device.read_block(0) == b"new string payload"
    assert tag.generation == 2


def test_invalid_journal_magic_is_rejected():
    device = make_device()
    device.journal = Journal(
        header=JournalHeader(magic="not-a-journal", entry_count=0, section_count=0),
        sections=[],
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.JOURNAL_HEADER_INVALID


def test_header_section_count_mismatch_is_rejected():
    device = make_device()
    device.journal = make_journal([make_entry("entry-1", sequence=1, block_id=0)])
    device.journal.header.section_count = 2

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.HEADER_DATA_INCONSISTENT


def test_header_sequence_range_mismatch_is_rejected():
    device = make_device()
    device.journal = make_journal([make_entry("entry-1", sequence=1, block_id=0)])
    device.journal.header.tail_sequence = 99

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.HEADER_DATA_INCONSISTENT


def test_missing_current_geometry_epoch_is_rejected():
    device = make_device()
    device.geometry.epochs = {1: GeometryEpoch(1, 8, 32)}
    device.geometry.epoch = 2

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.GEOMETRY_EPOCH_MISMATCH


def test_ownership_outside_geometry_is_rejected():
    device = make_device()
    device.ownership[99] = BlockOwnership(99, 99, 1, 1, 1)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.BLOCK_OUT_OF_RANGE


def test_tag_outside_geometry_is_rejected():
    device = make_device()
    device.tags[99] = make_tag(99, b"outside")

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.BLOCK_OUT_OF_RANGE


def test_incomplete_journal_entry_is_skipped():
    device = make_device()
    entry = make_entry("partial-entry", sequence=1, block_id=0, complete=False)
    attach_journal(device, [entry])

    result = recover_device(device)

    assert result.entries_applied == 0
    assert result.stats["partial_entries_skipped"] == 1


def test_valid_mac_but_invalid_tag_checksum_is_rejected():
    device = make_device()
    entry = make_entry("bad-tag-checksum", sequence=1, block_id=0, payload=b"payload")
    entry.tag_checksum = "0" * 64
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.JOURNAL_ENTRY_INVALID


def test_mapped_block_without_allocation_is_rejected():
    device = make_device()
    del device.allocation[0]

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.MAPPING_CONFLICT


def test_ownership_allocation_owner_mismatch_is_rejected():
    device = make_device()
    device.allocation[0].logical_block = 99

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT


def test_remap_without_ownership_is_rejected():
    device = make_device()
    device.remaps["orphan-remap"] = RemapRecord(
        remap_id="orphan-remap",
        logical_block=99,
        old_sector=99,
        new_sector=20,
        generation=1,
        state=RemapState.PENDING,
    )
    device.pending_blocks[99] = PendingBlockRecovery(99, "bad", 1, "orphan-remap")

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.BLOCK_NOT_MAPPED


def test_failed_remap_cleanup_releases_tentative_allocation():
    device = make_device()
    from tests.factories import corrupt_tag_checksum

    corrupt_tag_checksum(device, 2)
    remap = RemapRecord(
        remap_id="tentative-remap",
        logical_block=2,
        old_sector=2,
        new_sector=20,
        generation=3,
        state=RemapState.PENDING,
    )
    device.remaps[remap.remap_id] = remap
    device.pending_blocks[2] = PendingBlockRecovery(2, "checksum_failure", 3, remap.remap_id)
    device.allocation[20] = SectorAllocation(
        sector=20,
        owner=AllocationOwner.DATA,
        logical_block=2,
        generation=3,
        label=f"remap:{remap.remap_id}",
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.BAD_BLOCK_UNREADABLE
    assert remap.state is RemapState.ROLLED_BACK
    assert 20 not in device.allocation
    assert device.pending_blocks == {}


def test_cleanup_leaves_terminal_remap_states_untouched():
    device = make_device()
    device.remaps["rolled"] = RemapRecord(
        "rolled", 0, 0, 20, 1, state=RemapState.ROLLED_BACK
    )
    device.remaps["failed"] = RemapRecord(
        "failed", 1, 1, 21, 1, state=RemapState.FAILED
    )

    cleanup_failed_recovery(device)

    assert device.remaps["rolled"].state is RemapState.ROLLED_BACK
    assert device.remaps["failed"].state is RemapState.FAILED


def test_journal_entry_for_unmapped_block_is_rejected():
    device = make_device(block_count=16)
    entry = make_entry("orphan-journal", sequence=1, block_id=99)
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.BLOCK_NOT_MAPPED


def test_idempotent_replay_conflict_when_payload_changed():
    device = make_device()
    ownership = device.ownership[0]
    ownership.latest_sequence = 1
    device.sectors[0].payload = b"committed-payload"
    device.tags[0] = make_tag(0, b"committed-payload", generation=1, sequence=1)
    entry = make_entry("seq-one", sequence=1, block_id=0, payload=b"different-payload")
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_ENTRY_CONFLICT


def test_idempotent_replay_conflict_when_sector_missing():
    device = make_device()
    ownership = device.ownership[0]
    ownership.latest_sequence = 1
    del device.sectors[0]
    entry = make_entry("seq-one", sequence=1, block_id=0, payload=b"committed-payload")
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_ENTRY_CONFLICT


def test_idempotent_replay_conflict_when_tag_partial():
    device = make_device()
    ownership = device.ownership[0]
    ownership.latest_sequence = 1
    device.sectors[0].payload = b"committed-payload"
    device.tags[0] = make_tag(0, b"committed-payload", generation=1, sequence=1,
                              state=TagState.PARTIAL)
    entry = make_entry("seq-one", sequence=1, block_id=0, payload=b"committed-payload")
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_ENTRY_CONFLICT


def test_idempotent_replay_conflict_when_tag_generation_differs():
    device = make_device()
    ownership = device.ownership[0]
    ownership.latest_sequence = 1
    device.sectors[0].payload = b"committed-payload"
    device.tags[0] = make_tag(0, b"committed-payload", generation=7, sequence=1)
    entry = make_entry("seq-one", sequence=1, block_id=0, payload=b"committed-payload")
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_ENTRY_CONFLICT


def test_unknown_geometry_epoch_entry_is_rejected():
    device = make_device()
    entry = make_entry("unknown-epoch", sequence=1, block_id=0, geometry_epoch=99)
    attach_journal(device, [entry], geometry_epoch=99)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.UNKNOWN_GEOMETRY_EPOCH


def test_retired_geometry_epoch_for_valid_old_block_is_rejected():
    device = make_device(block_count=8)
    from tests.factories import resize_filesystem

    resize_filesystem(device, new_block_count=16)
    entry = make_entry("retired-epoch", sequence=1, block_id=0, geometry_epoch=1)
    attach_journal(device, [entry], geometry_epoch=1)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.GEOMETRY_EPOCH_MISMATCH


def test_stale_tag_generation_fence_is_rejected():
    device = make_device()
    device.write_block(0, b"current-write")
    entry = make_entry(
        "stale-tag-generation",
        sequence=1,
        block_id=0,
        payload=b"old-write",
        journal_generation=2,
        tag_generation=1,
        mapping_generation=1,
    )
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_JOURNAL_GENERATION


def test_stale_mapping_generation_fence_is_rejected():
    device = make_device()
    ownership = device.ownership[0]
    ownership.generation = 10
    ownership.tag_generation = 10
    ownership.mapping_generation = 5
    device.tags[0] = make_tag(0, device.sectors[0].payload, generation=10, sequence=1)
    entry = make_entry(
        "stale-mapping-generation",
        sequence=1,
        block_id=0,
        payload=device.sectors[0].payload,
        journal_generation=10,
        tag_generation=10,
        mapping_generation=4,
    )
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_MAPPING_OVERWRITE


def test_remap_using_missing_old_allocation_can_be_completed_from_journal():
    device = make_device(block_count=8, physical_sector_count=64)
    remap, entry = add_safe_journal_remap(device, bad_block=2, target_sector=20)
    remap.old_sector = 99

    result = recover_device(device)

    assert result.remaps_committed == 1
    assert device.allocation[99].owner is AllocationOwner.BAD
    assert device.ownership[2].physical_sector == 20
    assert device.read_block(2) == entry.payload


def test_header_marked_inconsistent_is_rejected():
    device = make_device()
    device.journal = make_journal([make_entry("entry-1", sequence=1, block_id=0)])
    device.journal.header.consistent = False

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.HEADER_DATA_INCONSISTENT


def test_terminal_remap_state_is_ignored_during_reconciliation():
    device = make_device()
    device.remaps["rolled-remap"] = RemapRecord(
        remap_id="rolled-remap",
        logical_block=0,
        old_sector=0,
        new_sector=20,
        generation=2,
        state=RemapState.ROLLED_BACK,
    )

    result = recover_device(device)

    assert result.remaps_committed == 0
    assert device.state.value == "online"


def test_pending_remap_target_allocated_to_another_block_is_rejected():
    device = make_device()
    device.allocation[20] = SectorAllocation(
        sector=20,
        owner=AllocationOwner.DATA,
        logical_block=1,
        generation=1,
    )
    device.remaps["conflicting-remap"] = RemapRecord(
        remap_id="conflicting-remap",
        logical_block=2,
        old_sector=2,
        new_sector=20,
        generation=2,
        state=RemapState.PENDING,
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT


def test_duplicate_ownership_mapping_is_rejected():
    device = make_device()
    device.ownership[1].physical_sector = 0
    device.allocation[0].logical_block = 0

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.MAPPING_CONFLICT


def test_pending_remap_target_mapped_by_another_ownership_is_rejected():
    device = make_device()
    device.allocation[5].logical_block = None
    device.remaps["target-mapped-remap"] = RemapRecord(
        remap_id="target-mapped-remap",
        logical_block=2,
        old_sector=2,
        new_sector=5,
        generation=2,
        state=RemapState.PENDING,
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT


def test_pending_remap_with_valid_verified_source_copies_and_re_tags():
    device = make_device(block_count=8, physical_sector_count=32)
    source_payload = bytes(device.sectors[0].payload)
    remap = RemapRecord(
        remap_id="verified-source-remap",
        logical_block=0,
        old_sector=0,
        new_sector=20,
        generation=3,
        state=RemapState.PENDING,
    )
    device.remaps[remap.remap_id] = remap
    device.pending_blocks[0] = PendingBlockRecovery(0, "bad-block", 3, remap.remap_id)

    result = recover_device(device)

    assert result.remaps_committed == 1
    assert device.remaps[remap.remap_id].state is RemapState.COMMITTED
    assert device.ownership[0].physical_sector == 20
    assert device.read_block(0) == source_payload
    assert device.tags[0].generation == 3


def test_journal_entry_older_than_remap_generation_is_rejected():
    from tests.factories import corrupt_tag_checksum

    device = make_device()
    corrupt_tag_checksum(device, 2)
    entry = make_entry(
        "old-remap-journal",
        sequence=1,
        block_id=2,
        payload=b"old-journal",
        journal_generation=2,
        tag_generation=2,
        mapping_generation=2,
    )
    attach_journal(device, [entry])
    remap = RemapRecord(
        remap_id="newer-remap",
        logical_block=2,
        old_sector=2,
        new_sector=20,
        generation=3,
        state=RemapState.PENDING,
        entry_id=entry.entry_id,
        created_sequence=1,
    )
    device.remaps[remap.remap_id] = remap
    device.pending_blocks[2] = PendingBlockRecovery(2, "bad", 3, remap.remap_id)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)
    assert exc_info.value.reason is FailureReason.STALE_MAPPING_OVERWRITE


def test_apply_entry_defends_against_allocation_conflict():
    import time

    from dm_integrity_recovery.replay import RecoveryLimits, _RecoveryEngine

    device = make_device()
    engine = _RecoveryEngine(
        device,
        RecoveryLimits(),
        time.monotonic,
        time.monotonic(),
    )
    ownership = device.ownership[0]
    device.allocation[ownership.physical_sector].logical_block = 99
    entry = make_entry("conflicting-apply", sequence=1, block_id=0, payload=b"data")

    with pytest.raises(DeviceRejected) as exc_info:
        engine.apply_entry(entry, ownership)
    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT
