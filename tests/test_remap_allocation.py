"""Bad-block remap transactions and physical allocation uniqueness."""

import pytest

from dm_integrity_recovery import (
    AllocationOwner,
    DeviceNotReady,
    DeviceRejected,
    FailureReason,
    RemapRecord,
    RemapState,
    recover_device,
)
from tests.factories import (
    add_conflicting_remap,
    add_safe_journal_remap,
    corrupt_tag_checksum,
    make_device,
    resize_filesystem,
)


def assert_unique_physical_mappings(device) -> None:
    seen: dict[int, int] = {}
    for block_id, ownership in device.ownership.items():
        sector = ownership.physical_sector
        assert sector not in seen, f"sector {sector} double-mapped"
        seen[sector] = block_id


def test_pending_remap_to_filesystem_sector_is_rejected_and_rolled_back():
    device = make_device(block_count=8, physical_sector_count=64)
    resize_filesystem(device, new_block_count=16, new_physical_sector_count=64)
    corrupt_tag_checksum(device, block_id=2)
    remap = add_conflicting_remap(
        device,
        bad_block=2,
        target_sector=12,
        state=RemapState.PENDING,
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT
    assert device.state.value == "rejected"
    assert device.io_enabled is False
    assert remap.state is RemapState.ROLLED_BACK
    assert device.pending_blocks == {}
    assert device.ownership[2].physical_sector == 2
    assert device.allocation[12].owner is AllocationOwner.FILESYSTEM
    assert device.allocation[12].logical_block == 12
    assert_unique_physical_mappings(device)
    with pytest.raises(DeviceNotReady):
        device.read_block(2)


def test_committed_double_mapping_is_compensated_and_rejected():
    device = make_device(block_count=8, physical_sector_count=64)
    resize_filesystem(device, new_block_count=16, new_physical_sector_count=64)
    remap = add_conflicting_remap(
        device,
        bad_block=2,
        target_sector=12,
        state=RemapState.COMMITTED,
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT
    assert remap.state is RemapState.ROLLED_BACK
    assert device.ownership[2].physical_sector == 2
    assert device.ownership[12].physical_sector == 12
    assert device.allocation[12].owner is AllocationOwner.FILESYSTEM
    assert_unique_physical_mappings(device)


def test_safe_pending_remap_uses_authoritative_journal_and_commits_once():
    device = make_device(block_count=8, physical_sector_count=64)
    remap, entry = add_safe_journal_remap(device, bad_block=2, target_sector=20)

    result = recover_device(device)

    assert result.remaps_committed == 1
    assert result.pending_blocks_resolved == 1
    assert result.entries_skipped_idempotent == 1
    committed_remap = device.remaps[remap.remap_id]
    assert committed_remap.state is RemapState.COMMITTED
    assert device.pending_blocks == {}
    assert device.ownership[2].physical_sector == 20
    assert device.allocation[20].logical_block == 2
    assert device.allocation[2].owner is AllocationOwner.BAD
    assert device.read_block(2) == entry.payload
    assert_unique_physical_mappings(device)

    repeated = recover_device(device)
    assert repeated.remaps_committed == 1
    assert repeated.entries_applied == 0
    assert device.read_block(2) == entry.payload


def test_pending_remap_without_readable_source_or_journal_is_rejected():
    device = make_device(block_count=8, physical_sector_count=64)
    corrupt_tag_checksum(device, block_id=2)
    from dm_integrity_recovery import PendingBlockRecovery

    remap = RemapRecord(
        remap_id="remap-unsafe",
        logical_block=2,
        old_sector=2,
        new_sector=20,
        generation=3,
        state=RemapState.PENDING,
    )
    device.remaps[remap.remap_id] = remap
    device.pending_blocks[2] = PendingBlockRecovery(
        block_id=2,
        reason="checksum_failure",
        generation=3,
        remap_id=remap.remap_id,
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.BAD_BLOCK_UNREADABLE
    assert remap.state is RemapState.ROLLED_BACK
    assert device.pending_blocks == {}
    assert 20 not in device.allocation
    assert device.state.value == "rejected"


def test_committed_remap_with_inconsistent_ownership_is_rejected():
    device = make_device()
    remap = RemapRecord(
        remap_id="remap-bad-state",
        logical_block=1,
        old_sector=1,
        new_sector=20,
        generation=2,
        state=RemapState.COMMITTED,
    )
    device.remaps[remap.remap_id] = remap

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.REMAP_STATE_INCONSISTENT
