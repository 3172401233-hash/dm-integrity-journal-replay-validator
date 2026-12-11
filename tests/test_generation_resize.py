"""Online resize and generation fencing across layout epochs."""

import pytest

from dm_integrity_recovery import (
    DeviceNotReady,
    DeviceRejected,
    FailureReason,
    recover_device,
)
from tests.factories import (
    attach_journal,
    make_device,
    make_entry,
    resize_filesystem,
)


def test_resize_adds_independent_new_blocks_without_touching_old_mappings():
    device = make_device(block_count=8, physical_sector_count=32)
    old_mappings = {
        block_id: ownership.physical_sector
        for block_id, ownership in device.ownership.items()
    }

    previous_epoch = resize_filesystem(device, new_block_count=16, new_physical_sector_count=64)

    assert previous_epoch == 1
    assert device.geometry.epoch == 2
    assert device.geometry.logical_block_count == 16
    assert {
        block_id: ownership.physical_sector
        for block_id, ownership in device.ownership.items()
        if block_id < 8
    } == old_mappings
    assert device.read_block(12) == b"filesystem-new-sector-12"
    assert device.read_block(0) == b"initial-data-integrity0-0"


def test_old_epoch_entry_beyond_old_geometry_cannot_reuse_new_block_number():
    device = make_device(block_count=8)
    resize_filesystem(device, new_block_count=16)
    stale_entry = make_entry(
        "old-epoch-entry",
        sequence=5,
        block_id=10,
        payload=b"STALE-RESIZED-BLOCK",
        journal_generation=1,
        geometry_epoch=1,
        tag_generation=1,
        mapping_generation=1,
    )
    attach_journal(device, [stale_entry], journal_generation=1, geometry_epoch=1)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.GEOMETRY_EPOCH_MISMATCH
    assert device.sectors[10].payload == b"filesystem-new-sector-10"
    assert device.state.value == "rejected"
    with pytest.raises(DeviceNotReady):
        device.read_block(10)


def test_stale_generation_entry_in_current_epoch_cannot_overwrite_new_fs_data():
    device = make_device(block_count=8)
    resize_filesystem(device, new_block_count=16)
    stale_entry = make_entry(
        "stale-generation-entry",
        sequence=5,
        block_id=12,
        payload=b"OLD-GENERATION-OVERWRITE",
        journal_generation=1,
        geometry_epoch=2,
        tag_generation=1,
        mapping_generation=1,
    )
    attach_journal(device, [stale_entry], journal_generation=1, geometry_epoch=2)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.STALE_JOURNAL_GENERATION
    assert device.sectors[12].payload == b"filesystem-new-sector-12"
    assert device.ownership[12].generation == 2


def test_current_generation_journal_entry_after_resize_replays():
    device = make_device(block_count=8)
    resize_filesystem(device, new_block_count=16)
    entry = make_entry(
        "post-resize-write",
        sequence=1,
        block_id=12,
        payload=b"post-resize-journal-data",
        journal_generation=2,
        geometry_epoch=2,
        tag_generation=2,
        mapping_generation=2,
    )
    attach_journal(device, [entry], journal_generation=2, geometry_epoch=2)

    result = recover_device(device)

    assert result.entries_applied == 1
    assert device.read_block(12) == b"post-resize-journal-data"
    assert device.tags[12].generation == 2
    assert device.ownership[12].latest_sequence == 1


def test_resize_is_growth_only_and_rejects_shrink():
    device = make_device(block_count=8)
    with pytest.raises(ValueError):
        device.geometry.resize(4)

    assert device.geometry.logical_block_count == 8
