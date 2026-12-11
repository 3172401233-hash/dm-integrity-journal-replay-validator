"""End-to-end reconstruction of the resize, replay, remap and tag incidents."""

import pytest

from dm_integrity_recovery import (
    DeviceRejected,
    FailureReason,
    RecoveryLimits,
    RemapState,
    recover_device,
    recover_fleet,
)
from tests.factories import (
    add_conflicting_remap,
    attach_journal,
    corrupt_tag_checksum,
    make_device,
    make_entry,
    make_fleet_with_pair,
    make_tag_partial,
    populate_cache,
    resize_filesystem,
)


def unique_mappings(device) -> bool:
    seen = set()
    for ownership in device.ownership.values():
        if ownership.physical_sector in seen:
            return False
        seen.add(ownership.physical_sector)
    return True


def test_full_dangerous_incident_fails_closed_and_isolates_peer():
    fleet, target, peer = make_fleet_with_pair()
    resize_filesystem(target, new_block_count=16, new_physical_sector_count=64)

    stale_entry = make_entry(
        "old-resize-entry",
        sequence=1,
        block_id=10,
        payload=b"OLD-ENTRY-NEW-BLOCK",
        journal_generation=1,
        geometry_epoch=1,
        tag_generation=1,
        mapping_generation=1,
    )
    attach_journal(target, [stale_entry], journal_generation=1, geometry_epoch=1)

    populate_cache(target, 2)
    corrupt_tag_checksum(target, 2)
    make_tag_partial(target, 3)
    add_conflicting_remap(
        target,
        bad_block=2,
        target_sector=12,
        state=RemapState.PENDING,
    )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_fleet(fleet, "integrity-target", RecoveryLimits())

    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT
    assert target.state.value == "rejected"
    assert target.io_enabled is False
    assert unique_mappings(target)
    assert target.remaps["remap-conflict-1"].state is RemapState.ROLLED_BACK
    assert target.pending_blocks == {}
    assert target.cache.entries == {}
    assert target.journal.quarantined is True
    assert target.sectors[12].payload == b"filesystem-new-sector-12"
    assert target.sectors[10].payload == b"filesystem-new-sector-10"

    assert peer.read_block(0) == b"peer-data-integrity-peer-0"
    peer.write_block(1, b"unaffected-device-io")
    assert peer.read_block(1) == b"unaffected-device-io"

    with pytest.raises(DeviceRejected) as second:
        recover_fleet(fleet, "integrity-target")
    assert second.value.reason is FailureReason.DEVICE_REJECTED
    assert peer.read_block(1) == b"unaffected-device-io"


def test_full_recoverable_incident_restores_io_and_replays_idempotently():
    device = make_device("dm-integrity-0", block_count=8, physical_sector_count=64)
    resize_filesystem(device, new_block_count=16, new_physical_sector_count=64)

    remap_payload = b"authoritative-remapped-block"
    entries = [
        make_entry(
            "post-resize-new-write",
            sequence=3,
            block_id=13,
            payload=b"post-resize-write",
            journal_generation=2,
            geometry_epoch=2,
            tag_generation=2,
            mapping_generation=2,
        ),
        make_entry(
            "repair-half-tag",
            sequence=4,
            block_id=4,
            payload=b"half-tag-repaired",
            journal_generation=1,
            geometry_epoch=2,
            tag_generation=1,
            mapping_generation=1,
        ),
        make_entry(
            "remap-authoritative-write",
            sequence=10,
            block_id=2,
            payload=remap_payload,
            journal_generation=3,
            geometry_epoch=2,
            tag_generation=3,
            mapping_generation=3,
        ),
    ]
    attach_journal(device, entries, journal_generation=3, geometry_epoch=2)

    corrupt_tag_checksum(device, 2)
    make_tag_partial(device, 4)
    populate_cache(device, 4, payload=b"stale-half-tag-cache")

    from dm_integrity_recovery import PendingBlockRecovery, RemapRecord

    remap = RemapRecord(
        remap_id="remap-recovery-1",
        logical_block=2,
        old_sector=2,
        new_sector=20,
        generation=3,
        state=RemapState.PENDING,
        reason="checksum_failure",
        entry_id="remap-authoritative-write",
        created_sequence=10,
    )
    device.remaps[remap.remap_id] = remap
    device.pending_blocks[2] = PendingBlockRecovery(
        block_id=2,
        reason="checksum_failure",
        generation=3,
        remap_id=remap.remap_id,
    )

    result = recover_device(device, RecoveryLimits(deadline_seconds=5.0))

    assert result.elapsed_seconds < 5.0
    assert result.status.value == "recovered"
    assert result.io_restored is True
    assert result.remaps_committed == 1
    assert result.pending_blocks_resolved == 1
    assert device.state.value == "online"
    assert device.remaps[remap.remap_id].state is RemapState.COMMITTED
    assert device.pending_blocks == {}
    assert unique_mappings(device)
    assert device.read_block(13) == b"post-resize-write"
    assert device.read_block(4) == b"half-tag-repaired"
    assert device.read_block(2) == remap_payload
    assert device.ownership[2].physical_sector == 20

    repeated = recover_device(device)
    assert repeated.entries_applied == 0
    assert repeated.entries_skipped_idempotent == 3
    assert device.read_block(13) == b"post-resize-write"
    assert device.read_block(4) == b"half-tag-repaired"
    assert device.read_block(2) == remap_payload
