"""Recovery of one dm-integrity device must not affect fleet peers."""

import pytest

from dm_integrity_recovery import (
    DeviceNotReady,
    DeviceRejected,
    FailureReason,
    recover_fleet,
)
from tests.factories import (
    add_conflicting_remap,
    attach_journal,
    make_entry,
    make_fleet_with_pair,
    resize_filesystem,
)


def test_rejected_target_leaves_peer_read_write():
    fleet, target, peer = make_fleet_with_pair()
    resize_filesystem(target, new_block_count=16)
    add_conflicting_remap(target, bad_block=2, target_sector=12)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_fleet(fleet, "integrity-target")

    assert exc_info.value.reason is FailureReason.REMAP_ALLOCATION_CONFLICT
    assert target.state.value == "rejected"

    assert peer.state.value == "ready"
    assert peer.read_block(0) == b"peer-data-integrity-peer-0"
    tag = peer.write_block(0, b"peer-continues-writing")
    assert peer.read_block(0) == b"peer-continues-writing"
    assert tag.generation == 2

    with pytest.raises(DeviceNotReady):
        target.read_block(0)


def test_successful_target_recovery_does_not_mutate_peer():
    fleet, target, peer = make_fleet_with_pair()
    peer_before = {block: bytes(sector.payload) for block, sector in peer.sectors.items()}
    attach_journal(target, [make_entry("target-write", sequence=1, block_id=0, payload=b"target")])

    result = recover_fleet(fleet, "integrity-target")

    assert result.device_id == "integrity-target"
    assert target.read_block(0) == b"target"
    assert {block: bytes(sector.payload) for block, sector in peer.sectors.items()} == peer_before
    assert peer.read_block(1) == b"peer-data-integrity-peer-1"


def test_unknown_fleet_device_is_explicit_error():
    fleet, _, peer = make_fleet_with_pair()

    with pytest.raises(DeviceRejected) as exc_info:
        recover_fleet(fleet, "missing-device")

    assert exc_info.value.reason is FailureReason.UNKNOWN_DEVICE
    assert peer.read_block(0) == b"peer-data-integrity-peer-0"


def test_repeated_recovery_of_rejected_device_is_refused_without_mutation():
    fleet, target, peer = make_fleet_with_pair()
    resize_filesystem(target, new_block_count=16)
    add_conflicting_remap(target, bad_block=2, target_sector=12)

    with pytest.raises(DeviceRejected):
        recover_fleet(fleet, "integrity-target")

    peer.write_block(0, b"still-available")
    with pytest.raises(DeviceRejected) as exc_info:
        recover_fleet(fleet, "integrity-target")

    assert exc_info.value.reason is FailureReason.DEVICE_REJECTED
    assert peer.read_block(0) == b"still-available"
