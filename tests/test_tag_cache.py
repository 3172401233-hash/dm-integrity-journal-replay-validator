"""Integrity verification must fail loudly and never use stale cache content."""

import pytest

from dm_integrity_recovery import (
    DeviceRejected,
    FailureReason,
    IntegrityChecksumError,
    recover_device,
)
from tests.factories import (
    attach_journal,
    corrupt_payload,
    corrupt_tag_checksum,
    make_device,
    make_entry,
    make_tag_partial,
    make_sector_unreadable,
    populate_cache,
)


def test_successful_read_verifies_durable_tag_and_populates_cache():
    device = make_device()
    recover_device(device)

    first = device.read_block(0)
    second = device.read_block(0)

    assert first == second == b"initial-data-integrity0-0"
    assert 0 in device.cache.entries
    assert device.cache.hits >= 1


def test_checksum_failure_raises_even_when_cache_has_good_content():
    device = make_device()
    good_payload = bytes(device.sectors[0].payload)
    populate_cache(device, 0, payload=good_payload)
    corrupt_payload(device, 0)

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)

    assert exc_info.value.reason is FailureReason.CHECKSUM_MISMATCH
    assert device.cache.entries.get(0) is None
    assert device.mismatch_count == 1
    assert device.cache.hits == 1


def test_partial_tag_is_reported_instead_of_returning_cached_payload():
    device = make_device()
    populate_cache(device, 0)
    make_tag_partial(device, 0)

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)

    assert exc_info.value.reason is FailureReason.TAG_PARTIAL_WRITE
    assert device.cache.entries.get(0) is None


def test_corrupt_tag_checksum_is_explicit_error():
    device = make_device()
    corrupt_tag_checksum(device, 0)

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)

    assert exc_info.value.reason is FailureReason.CHECKSUM_MISMATCH
    assert exc_info.value.expected is not None
    assert exc_info.value.actual == "0" * 64


def test_unreadable_data_sector_is_explicit_error():
    device = make_device()
    make_sector_unreadable(device, 0)

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)

    assert exc_info.value.reason is FailureReason.SECTOR_UNREADABLE


def test_tag_generation_mismatch_is_not_masked_by_cache():
    device = make_device()
    populate_cache(device, 0)
    device.tags[0].generation += 1

    with pytest.raises(IntegrityChecksumError) as exc_info:
        device.read_block(0)

    assert exc_info.value.reason is FailureReason.TAG_GENERATION_MISMATCH
    assert device.cache.entries.get(0) is None


def test_checksum_failure_during_recovery_rejects_device():
    device = make_device()
    corrupt_payload(device, 0)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.CHECKSUM_MISMATCH
    assert device.state.value == "rejected"
    assert device.io_enabled is False
    assert device.cache.entries == {}


def test_half_updated_tag_is_repaired_by_valid_journal_entry():
    device = make_device()
    make_tag_partial(device, 0)
    populate_cache(device, 0, payload=b"stale-cached-value")
    entry = make_entry("repair-half-tag", sequence=1, block_id=0, payload=b"repaired-tag")
    attach_journal(device, [entry])

    result = recover_device(device)

    assert result.entries_applied == 1
    assert device.tags[0].state.value == "complete"
    assert device.read_block(0) == b"repaired-tag"
    assert device.cache.entries[0].payload == b"repaired-tag"


def test_half_updated_tag_without_journal_causes_explicit_rejection():
    device = make_device()
    make_tag_partial(device, 0)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.TAG_PARTIAL_WRITE
    assert device.state.value == "rejected"


def test_successful_replay_invalidates_stale_cache_alias():
    device = make_device()
    populate_cache(device, 0, payload=b"old-cached-write")
    attach_journal(
        device,
        [make_entry("fresh-write", sequence=1, block_id=0, payload=b"new-durable-write")],
    )

    recover_device(device)

    assert device.cache.entries[0].payload == b"new-durable-write"
    assert device.read_block(0) == b"new-durable-write"
