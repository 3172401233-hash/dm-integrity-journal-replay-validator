"""Five-second recovery budget and hard metadata/resource caps."""

import time

import pytest

from dm_integrity_recovery import (
    DeviceRejected,
    FailureReason,
    JournalHeader,
    Journal,
    PendingBlockRecovery,
    RecoveryLimits,
    RemapRecord,
    RemapState,
    recover_device,
    recover_fleet,
)
from tests.factories import (
    attach_journal,
    make_device,
    make_entry,
    make_fleet_with_pair,
    make_section,
    populate_cache,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_default_recovery_completes_within_five_seconds():
    device = make_device()
    entries = [
        make_entry(f"entry-{index}", sequence=index + 1, block_id=0, payload=f"v{index}".encode())
        for index in range(50)
    ]
    attach_journal(device, entries)

    started = time.monotonic()
    result = recover_device(device, RecoveryLimits(deadline_seconds=5.0))
    elapsed = time.monotonic() - started

    assert elapsed < 5.0
    assert result.elapsed_seconds < 5.0
    assert result.entries_applied == 50


def test_deadline_breach_is_explicit_failure():
    device = make_device()
    attach_journal(device, [make_entry("entry-1", sequence=1, block_id=0)])
    calls = 0

    def wedged_clock() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 6.0

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(deadline_seconds=5.0), wedged_clock)

    assert exc_info.value.reason is FailureReason.RECOVERY_DEADLINE
    assert device.state.value == "rejected"


def test_deadline_is_rechecked_during_journal_scan():
    device = make_device()
    attach_journal(device, [make_entry("entry-1", sequence=1, block_id=0)])
    calls = 0

    def slow_clock() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls <= 3 else 6.0

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(deadline_seconds=5.0), slow_clock)

    assert exc_info.value.reason is FailureReason.RECOVERY_DEADLINE


def test_journal_entry_cap_is_enforced():
    device = make_device()
    entries = [
        make_entry(f"entry-{index}", sequence=index + 1, block_id=index % 8)
        for index in range(4)
    ]
    attach_journal(device, entries)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(max_journal_entries=3))

    assert exc_info.value.reason is FailureReason.JOURNAL_LIMIT_EXCEEDED


def test_journal_section_cap_is_enforced():
    device = make_device()
    sections = [
        make_section(
            section_id=index,
            entries=[make_entry(f"entry-{index}", sequence=index + 1, block_id=index)],
            commit_id=1,
        )
        for index in range(3)
    ]
    header = JournalHeader(
        head_sequence=1,
        tail_sequence=3,
        entry_count=3,
        section_count=3,
    )
    device.journal = Journal(header=header, sections=sections)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(max_journal_sections=2))

    assert exc_info.value.reason is FailureReason.JOURNAL_LIMIT_EXCEEDED


def test_tag_cap_is_enforced():
    device = make_device(block_count=8)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(max_tags=3))

    assert exc_info.value.reason is FailureReason.TAG_LIMIT_EXCEEDED


def test_remap_cap_is_enforced():
    device = make_device()
    for index in range(4):
        device.remaps[f"remap-{index}"] = RemapRecord(
            remap_id=f"remap-{index}",
            logical_block=index,
            old_sector=index,
            new_sector=100 + index,
            generation=2,
            state=RemapState.PENDING,
        )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(max_remaps=3))

    assert exc_info.value.reason is FailureReason.REMAP_LIMIT_EXCEEDED


def test_pending_recovery_block_cap_is_enforced():
    device = make_device()
    for block_id in range(4):
        device.pending_blocks[block_id] = PendingBlockRecovery(
            block_id=block_id,
            reason="checksum_failure",
            generation=2,
        )

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(max_pending_blocks=3))

    assert exc_info.value.reason is FailureReason.PENDING_BLOCK_LIMIT_EXCEEDED


def test_device_fleet_cap_is_enforced():
    fleet, _, _ = make_fleet_with_pair()
    fleet.add(make_device("integrity-third"))

    with pytest.raises(DeviceRejected) as exc_info:
        recover_fleet(fleet, "integrity-target", RecoveryLimits(max_devices=2))

    assert exc_info.value.reason is FailureReason.DEVICE_LIMIT_EXCEEDED


def test_cache_entry_cap_is_enforced():
    device = make_device(block_count=4)
    for block_id in range(4):
        populate_cache(device, block_id)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device, RecoveryLimits(max_cache_entries=3))

    assert exc_info.value.reason is FailureReason.CACHE_LIMIT_EXCEEDED


def test_invalid_limits_are_rejected_at_construction():
    with pytest.raises(ValueError):
        RecoveryLimits(max_journal_entries=0)
    with pytest.raises(ValueError):
        RecoveryLimits(deadline_seconds=0)


def test_result_reports_bounded_counters_and_stats():
    device = make_device()
    entries = [
        make_entry("entry-1", sequence=1, block_id=0),
        make_entry("entry-2", sequence=2, block_id=1),
        make_entry("entry-3", sequence=3, block_id=2),
    ]
    attach_journal(device, entries)

    result = recover_device(device, RecoveryLimits())

    assert result.entries_scanned == 3
    assert result.entries_applied == 3
    assert result.tags_verified == 8
    assert result.stats["entries_applied"] == 3
    assert result.stats["tags_verified"] == 8
    assert all(isinstance(value, int) for value in result.stats.values())
