"""Journal structural validation, ordered replay and exactly-once behavior."""

import pytest

from dm_integrity_recovery import (
    DeviceRejected,
    FailureReason,
    JournalHeader,
    Journal,
    recover_device,
)
from tests.factories import (
    attach_journal,
    make_device,
    make_entry,
    make_journal,
    make_section,
)


def test_valid_journal_entry_applies_data_and_durable_tag():
    device = make_device()
    entry = make_entry("entry-1", sequence=1, block_id=1, payload=b"atomic-write")
    attach_journal(device, [entry])

    result = recover_device(device)

    assert result.status.value == "recovered"
    assert result.entries_scanned == 1
    assert result.entries_applied == 1
    assert result.io_restored is True
    assert device.read_block(1) == b"atomic-write"
    tag = device.tags[1]
    ownership = device.ownership[1]
    assert tag.generation == 1
    assert tag.sequence == 1
    assert ownership.latest_sequence == 1
    assert ownership.tag_generation == 1


def test_later_sequence_wins_for_same_logical_block():
    device = make_device()
    entries = [
        make_entry("old-write", sequence=1, block_id=0, payload=b"old"),
        make_entry("new-write", sequence=2, block_id=0, payload=b"new"),
    ]
    attach_journal(device, entries)

    result = recover_device(device)

    assert result.entries_applied == 2
    assert device.read_block(0) == b"new"
    assert device.ownership[0].latest_sequence == 2


def test_repeated_replay_is_idempotent_without_changing_data():
    device = make_device()
    entry = make_entry("entry-1", sequence=7, block_id=3, payload=b"stable")
    attach_journal(device, [entry])

    first = recover_device(device)
    first_data = device.read_block(3)
    second = recover_device(device)
    second_data = device.read_block(3)

    assert first.entries_applied == 1
    assert second.entries_applied == 0
    assert second.entries_skipped_idempotent == 1
    assert first_data == second_data == b"stable"
    assert device.journal.applied_entry_ids == {"entry-1"}


def test_replay_after_restart_remains_idempotent():
    device = make_device()
    attach_journal(device, [make_entry("entry-1", sequence=1, block_id=2, payload=b"durable")])
    recover_device(device)
    device.restart()

    result = recover_device(device)

    assert result.entries_applied == 0
    assert result.entries_skipped_idempotent == 1
    assert device.read_block(2) == b"durable"


def test_duplicate_entry_copy_is_applied_once():
    device = make_device()
    entry = make_entry("duplicate-entry", sequence=1, block_id=0, payload=b"duplicate")
    first_section = make_section(0, [entry], commit_id=1)
    second_section = make_section(1, [entry], commit_id=1)
    header = JournalHeader(
        head_sequence=1,
        tail_sequence=1,
        entry_count=2,
        section_count=2,
    )
    device.journal = Journal(header=header, sections=[first_section, second_section])

    result = recover_device(device)

    assert result.entries_scanned == 2
    assert result.entries_applied == 1
    assert result.entries_skipped_idempotent == 1
    assert device.read_block(0) == b"duplicate"


def test_partial_commit_section_is_skipped_but_valid_section_replays():
    device = make_device()
    good = make_entry("good-entry", sequence=1, block_id=0, payload=b"good")
    torn = make_entry("torn-entry", sequence=2, block_id=1, payload=b"torn")
    good_section = make_section(0, [good], commit_id=1)
    torn_section = make_section(
        1,
        [torn],
        commit_id=2,
        sector_commit_ids=[2, 2, 2, 2, 2, 2, 2, 1],
    )
    header = JournalHeader(
        head_sequence=1,
        tail_sequence=2,
        entry_count=2,
        section_count=2,
        commit_id=1,
    )
    device.journal = Journal(header=header, sections=[good_section, torn_section])

    result = recover_device(device)

    assert result.partial_sections_skipped == 1
    assert result.entries_applied == 1
    assert device.read_block(0) == b"good"
    assert device.read_block(1) == b"initial-data-integrity0-1"


def test_header_entry_count_inconsistency_is_explicit_rejection():
    device = make_device()
    attach_journal(device, [make_entry("entry-1", sequence=1, block_id=0)])
    device.journal.header.entry_count = 2
    original_payload = bytes(device.sectors[0].payload)

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.HEADER_DATA_INCONSISTENT
    assert device.state.value == "rejected"
    assert device.io_enabled is False
    assert device.sectors[0].payload == original_payload
    assert device.journal.quarantined is True


def test_invalid_entry_mac_rejects_without_application():
    device = make_device()
    entry = make_entry("tampered-entry", sequence=1, block_id=0, payload=b"original")
    entry.payload = b"tampered"
    attach_journal(device, [entry])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.JOURNAL_ENTRY_INVALID
    assert device.sectors[0].payload == b"initial-data-integrity0-0"


def test_entry_commit_id_mismatch_is_rejected():
    device = make_device()
    entry = make_entry("entry-1", sequence=1, block_id=0, commit_id=7)
    section = make_section(0, [entry], commit_id=1)
    header = JournalHeader(
        head_sequence=1,
        tail_sequence=1,
        entry_count=1,
        section_count=1,
        commit_id=1,
    )
    device.journal = Journal(header=header, sections=[section])

    with pytest.raises(DeviceRejected) as exc_info:
        recover_device(device)

    assert exc_info.value.reason is FailureReason.JOURNAL_COMMIT_MISMATCH


def test_journal_without_entries_recovers_device():
    device = make_device()
    device.journal = make_journal([])

    result = recover_device(device)

    assert result.entries_scanned == 0
    assert result.tags_verified == 8
    assert device.state.value == "online"
