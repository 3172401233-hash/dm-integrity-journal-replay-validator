# dm-integrity Journal Replay Validator

A deterministic, dependency-free Python validator for the safety invariants
of `dm-integrity` journal replay, online resize generations, bad-block remapping,
tag verification and block-cache behavior. It models the crash interleavings
from the task as in-memory devices and proves that recovery either restores a
unique consistent I/O state or explicitly rejects the device.

The package is a reference validator and executable regression suite; it does
not require a real block device, kernel module, root privileges or network
access.

## Guarantees

- **One valid state per logical block.** Each block has exactly one committed
  ownership record containing its journal generation, tag generation and
  physical mapping generation. Duplicate physical sectors and conflicting
  allocation owners are rejected.
- **Resize fencing.** Entries from a retired geometry epoch cannot address
  blocks outside that epoch; stale journal/tag/mapping generations cannot
  overwrite data written after online growth or remapping.
- **Atomic journal replay.** Journal headers, section commit ids, entry MACs
  and tag checksums are validated before application. Partial sections are
  skipped only when their commit ids are inconsistent; header/data sequence or
  count inconsistency fails closed.
- **Fail-closed integrity reads.** Every read verifies the durable sector and
  tag before returning data. A cache hit never supplies payload after a
  checksum, tag-generation, partial-tag or mapping failure; the stale cache
  entry is invalidated and `IntegrityChecksumError` is raised.
- **Transactional remap recovery.** Pending remaps to sectors owned by the
  filesystem or another block are rejected and compensated. A safe remap uses
  a verified source or an authoritative newer journal entry, allocates one
  unique target, moves ownership and tag atomically in the recovery draft,
  then commits.
- **All-or-nothing recovery.** Replay runs on a deep draft. A failure discards
  uncommitted replay mutations; failure cleanup rolls back interrupted remaps,
  clears pending recovery blocks and cache aliases, and quarantines the journal.
  The target device is marked `REJECTED` with I/O disabled.
- **Idempotent repeated replay.** Applied entry ids and per-block sequence
  fences make a second recovery after success or simulated restart skip the
  same entries without changing payloads or tags.
- **Five-second bound and hard caps.** `RecoveryLimits` enforces the 5-second
  deadline with an injectable clock and caps journal entries/sections, tags,
  remaps, pending blocks, cache entries and fleet devices.
- **Fleet isolation.** `recover_fleet(...)` only mutates the selected device.
  Peer devices continue verified reads and writes during and after a rejected
  target recovery.

## Layout

- `dm_integrity_recovery/model.py` — device, geometry epochs, sectors, tags,
  journal headers/sections/entries, allocations, ownership, remaps, pending
  blocks and cache.
- `dm_integrity_recovery/replay.py` — deadline/cap enforcement, structural
  journal validation, allocation graph checks, remap completion/compensation,
  generation-fenced replay, post-recovery verification and fleet entrypoint.
- `tests/factories.py` — deterministic builders for healthy devices, resized
  filesystems, journal copies, torn tags, cache aliases and conflicting
  remaps.
- `tests/` — 91 tests mapping one-to-one to the recovery requirements,
  including the full end-to-end incident and recoverable incident scenarios.

## API

```python
from dm_integrity_recovery import RecoveryLimits, recover_device, recover_fleet

result = recover_device(device, RecoveryLimits(deadline_seconds=5.0))
# result.status == RecoveryStatus.RECOVERED
# result.entries_applied, result.remaps_committed, result.tags_verified

result = recover_fleet(fleet, "dm-integrity-0", RecoveryLimits())
```

Unsafe images raise `DeviceRejected` with a stable `FailureReason`; direct
failed integrity verification raises `IntegrityChecksumError`. A rejected
device has `state == DeviceState.REJECTED` and `io_enabled is False`.

## Running Tests

```bash
python3 -m venv .venv
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

The repository also includes `pytest.ini` with `pythonpath = .`. For coverage:

```bash
.venv/bin/pip install coverage
.venv/bin/python -m coverage run --source=dm_integrity_recovery -m pytest
.venv/bin/python -m coverage report -m
```

The current suite contains 91 tests and reports 100% statement coverage for
`dm_integrity_recovery`.

## Requirement Map

- Journal replay, commit ids, MAC/tag validation and idempotency:
  `tests/test_journal_replay.py`.
- Online resize and generation/epoch fencing:
  `tests/test_generation_resize.py`.
- Bad-block remapping and filesystem-sector double allocation:
  `tests/test_remap_allocation.py`.
- Checksum/tag failures and cache masking:
  `tests/test_tag_cache.py`.
- Five-second deadline and all resource caps:
  `tests/test_recovery_budget.py`.
- Unaffected devices continuing I/O:
  `tests/test_device_isolation.py`.
- Malformed metadata and defensive compensation paths:
  `tests/test_defensive_paths.py`.
- Combined resize/journal/remap/tag/cache incident:
  `tests/test_end_to_end_incident.py`.
