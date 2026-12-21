# XSTARS ↔ XLUMEN contract

What XSTARS promises to programs that use it (XLUMEN first) and what both
sides must compute the same way. Each promise has fixed test data both
repositories check, so a change on either side fails a test instead of
breaking the link silently.

| Promise | Spec | Checked by |
| --- | --- | --- |
| Data fingerprint (rule `xstars-fp-1`) | [data-fingerprint.md](data-fingerprint.md) | `xstars/contract/fingerprint_cases.json` |
| Fingerprint and provenance in figure files | [figure-metadata.md](figure-metadata.md) | `tests/test_contract.py` |
| Figure back to its workbook (`xstars verify`) | [verify.md](verify.md) | `tests/test_verify.py` |
| Public API `xstars.api` (stable in 1.x) | [public-api.md](public-api.md) | `xstars/contract/analysis_cases.json` |
| Data check (rule `xstars-check-1`) | [data-check.md](data-check.md) | `tests/data/integrity_cases.json` |
| Protocol file (`xstars-protocol` 1) | [protocol-file.md](protocol-file.md) | `tests/test_protocol_file.py` |
| Style file (internal draft, no promise) | [style-file-draft.md](style-file-draft.md) | `tests/test_style_file.py` |

## Checking

In XSTARS: `.venv/bin/pytest tests/test_contract.py`.

Against an installed XSTARS (what XLUMEN runs):

```bash
python -m xstars.contract            # prints "... contract 1: OK"
```

XLUMEN computes fingerprints with its own copy of the rule (it does not need
XSTARS installed for that). Its test passes its function to the shared cases:

```python
from xstars.contract import check_fingerprints
assert check_fingerprints(my_fingerprint) == []
```

or reads `xstars/contract/fingerprint_cases.json` directly: each case has the
table, the canonical text and the SHA-256.

## Changing a promise

1. Change the spec here first, in the same pull request as the code.
2. A different fingerprint rule gets a new id (`xstars-fp-2`); files keep
   saying which rule made them, and readers keep accepting the old one.
3. Regenerate the cases with `scripts/make_contract_cases.py` only for an
   intended change (new `ANALYSIS_VERSION`), and say so in the release notes.
4. Breaking `xstars.api` waits for 2.0. XLUMEN pins `xstars>=1.7,<2`.

`CONTRACT_VERSION` (in `xstars/contract/__init__.py`) counts changes to the
case files' format, not to the numbers in them.
