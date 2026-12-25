# Phase 1 security checks

The staged text secret check uses detect-secrets through pre-commit.
Run `python -m pre_commit install` after cloning and keep the virtual
environment active for Git commits.

Run `python -m pip_audit` in the environment to check installed direct and
transitive packages against Python package advisories.

## Dependency audit

Ran on 2026-12-25 with Python 3.13.18 on Apple Silicon macOS using
`python -m pip_audit --cache-dir /private/tmp/intentclean-audit-cache --progress-spinner off`.
Both runs exited 1. The first run reported the same pytest advisory twice.

```text
Found 3 known vulnerabilities in 2 packages
Name   Version ID              Fix Versions
------ ------- --------------- ------------
pillow 13.0.0  CVE-2026-137940
pytest 9.0.2   PYSEC-2026-1845 9.0.3
pytest 9.0.2   PYSEC-2026-1845 9.0.3
```

After updating pytest to 9.0.3, the audit returned:

```text
Found 1 known vulnerability in 1 package
Name   Version ID              Fix Versions
------ ------- --------------- ------------
pillow 13.0.0  CVE-2026-137940
```

Streamlit resolves Pillow transitively. The advisory lists no patched release.
Keep this finding open and rerun the audit before adding upload or image
processing features. [Pillow advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
