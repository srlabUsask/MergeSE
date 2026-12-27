<!--
Thanks for the contribution. The CI pipeline will run:
  * ruff and mypy
  * Node tests of the page (tests/frontend) and a syntax check of frontend/js
  * presets.json schema sanity (no fs paths)
  * pytest on Python 3.10 to 3.14 with coverage >= 90%
  * end-to-end tests with a real server and a real browser (tests/e2e)
  * wheel install smoke (if you touched a file that goes into the package)
  * docker build + boot (if you touched the Dockerfile, deploy or a file that goes into the image)
  * pip-audit + secret tripwire

A green CI is required before merge; see .github/workflows/*.yml.
-->

### Summary

<!-- One paragraph: what changed and why. Link the audit ID / issue number if any. -->

### Risk + rollback

<!-- Is this user-facing on mergese.usask.ca? What does `git revert` look like if something regresses in prod? -->

### Testing

- [ ] `pytest` passes locally
- [ ] If touching the server: smoke-tested with `python server/app.py` and a `curl` against the changed endpoint
- [ ] If touching the UI: hard-refreshed the browser and clicked through
- [ ] If touching presets/data: verified the preset validator in `.github/workflows/ci.yml` still passes

### Deploy note (fill if operators have to do more than the steps under "Update" in docs/DEPLOY.md)

<!-- e.g. new env var, pip install of a new dep, rsync of new checkpoints -->
