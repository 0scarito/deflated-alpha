# Releasing to PyPI

One-time setup (owner):

1. Create a PyPI account at https://pypi.org (enable 2FA).
2. PyPI → Your projects → *Publishing* → **Add a new pending publisher**:
   - PyPI project name: `deflated-alpha`
   - Owner: `0scarito` · Repository: `deflated-alpha`
   - Workflow name: `release.yml` · Environment: `pypi`
3. GitHub repo → Settings → Environments → create environment `pypi`
   (optionally add yourself as required reviewer).

Per release:

1. Bump `version` in `pyproject.toml` + add a `CHANGELOG.md` entry; push to main, CI green.
2. GitHub → Releases → *Draft a new release* → tag `v<version>` (e.g. `v0.2.0`) → publish.
3. The `release` workflow builds sdist+wheel and publishes via trusted publishing (OIDC — no tokens stored anywhere).
4. Verify: `pip install deflated-alpha==<version>` in a fresh venv.
