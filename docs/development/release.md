# Publishing LISAI

Release only after validating the installed wheel and completing the third-party
license/attribution review in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
Verify permission to distribute model archives separately.

1. Update `pyproject.toml` version and compatible host-plugin requirements.
2. Build in a clean checkout: `python -m build` and `python -m twine check dist/*`.
3. Install the wheel outside the checkout in a clean environment. Test `lisai
   doctor`, workspace creation, model download/inference and `lisai-app`.
   Validate the existing ImSwitch2 environment, CPU and real CUDA, Qt bindings,
   and the Restore plugin's saved workflows. Test experimental Training separately.
4. Configure PyPI Trusted Publishing for the `lisai` project (a pending publisher
   if it does not exist yet): GitHub owner `GuillaumeMinet`, repository
   `LISAI-resolft`, workflow `publish.yml`, environment `pypi`. Configure GitHub's
   `pypi` environment with required reviewer approval where available, and restrict
   deployment to release tags. No PyPI API token is needed.
5. Create and publish a GitHub release with tag `v<version>` (for example `v0.3.0`).
   The workflow builds wheel and sdist, checks metadata and publishes the same
   artifacts through Trusted Publishing after environment approval. Do not publish
   the release until the manual validation and licensing prerequisites are met.
6. Verify PyPI installation and then follow the
   [host-plugin release procedure](../../host_examples/imswitch2/README.md).

GitHub Actions builds distributions but does not replace real GPU/host testing.
No deployment or PyPI registration is performed by installing LISAI.
