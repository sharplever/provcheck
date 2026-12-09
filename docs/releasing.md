# Releasing

A release is built and verified by the maintainer, and uploaded with twine. Continuous
integration builds and tests the project but never publishes it, and holds no upload
credentials.

Before an upload the maintainer builds the source distribution and the wheel, checks them,
and runs the full test suite and the repository's gate. Release notes are assembled from the
fragments in `changes/` into `CHANGELOG.md`. See `CONTRIBUTING.md` in the repository.
