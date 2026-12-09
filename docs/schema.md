# schema

`provcheck schema [--schema-version V]` prints the bundled JSON Schema of the result envelope,
the format of the `--json` files written by `check`, `probe`, `select`, `report` and `watch`.
It works offline.

Two versions are bundled and frozen: 1.0.0 and 1.1.0. The default is the current one,
1.1.0, which adds the `probe` and `watch` result kinds. `--schema-version 1.0.0` prints the
earlier one, kept for result files written by pre-release builds.

Readers accept 1.0.0 and 1.1.0 files and ignore fields a later 1.x writer adds. A result
judged by an earlier rule version (`run.thresholds.rules_version`) is read and then refused:
run `check` again on the logs. See [Input formats](input-formats.md#saved-results).

The schema files are in the repository as
[`src/provcheck/schemas/envelope-1.1.0.json`](https://github.com/sharplever/provcheck/blob/main/src/provcheck/schemas/envelope-1.1.0.json) and
[`envelope-1.0.0.json`](https://github.com/sharplever/provcheck/blob/main/src/provcheck/schemas/envelope-1.0.0.json).
The exit code of a command is not part of the file; the codes are listed in
[check](check.md#exit-codes). A `--json` result file is private: it may contain account-linkable identifiers (call ids, for example). The public report from `report --public` is the exception.
