"""Tests for the metadata backfill CLI's arguments and report."""

from src.adapters.inbound.cli.backfill_metadata import build_parser, print_report
from src.application.metadata_backfill import (
    BACKFILL_FIELDS,
    FailedPaper,
    FilledPaper,
    MetadataBackfillResult,
)

RESULT = MetadataBackfillResult(
    filled=(
        FilledPaper("1706.03762v7", BACKFILL_FIELDS, "1706.03762v7"),
        FilledPaper("2005.11401v3", ("abstract",), "2005.11401v4"),
    ),
    failed=(FailedPaper("0000.00000v1", "Paper not found: 0000.00000v1"),),
    complete=3,
)
CLEAN = MetadataBackfillResult(filled=(), failed=(), complete=4)


class TestParser:
    def test_defaults(self):
        args = build_parser().parse_args([])
        assert args.env_file == ".env"
        assert args.dry_run is False

    def test_env_file_and_dry_run(self):
        args = build_parser().parse_args(["--env-file", ".env.production", "--dry-run"])
        assert args.env_file == ".env.production"
        assert args.dry_run is True


class TestReport:
    def test_real_run(self, capsys):
        code = print_report(RESULT, dry_run=False)

        out, err = capsys.readouterr()
        assert "filled:     1706.03762v7  authors, abstract, url, pdf_url\n" in out
        assert "filled:     2005.11401v3  abstract  (from 2005.11401v4)\n" in out
        assert "Done: 2 filled, 1 failed, 3 already complete." in out
        assert "error:      0000.00000v1  Paper not found: 0000.00000v1" in err
        assert code == 1

    def test_dry_run_says_nothing_was_written(self, capsys):
        print_report(RESULT, dry_run=True)

        out, _ = capsys.readouterr()
        assert "would fill: 1706.03762v7  authors, abstract, url, pdf_url" in out
        assert "Dry run, nothing written: 2 would be filled, 1 failed, 3 already complete." in out

    def test_clean_run_exits_zero(self, capsys):
        assert print_report(CLEAN, dry_run=False) == 0
        out, err = capsys.readouterr()
        assert "Done: 0 filled, 0 failed, 4 already complete." in out
        assert err == ""
