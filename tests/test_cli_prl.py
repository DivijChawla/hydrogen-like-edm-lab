from hydrogen_edm.cli import build_parser


def test_prl_commands_registered_in_cli_parser():
    p = build_parser()
    command_args = {
        "dhf-benchmark": ["--output", "out.json"],
        "cpv-coeff-scan": ["--output", "out.csv"],
        "uq-report": ["--coeff-table", "x.csv"],
        "global-fit": ["--coeff-table", "c.csv", "--output", "out.json"],
        "literature-compare": ["--fit-summary", "fit.json", "--output", "cmp.json"],
        "sota-audit": ["--fit-summary", "fit.json", "--uq-summary", "uq.json", "--output", "audit.json"],
        "novelty-gate": ["--fit-summary", "f.json", "--uq-summary", "u.json", "--benchmark-summary", "b.json", "--output", "o.json"],
    }
    for cmd, args in command_args.items():
        ns = p.parse_args([cmd] + args)
        assert ns.command == cmd
        assert hasattr(ns, "func")
