import importlib
import sys

COMMANDS = {
    "donors": "llmcosolver.ssset.donor_cli",
    "blocks": "llmcosolver.ssset.block_cli",
    "width": "llmcosolver.ssset.width_cli",
    "data": "llmcosolver.ssset.data.training",
    "rules": "llmcosolver.ssset.data.rules",
    "sft": "llmcosolver.ssset.train.rules_sft",
    "rl": "llmcosolver.ssset.train.cli",
    "eval": "llmcosolver.ssset.eval.cli",
    "progress": "llmcosolver.ssset.eval.progress",
    "coverage": "llmcosolver.ssset.eval.coverage",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "Usage: gemma4-ssset {data,rules,sft,rl,eval,progress,coverage,width,blocks,donors} [options]\n"
            "Use COMMAND --help for its arguments."
        )
        return
    command = sys.argv.pop(1)
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command: {command}")
    importlib.import_module(COMMANDS[command]).main()


if __name__ == "__main__":
    main()
