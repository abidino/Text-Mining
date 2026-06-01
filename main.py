"""
Text Mining Pipeline — Entry Point

Usage:
    uv run python main.py              # Run all stages
    uv run python main.py parsing      # Run only parsing
    uv run python main.py ner          # Run only NER
    uv run python main.py filter       # Run only quality filter
    uv run python main.py topics       # Run only topic modeling
    uv run python main.py qa           # Run only QA generation
"""

import sys

from src.pipeline import Pipeline


def main():
    pipeline = Pipeline()

    availableStages = {
        "parsing": pipeline.runParsing,
        "ner": pipeline.runNerEnrichment,
        "filter": pipeline.runQualityFilter,
        "topics": pipeline.runTopicModeling,
        "qa": pipeline.runQaGeneration,
    }

    if len(sys.argv) > 1:
        stageName = sys.argv[1]
        if stageName not in availableStages:
            print(f"Unknown stage: {stageName}")
            print(f"Available: {', '.join(availableStages.keys())}")
            sys.exit(1)
        availableStages[stageName]()
    else:
        pipeline.runAll()


if __name__ == "__main__":
    main()
