"""Run the QPWSP workflows or reproduce the fixed-layout CY-DMA example."""
import sys


def main():
    if sys.argv[1:2] == ["reproduce-cy-dma"]:
        from src.experiments.cydma_case import reproduce_cli
        reproduce_cli(sys.argv[2:])
    else:
        from src.experiments.cli import main as run_workflow
        run_workflow()


if __name__ == "__main__":
    main()
