import argparse

from src.offline_demo import run_demo

def main():
    print("Running offline demo!")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="src/output")
    args = parser.parse_args()
    run_demo(args.output_dir)


if __name__ == "__main__":
    main()
