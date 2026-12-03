"""Randomly sample complete games without replacement from a Parquet dataset.

Run: python create_dataset.py --num-points 10000 --seed 42
Requires pyarrow. All columns are preserved for use with train.py.
"""

import argparse
from bisect import bisect_left
from pathlib import Path
import random


# -- settings: change these here, or use command-line overrides --
ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / 'data' / 'dataset.parquet'
OUTPUT_PATH = ROOT / 'data' / 'sample.parquet'
NUM_POINTS = 10000       # one data point = one complete game
SEED = 42
BATCH_SIZE = 256         # bounds the number of source games read at once


def select_indices(total_rows, num_points, seed):
    """Uniformly choose distinct row indices; sort for efficient disk reading."""
    if not 1 <= num_points <= total_rows:
        raise ValueError(f'num_points must be between 1 and {total_rows:,}.')
    return sorted(random.Random(seed).sample(range(total_rows), num_points))


def create_dataset(input_path, output_path, num_points=NUM_POINTS, seed=SEED):
    """Save a uniform random subset, keeping selected games in source order.

    Selection uses O(num_points) memory. Read only row groups containing selected
    games, in small batches, rather than loading the full source dataset.
    Existing output files are never overwritten.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Input and output must be different files.')
    if output_path.exists():
        raise FileExistsError(f'Output already exists: {output_path}. Choose another --output.')

    with pq.ParquetFile(input_path) as source:
        selected = select_indices(source.metadata.num_rows, num_points, seed)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        offset = 0

        # Exclusive creation also prevents accidental overwrite between checks.
        with output_path.open('xb') as output:
            try:
                with pq.ParquetWriter(output, source.schema_arrow, compression='snappy') as writer:
                    for group in range(source.num_row_groups):
                        group_end = offset + source.metadata.row_group(group).num_rows
                        first = bisect_left(selected, offset)
                        last = bisect_left(selected, group_end)
                        if first != last:
                            batch_start = offset
                            for batch in source.iter_batches(batch_size=BATCH_SIZE, row_groups=[group]):
                                batch_end = batch_start + batch.num_rows
                                end = bisect_left(selected, batch_end, first, last)
                                if first < end:
                                    indices = [row - batch_start for row in selected[first:end]]
                                    table = pa.Table.from_batches([batch]).take(pa.array(indices, type=pa.int64()))
                                    writer.write_table(table)
                                    written += len(indices)
                                    first = end
                                batch_start = batch_end
                                if first == last:
                                    break
                        offset = group_end
                if written != num_points:
                    raise RuntimeError(f'Expected {num_points} games, wrote {written}.')
            except BaseException:
                output.close()
                output_path.unlink()  # remove only this run's incomplete output
                raise

    print(f'Saved {written:,} randomly selected games to {output_path} (seed={seed}).')
    return written


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be a positive integer.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT_PATH)
    parser.add_argument('--output', type=Path, default=OUTPUT_PATH)
    parser.add_argument('--num-points', type=positive_int, default=NUM_POINTS)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    try:
        create_dataset(args.input, args.output, args.num_points, args.seed)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
