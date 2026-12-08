"""Split/reconstruct the exact source Parquet file for Git LFS storage.

After cloning and running git lfs pull:
    python data/dataset_storage.py join
No extra Python packages are needed. Existing files are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

BLOCK_BYTES = 8 * 1024 * 1024
PART_BYTES = 1024 ** 3


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b''):
            digest.update(block)
    return digest.hexdigest()


def split_dataset(source, folder, part_bytes=PART_BYTES):
    source, folder = Path(source), Path(folder)
    if not source.is_file():
        raise FileNotFoundError(source)
    if part_bytes < 1:
        raise ValueError('Part size must be positive.')
    folder.mkdir(parents=True, exist_ok=False)
    whole = hashlib.sha256()
    records = []
    total = 0
    with source.open('rb') as stream:
        while True:
            block = stream.read(min(BLOCK_BYTES, part_bytes))
            if not block:
                break
            name = f'part-{len(records) + 1:04d}.part'
            digest = hashlib.sha256()
            size = 0
            with (folder / name).open('xb') as output:
                while block:
                    output.write(block)
                    digest.update(block)
                    whole.update(block)
                    size += len(block)
                    total += len(block)
                    if size == part_bytes:
                        break
                    block = stream.read(min(BLOCK_BYTES, part_bytes - size))
            records.append({'file': name, 'bytes': size, 'sha256': digest.hexdigest()})
            print(f'Saved {name}: {size:,} bytes', flush=True)
    manifest = {'format': 'exact-file-parts-v1', 'original_file': source.name,
                'bytes': total, 'sha256': whole.hexdigest(), 'parts': records}
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Complete: {len(records)} parts; SHA256 {whole.hexdigest()}', flush=True)
    return manifest


def join_dataset(folder, destination):
    folder, destination = Path(folder), Path(destination)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format') != 'exact-file-parts-v1':
        raise ValueError('Unrecognized parts manifest.')
    if destination.exists():
        if destination.stat().st_size == manifest['bytes'] and file_hash(destination) == manifest['sha256']:
            print('Existing original file matches the manifest; nothing to rebuild.')
            return destination
        raise FileExistsError(f'Refusing to overwrite {destination}')
    for number, part in enumerate(manifest['parts'], 1):
        if part['file'] != f'part-{number:04d}.part' or not re.fullmatch(r'part-\d{4,}\.part', part['file']):
            raise ValueError('Unexpected part name or order.')
        path = folder / part['file']
        if not path.is_file() or path.stat().st_size != part['bytes']:
            raise ValueError(f'Missing or incomplete {path}. Run git lfs pull first.')
    temporary = destination.with_name(destination.name + '.partial')
    whole = hashlib.sha256()
    total = 0
    with temporary.open('xb') as output:
        for part in manifest['parts']:
            digest = hashlib.sha256()
            with (folder / part['file']).open('rb') as stream:
                for block in iter(lambda: stream.read(BLOCK_BYTES), b''):
                    digest.update(block)
                    whole.update(block)
                    total += len(block)
                    output.write(block)
            if digest.hexdigest() != part['sha256']:
                raise ValueError(f'Checksum failed: {part["file"]}. Incomplete output remains at {temporary}.')
            print('Verified', part['file'], flush=True)
    if total != manifest['bytes'] or whole.hexdigest() != manifest['sha256']:
        raise ValueError(f'Final checksum failed. Incomplete output remains at {temporary}.')
    # rename refuses to replace an existing destination on Windows; check explicitly elsewhere too.
    if destination.exists():
        raise FileExistsError(destination)
    temporary.rename(destination)
    print('Reconstructed:', destination, flush=True)
    return destination


def main():
    data = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('split', 'join'))
    parser.add_argument('--file', type=Path, default=data / 'dataset.parquet')
    parser.add_argument('--parts', type=Path, default=data / 'dataset.parquet.parts')
    args = parser.parse_args()
    if args.command == 'split':
        split_dataset(args.file, args.parts)
    else:
        join_dataset(args.parts, args.file)


if __name__ == '__main__':
    main()
