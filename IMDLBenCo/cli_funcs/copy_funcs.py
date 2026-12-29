import shutil
from pathlib import Path
from typing import Iterable, Iterator

from colorama import Fore, Style


def copy_file(source: Path, destination: Path):
    """
    Copy a single file with path, with checking and asking about the existence. 
    """
    if not source.is_file():
        print(f"Error: {source} is not a file.")
        return

    if destination.exists():
        print(f"Warning: {destination.name} already exists in {destination.parent}.")
        user_input = input(f"Do you want to overwrite {destination.name}? (y/n): ").strip().lower()
        if user_input != 'y':
            print(f"Skipping {destination.name}.")
            return

    shutil.copy(source, destination)
    print(f"Copied {source.name} to {destination}.")


def files_to_write(paths: Iterable[Path]) -> Iterator[Path]:
    """Apply the overwrite choice to existing files within one batch."""
    choice = None
    for path in paths:
        if path.exists():
            if choice not in ('all', 'none'):
                print(f'  {Fore.YELLOW}Warning: {path.name} already exists in {path.parent}.{Style.RESET_ALL}')
                choice = input(f'  Do you want to overwrite {path.name}? (y/n/all/none): ').strip().lower()
            if choice not in ('y', 'all'):
                print(f'  Skipping {path.name}.\n')
                continue
        yield path


def copy_files(source: Path, destination):
    """Copy files directly under source, skipping the package initializer."""
    targets = (Path(destination) / f.name for f in source.iterdir()
               if f.is_file() and f.name != "__init__.py")
    for path in files_to_write(targets):
        shutil.copy(source / path.name, path)
        print(f'  Copied {path.name} to {destination}.\n')
