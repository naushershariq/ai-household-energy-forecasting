"""Download and load the UCI household electricity dataset."""

from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_FILENAME = "household_power_consumption.txt"
MEASUREMENT_COLUMNS = (
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
)


def download_dataset(destination: Path) -> Path:
    """Download the archive and extract only the expected text file."""
    destination = Path(destination)
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as archive_file:
        with urlopen(DATA_URL, timeout=120) as response:
            shutil.copyfileobj(response, archive_file)
        archive_file.seek(0)
        with ZipFile(archive_file) as archive:
            matches = [name for name in archive.namelist() if Path(name).name == RAW_FILENAME]
            if len(matches) != 1:
                raise ValueError(f"Expected one {RAW_FILENAME} in the UCI archive.")
            # Replace only after a successful extraction, so interrupted downloads are not reused.
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
            try:
                with archive.open(matches[0]) as source, temporary_path.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)
    return destination


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the semicolon-delimited source, recognizing '?' as missing."""
    frame = pd.read_csv(path, sep=";", na_values=["?"])
    required = {"Date", "Time", *MEASUREMENT_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    return frame
