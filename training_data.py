# %%
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
import re

import polars as pl
import typer
from tqdm import tqdm
from swissparlpy import SwissParlClient

FOLDER = Path("parlament_data")
START_YEAR = 2000
END_YEAR = 2026  # Exclusive: downloads 2000 through 2025 by default.
CLEAN_TRANSCRIPTS_FILE = "all_transcripts_de_cleaned.parquet"
MAX_TRANSCRIPT_CHARS = 29_000
SPEAKER_COLUMNS = [
    "PersonNumber",
    "SpeakerFirstName",
    "SpeakerLastName",
    "SpeakerFullName",
    "SpeakerFunction",
    "ParlGroupName",
    "ParlGroupAbbreviation",
    "DisplaySpeaker",
]
_TAG_RE = re.compile(r"<[^>]*>")
_EDITORIAL_MARKER_RE = re.compile(r"\[(?:PAGE\s+\d+|VS|GZ|NB|NAM)\]", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_TEST_PLACEHOLDER_PATTERN = (
    r"(?is)^\s*(?:"
    r"das\s+ist\s+der\s+ständerat|test6\s+retest|test|asdf|"
    r"test\s+vfbdcd\w*\s+test\s+composer|test\s+\d+.*verbalix.*|"
    r"(?:testabstimmung|testabsrimmung).*|vote\s+de\s+test.*|"
    r"das\s+ist\s+ein\s+test\s+kann\s+ich\s+jetzt\s+gehen|"
    r"das\s+ist\s+ein\s+text\s+für\s+den\s+ständerat.*test.*|"
    r"das\s+ist\s+ein\s+testturnus.*|das\s+ist\s+ein\s+funktionstest.*|"
    r"ich\s+sitze\s+hier\s+zuhause\s+und\s+bin\s+am\s+testen\s+des\s+readers|"
    r"guten\s+tag!.*test.*anwendung.*|"
    r"mit\s+diesem\s+test\s+wollen\s+wir\s+ausprobieren.*amtlichen\s+bulletin.*|"
    r"test\s+fum\s+test\s+verbalix.*"
    r")\s*$"
)


def clean_transcript_text(text: str | None) -> str | None:
    """Remove markup and editorial page markers while preserving transcript words."""
    if text is None:
        return None
    text = unescape(_TAG_RE.sub(" ", text))
    text = _EDITORIAL_MARKER_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def download_party_history(
    client: SwissParlClient,
    transcript_people: pl.DataFrame,
    language: str,
    start_year: int,
    end_year: int,
) -> pl.DataFrame:
    """Fetch relevant party history in memory for the supplied transcript speakers."""
    person_numbers = (
        transcript_people.select("PersonNumber")
        .filter(pl.col("PersonNumber").is_not_null())
        .unique()
        .get_column("PersonNumber")
        .to_list()
    )
    history = client.get_data("MemberPartyHistory", Language=language)
    rows = list(tqdm(history, desc="Party membership history", unit="row"))
    return pl.DataFrame(rows).filter(
        pl.col("PersonNumber").is_in(person_numbers)
        & (
            pl.col("DateLeaving").is_null()
            | (pl.col("DateLeaving") >= datetime(start_year, 1, 1, tzinfo=timezone.utc))
        )
        & (pl.col("DateJoining") < datetime(end_year, 1, 1, tzinfo=timezone.utc))
    )


def save_party_history(
    client: SwissParlClient,
    folder: Path,
    language: str = "DE",
    start_year: int = START_YEAR,
    end_year: int = 2026,
) -> Path:
    """Download and save party history for speakers in local raw transcript files."""
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / f"member_party_history_{start_year}_{end_year - 1}_{language.lower()}.parquet"
    transcript_files = sorted(folder.glob("transcripts_[0-9][0-9][0-9][0-9].parquet"))
    if transcript_files:
        transcript_people = (
            pl.scan_parquet(transcript_files)
            .select("PersonNumber")
            .filter(pl.col("PersonNumber").is_not_null())
            .unique()
            .collect()
        )
    elif (folder / "all_transcripts.parquet").exists():
        transcript_people = (
            pl.scan_parquet(folder / "all_transcripts.parquet")
            .select("PersonNumber")
            .filter(pl.col("PersonNumber").is_not_null())
            .unique()
            .collect()
        )
    else:
        raise FileNotFoundError(f"No raw transcript Parquet files found in {folder}")

    df = download_party_history(
        client, transcript_people, language, start_year, end_year
    )
    df.write_parquet(filename)
    typer.echo(f"Saved {df.height} matching party history records to {filename}")
    return filename


def save_businesses(
    client: SwissParlClient,
    folder: Path,
    language: str = "DE",
) -> Path:
    """Download business records, including their descriptions, as Parquet."""
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / f"businesses_{language.lower()}.parquet"
    businesses = client.get_data("Business", Language=language)
    typer.echo(f"Downloading {language} business records...")
    df = pl.DataFrame(list(businesses))
    df.write_parquet(filename)
    typer.echo(f"Saved {df.height} business records to {filename}")
    return filename


def download_transcripts_for_year(
    client: SwissParlClient, year: int
) -> pl.DataFrame:
    """Download one year's German transcript rows into memory without saving them."""
    date_from = datetime(year, 1, 1, tzinfo=timezone.utc)
    date_to = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    transcripts_data = client.get_data(
        "Transcript",
        Language="DE",
        Start__gte=date_from,
        Start__lt=date_to,
    )
    rows = list(tqdm(transcripts_data, desc=f"Transcripts {year}", unit="row"))
    return pl.DataFrame(rows)


def save_transcripts(
    client: SwissParlClient,
    folder: Path,
    year: int,
) -> Path:
    """Download one year's German transcripts and save them as Parquet."""
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / f"transcripts_{year}.parquet"
    df = download_transcripts_for_year(client, year)
    print(f"{df.height} rows loaded for {year}")
    df.write_parquet(filename)
    print(f"Data saved to {filename}")
    return filename


def load_raw_transcripts(folder: Path = FOLDER) -> pl.DataFrame:
    """Load yearly source files, falling back to the legacy combined file."""
    files = sorted(folder.glob("transcripts_[0-9][0-9][0-9][0-9].parquet"))
    if files:
        frames = [pl.read_parquet(file_path) for file_path in files]
        return pl.concat(frames, how="diagonal_relaxed")

    combined_file = folder / "all_transcripts.parquet"
    if combined_file.exists():
        return pl.read_parquet(combined_file)
    raise FileNotFoundError(f"No transcript Parquet files found in {folder}")


def prepare_transcripts(transcripts: pl.DataFrame, party_history: pl.DataFrame) -> pl.DataFrame:
    """Keep German transcript text and join the speaker's party active at speech time."""
    if "Language" in transcripts.columns:
        transcripts = transcripts.filter(pl.col("Language") == "DE")
    if "LanguageOfText" in transcripts.columns:
        transcripts = transcripts.filter(pl.col("LanguageOfText") == "DE")

    history = party_history.select(
        "PersonNumber",
        pl.col("PartyName").alias("MemberPartyName"),
        pl.col("PartyAbbreviation").alias("MemberPartyAbbreviation"),
        pl.col("DateJoining").alias("MemberPartyDateJoining"),
        pl.col("DateLeaving").alias("MemberPartyDateLeaving"),
    )
    indexed = transcripts.with_row_index("_TranscriptRow")
    joined = indexed.join(history, on="PersonNumber", how="left")

    party_is_current = (
        pl.col("MemberPartyDateJoining").is_not_null()
        & (pl.col("MemberPartyDateJoining") <= pl.col("Start"))
        & (
            pl.col("MemberPartyDateLeaving").is_null()
            | (pl.col("MemberPartyDateLeaving") >= pl.col("Start"))
        )
    ).fill_null(False)

    # A speaker can have multiple historic party rows. Select the latest row
    # whose membership interval includes this transcript's start time.
    prepared = (
        joined.with_columns(party_is_current.cast(pl.UInt8).alias("_PartyMatch"))
        .sort(
            ["_TranscriptRow", "_PartyMatch", "MemberPartyDateJoining"],
            nulls_last=True,
        )
        .unique(subset="_TranscriptRow", keep="last", maintain_order=True)
        .with_columns(
            pl.when(pl.col("_PartyMatch") == 1)
            .then(pl.col(column))
            .otherwise(None)
            .alias(column)
            for column in (
                "MemberPartyName",
                "MemberPartyAbbreviation",
                "MemberPartyDateJoining",
                "MemberPartyDateLeaving",
            )
        )
        .sort("_TranscriptRow")
        .drop(["_TranscriptRow", "_PartyMatch", *SPEAKER_COLUMNS], strict=False)
    )

    if "Text" in prepared.columns:
        prepared = prepared.with_columns(
            pl.col("Text").map_elements(clean_transcript_text, return_dtype=pl.String)
        ).filter(
            pl.col("Text").is_not_null()
            & (pl.col("Text").str.strip_chars() != "")
            & (pl.col("Text").str.len_chars() <= MAX_TRANSCRIPT_CHARS)
            & ~pl.col("Text").str.contains(_TEST_PLACEHOLDER_PATTERN)
        )
    return prepared


def process_transcripts(
    client: SwissParlClient,
    folder: Path = FOLDER,
    raw_transcripts: pl.DataFrame | None = None,
    party_history: pl.DataFrame | None = None,
) -> Path:
    """Create the cleaned German dataset, optionally from in-memory downloads."""
    raw = raw_transcripts if raw_transcripts is not None else load_raw_transcripts(folder)
    if "Start" not in raw.columns or raw.get_column("Start").null_count() == raw.height:
        raise ValueError("Transcript data needs a Start timestamp to match party history.")

    years = raw.select(
        pl.col("Start").dt.year().min().alias("first_year"),
        pl.col("Start").dt.year().max().alias("last_year"),
    ).row(0)
    first_year, last_year = years
    if party_history is None:
        history_file = folder / f"member_party_history_{first_year}_{last_year}_de.parquet"
        if not history_file.exists():
            save_party_history(client, folder, "DE", first_year, last_year + 1)
        party_history = pl.read_parquet(history_file)

    prepared = prepare_transcripts(raw, party_history)
    output_file = folder / CLEAN_TRANSCRIPTS_FILE
    prepared.write_parquet(output_file)
    typer.echo(
        f"Saved {prepared.height} cleaned German transcripts with party history to {output_file}"
    )
    return output_file


def load_transcripts(folder: Path = FOLDER) -> pl.DataFrame:
    """Load the cleaned training set when available, otherwise source transcripts."""
    cleaned_file = folder / CLEAN_TRANSCRIPTS_FILE
    if cleaned_file.exists():
        return pl.read_parquet(cleaned_file)
    return load_raw_transcripts(folder)


def read_transcript_samples(
    n: int = 5,
    folder: Path = FOLDER,
    file_path: Path | None = None,
) -> pl.DataFrame:
    """Read the first n samples from a Parquet file or the saved transcript collection."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if file_path is not None:
        if not file_path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {file_path}")
        return pl.read_parquet(file_path).head(n)
    return load_transcripts(folder).head(n)


def load_businesses(folder: Path = FOLDER, language: str = "DE") -> pl.DataFrame:
    """Load downloaded business records containing titles and descriptions."""
    filename = folder / f"businesses_{language.lower()}.parquet"
    if not filename.exists():
        raise FileNotFoundError(
            f"Business data not found at {filename}; run the businesses download command first."
        )
    return pl.read_parquet(filename)


app = typer.Typer(help="Download and inspect Swiss parliamentary transcripts and business descriptions.")


@app.command()
def download(
    start_year: int = typer.Option(START_YEAR, help="First year to download."),
    end_year: int = typer.Option(END_YEAR, help="Last year to download (exclusive)."),
    folder: Path = typer.Option(FOLDER, help="Directory for transcript Parquet files."),
) -> None:
    """Download yearly transcripts in memory and save only the cleaned combined dataset."""
    if end_year <= start_year:
        raise typer.BadParameter("end-year must be greater than start-year")

    folder.mkdir(parents=True, exist_ok=True)
    client = SwissParlClient(backend="odata")
    yearly_frames: list[pl.DataFrame] = []

    for year in tqdm(range(start_year, end_year), desc="Years", unit="year"):
        tqdm.write(f"Downloading German transcripts for {year}")
        year_frame = download_transcripts_for_year(client, year)
        typer.echo(f"{year_frame.height:,} rows received for {year}")
        if not year_frame.is_empty():
            yearly_frames.append(year_frame)

    if not yearly_frames:
        raise typer.BadParameter("No transcript rows were returned for the requested years.")

    raw_transcripts = pl.concat(yearly_frames, how="diagonal_relaxed")
    party_history = download_party_history(
        client,
        raw_transcripts.select("PersonNumber"),
        "DE",
        start_year,
        end_year,
    )
    process_transcripts(
        client,
        folder,
        raw_transcripts=raw_transcripts,
        party_history=party_history,
    )


@app.command()
def process(
    folder: Path = typer.Option(FOLDER, help="Directory containing downloaded transcript Parquet files."),
) -> None:
    """Build the cleaned German training dataset from already-downloaded files."""
    try:
        process_transcripts(SwissParlClient(backend="odata"), folder)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def party_history(
    language: str = typer.Option("DE", help="Party history language, e.g. DE, FR, IT."),
    folder: Path = typer.Option(FOLDER, help="Directory to save party history data."),
    start_year: int = typer.Option(START_YEAR, help="First transcript year (inclusive)."),
    end_year: int = typer.Option(2026, help="End year (exclusive)."),
) -> None:
    """Download party records for speakers overlapping the transcript date range."""
    if end_year <= start_year:
        raise typer.BadParameter("end-year must be greater than start-year")
    client = SwissParlClient(backend="odata")
    save_party_history(client, folder, language.upper(), start_year, end_year)


@app.command()
def businesses(
    language: str = typer.Option("DE", help="Business language, e.g. DE, FR, IT."),
    folder: Path = typer.Option(FOLDER, help="Directory for downloaded business data."),
    business_number: str | None = typer.Option(
        None, help="Optional business number, e.g. 99.3378, to download one record."
    ),
) -> None:
    """Download business records, including descriptions and motion text."""
    folder.mkdir(parents=True, exist_ok=True)
    client = SwissParlClient(backend="odata")

    if business_number:
        filename = folder / f"business_{business_number.replace('.', '-')}_{language.lower()}.parquet"
        rows = client.get_data(
            "Business",
            filter=f"BusinessShortNumber eq '{business_number}' and Language eq '{language.upper()}'",
        )
        df = pl.DataFrame(list(rows))
        if df.is_empty():
            raise typer.BadParameter(f"No business found for number {business_number} ({language.upper()})")
        df.write_parquet(filename)
        typer.echo(f"Saved business {business_number} to {filename}")
    else:
        save_businesses(client, folder, language.upper())


@app.command()
def samples(
    n: int = typer.Option(5, min=0, help="Number of samples to display."),
    folder: Path = typer.Option(FOLDER, help="Directory containing transcript Parquet files."),
    file_path: Path | None = typer.Option(
        None, "--file", "-f", help="Path to a Parquet file to read samples from."
    ),
    show_text: bool = typer.Option(True, "--show-text/--no-show-text", help="Include full transcript text."),
) -> None:
    """Read and print sample rows, including transcript text by default."""
    try:
        data = read_transcript_samples(n=n, folder=folder, file_path=file_path)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if show_text and "Text" in data.columns:
        for index, row in enumerate(data.iter_rows(named=True), start=1):
            typer.echo(f"\n--- Transcript sample {index} ---")
            typer.echo(f"Transcript ID: {row.get('ID')}")
            typer.echo(f"Date: {row.get('MeetingDate')}")
            typer.echo(f"Language: {row.get('Language')}")
            party = row.get("MemberPartyName")
            abbreviation = row.get("MemberPartyAbbreviation")
            joined = row.get("MemberPartyDateJoining")
            left = row.get("MemberPartyDateLeaving")
            if party:
                joined_text = joined.date().isoformat() if joined else "unknown"
                left_text = left.date().isoformat() if left else "present"
                typer.echo(
                    f"Member party history: {party} ({abbreviation or 'no abbreviation'}); "
                    f"{joined_text} to {left_text}"
                )
            else:
                typer.echo("Member party history: [not available]")
            typer.echo("\nTranscript text:\n")
            typer.echo(clean_transcript_text(row.get("Text")) or "[No transcript text available]")
    else:
        typer.echo(data.drop(SPEAKER_COLUMNS, strict=False))


if __name__ == "__main__":
    app()
