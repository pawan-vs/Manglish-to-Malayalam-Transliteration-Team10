import csv
import json
import re
import shutil
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data/raw/aksharantar_malayalam"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"
FIELDS = ["unique_identifier", "native word", "english word", "source", "score"]
REQUIRED = FIELDS[:3]
ALIASES = {"english_roman": "english word", "malayalam_native": "native word"}


def _positive_integer(value, name):
    """Raise ValueError unless value is a positive integer (not a boolean)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (at least 1).")


def _input_path(file_name):
    """Resolve an explicit path or an original Aksharantar dataset filename."""
    path = Path(file_name)
    return DATA_DIR / path if path.parent == Path('.') and not path.exists() else path


def _normalize(row):
    """Map the specification's aliases to the actual dataset column names."""
    return {ALIASES.get(key, key): value for key, value in row.items()}


def _read_rows(file_name):
    """Yield (source line, record, parse error) from CSV or JSON Lines.

    Blank lines and the CSV header are not records. A bad CSV header raises
    ValueError. A CSV quoting error may consume more than one physical line.
    """
    path = _input_path(file_name)
    with open(path, encoding="utf-8-sig", newline="") as file:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(file, strict=True)
            try:
                headers = [ALIASES.get(name, name) for name in (reader.fieldnames or [])]
            except csv.Error as exc:
                raise ValueError(f"Invalid CSV header: {exc}") from exc
            if not {"english word", "native word"}.issubset(headers):
                raise ValueError("CSV header must contain both word columns.")
            if len(headers) != len(set(headers)):
                raise ValueError("CSV header contains duplicate column names.")
            while True:
                line = reader.reader.line_num + 1
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    yield reader.reader.line_num or line, {}, f"Malformed CSV: {exc}"
                    continue
                if None in row or any(value is None for value in row.values()):
                    yield reader.line_num, {}, "Malformed CSV: incorrect field count"
                    continue
                row = _normalize(row)
                if "unique_identifier" not in headers:
                    row["unique_identifier"] = f"line_{reader.line_num}"
                yield reader.line_num, row, None
        elif path.suffix.lower() in (".json", ".jsonl"):
            for line, text in enumerate(file, 1):
                if not text.strip():
                    continue
                try:
                    row = json.loads(text)
                    if not isinstance(row, dict):
                        raise ValueError("JSON record must be an object")
                    yield line, _normalize(row), None
                except ValueError as exc:
                    yield line, {}, f"Malformed JSON: {exc}"
        else:
            raise ValueError("Use a CSV or JSON Lines (.json/.jsonl) file.")


def load_dataset_in_chunks(file_name, chunk_size=50000):
    """Yield DataFrame batches; print and skip parsing errors for exploration.

    Args: file_name: raw path; chunk_size: positive number of records per batch.
    Returns: iterator of DataFrames. Raises: ValueError for invalid input.
    """
    _positive_integer(chunk_size, "Chunk size")
    records, errors, total = [], 0, 0
    for line, row, error in _read_rows(file_name):
        total += 1
        if error:
            errors += 1
            print(f"Line {line}: {error}")
            continue
        records.append(row)
        if len(records) == chunk_size:
            yield pd.DataFrame(records)
            records = []
    if records:
        yield pd.DataFrame(records)
    print(f"Total records read: {total}\nMalformed records: {errors}")


def load_dataset(file_name):
    """Return all parsed rows as a DataFrame; use only for small datasets."""
    chunks = list(load_dataset_in_chunks(file_name))
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=FIELDS)


def get_rejection_reasons(row):
    """Return missing-field, script, punctuation and whitespace diagnostics.

    Args: row: dictionary or Pandas Series. Returns: list of reason strings.
    Surrounding whitespace alone is repairable; internal whitespace is not.
    """
    reasons = []
    for field in REQUIRED:
        value = row.get(field)
        if not isinstance(value, str):
            missing = pd.api.types.is_scalar(value) and pd.isna(value)
            reasons.append(f"Missing or empty {field}" if missing else f"Invalid type for {field}")
        elif not value.strip():
            reasons.append(f"Missing or empty {field}")
        elif field != "unique_identifier":
            word = value.strip()
            script = "Manglish" if field == "english word" else "Malayalam"
            if value != word:
                reasons.append(f"Whitespace anomaly in {script} word")
            if any(char.isspace() for char in word):
                reasons.append(f"Internal whitespace in {script} word")
            if field == "english word" and not re.fullmatch(r"[a-zA-Z]+", word):
                if any(unicodedata.category(char).startswith("P") for char in word):
                    reasons.append("Punctuation anomaly in Manglish word")
                else:
                    reasons.append("Invalid Manglish characters")
            if field == "native word" and not all(
                "\u0D00" <= char <= "\u0D7F" and unicodedata.category(char) != "Cn"
                for char in word
            ):
                reasons.append("Invalid Malayalam characters")
    return reasons


def _is_invalid(reasons):
    """Return True if at least one issue cannot be repaired by stripping."""
    return any(not reason.startswith("Whitespace anomaly") for reason in reasons)


def _clean_row(row):
    """Return the five canonical fields with surrounding whitespace removed."""
    clean = {field: row.get(field) for field in FIELDS}
    for field in REQUIRED:
        clean[field] = clean[field].strip()
    return clean


def clean_dataset(df):
    """Return cleaned batch, invalid count, duplicate count and audit details.

    Args: df: input DataFrame. Returns: four-item tuple; keeps first valid ID.
    """
    clean, audit, seen = [], [], set()
    invalid = duplicates = 0
    for row in df.to_dict("records"):
        reasons = get_rejection_reasons(row)
        if _is_invalid(reasons):
            invalid += 1
        else:
            row = _clean_row(row)
            if row["unique_identifier"] in seen:
                duplicates += 1
                reasons.append("Duplicate unique_identifier")
            else:
                seen.add(row["unique_identifier"])
                clean.append(row)
        if reasons:
            audit.append({"unique_identifier": row.get("unique_identifier"), "reasons": reasons})
    return pd.DataFrame(clean, columns=FIELDS), invalid, duplicates, audit


def validate_dataset(df):
    """Return script-valid rows and rejected count; do not remove duplicates."""
    clean, invalid = [], 0
    for row in df.to_dict("records"):
        if _is_invalid(get_rejection_reasons(row)):
            invalid += 1
        else:
            clean.append(_clean_row(row))
    return pd.DataFrame(clean, columns=FIELDS), invalid


def save_clean_dataset(df, file_name):
    """Save a DataFrame as UTF-8 CSV; bare names use the processed directory."""
    path = OUTPUT_DIR / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Cleaned dataset saved to: {path}")


def write_audit_log(total_records, clean_records, invalid_records, duplicate_records,
                    audit_details_file=None, output_dir=None, malformed_records=0):
    """Write counts followed by streamed audit details; return log path.

    Invalid records include malformed records; duplicates are counted separately.
    Args: counts, optional UTF-8 details path, output directory and malformed count.
    Returns: Path. Raises: OSError if writing fails.
    """
    directory = OUTPUT_DIR if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "transliteration_audit.log"
    with open(path, "w", encoding="utf-8") as log:
        log.write("TRANSLITERATION DATASET AUDIT REPORT\n" + "=" * 40 + "\n")
        log.write(f"Timestamp: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        log.write(f"Total records processed: {total_records}\n")
        log.write(f"Valid records retained: {clean_records}\n")
        log.write(f"Invalid records removed: {invalid_records}\n")
        log.write(f"Malformed records (included in invalid): {malformed_records}\n")
        log.write(f"Duplicate records removed: {duplicate_records}\n")
        log.write(f"Total records rejected: {invalid_records + duplicate_records}\n")
        if audit_details_file is not None:
            log.write("\nRECORD DETAILS\n" + "=" * 40 + "\n")
            with open(audit_details_file, encoding="utf-8") as details:
                shutil.copyfileobj(details, log)
    return path


def process_dataset_in_chunks(file_name, chunk_size=50000, output_dir=None):
    """Stream raw records, export clean CSV and audit log; return count dictionary.

    Args: file_name: raw path; chunk_size: progress interval; output_dir: destination.
    Returns: dict of counts and output paths. Raises: ValueError or OSError.
    Only the set of accepted IDs grows with the dataset; rows are not accumulated.
    """
    _positive_integer(chunk_size, "Chunk size")
    directory = OUTPUT_DIR if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "clean_aksharantar_ml.csv"
    audit = directory / "transliteration_audit.log"
    if _input_path(file_name).resolve() in (output.resolve(), audit.resolve()):
        raise ValueError("Input and output paths must differ.")
    total = clean = invalid = duplicates = malformed = 0
    seen = set()
    # Stage both output files before replacing any previous results.
    with TemporaryDirectory(dir=directory) as temporary:
        work = Path(temporary)
        details_path = work / "details.log"
        with open(work / output.name, "w", encoding="utf-8-sig", newline="") as csv_file, \
                open(details_path, "w", encoding="utf-8") as details:
            writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
            writer.writeheader()
            for line, row, error in _read_rows(file_name):
                total += 1
                reasons = [error] if error else get_rejection_reasons(row)
                if error or _is_invalid(reasons):
                    invalid += 1
                    malformed += int(error is not None)
                    status = "REJECTED"
                else:
                    row = _clean_row(row)
                    identifier = row["unique_identifier"]
                    if identifier in seen:
                        duplicates += 1
                        reasons.append("Duplicate unique_identifier")
                        status = "REJECTED"
                    else:
                        seen.add(identifier)
                        writer.writerow(row)
                        clean += 1
                        status = "WARNING"
                if reasons:
                    details.write(f"{status} | Line {line} | Record ID: {row.get('unique_identifier')!r}\n")
                    details.write(f"Issues: {'; '.join(reasons)}\n")
                if total % chunk_size == 0:
                    print(f"Processed {total} records so far...")
        assert total == clean + invalid + duplicates
        write_audit_log(total, clean, invalid, duplicates, details_path, work, malformed)
        (work / output.name).replace(output)
        (work / audit.name).replace(audit)
    print(f"Total records: {total}\nClean records: {clean}\nInvalid records: {invalid}\nDuplicates: {duplicates}")
    return {"total_records": total, "clean_records": clean, "invalid_records": invalid,
            "duplicate_records": duplicates, "malformed_records": malformed,
            "clean_csv": output, "audit_log": audit}


class TransliterationProfiler:
    """Compute word-pair co-occurrence PMI for character n-grams, not alignment.

    A supplied CSV path is registered and its header validated at construction.
    Without a path, call load_from_csv(csv_path=...) before computing PMI.
    Results are private; public matrix results are returned as defensive copies.
    """

    def __init__(self, csv_path=None):
        """Initialize private state and optionally register a cleaned CSV path."""
        self.__path = None
        self.__matrix = None
        self.__total = 0
        self.__roman = set()
        self.__native = set()
        if csv_path is not None:
            self.load_from_csv(csv_path=csv_path)

    def _require_loaded(self):
        """Raise RuntimeError if no CSV source has been registered."""
        if self.__path is None:
            raise RuntimeError("Load a CSV file before computing PMI.")

    def load_from_csv(self, chunk_size=50000, *, csv_path=None):
        """Validate the CSV header, register it and return a lazy chunk iterator.

        Args: chunk_size: positive batch size; csv_path: optional new CSV path.
        Returns: iterator of DataFrames. Raises: RuntimeError, ValueError, OSError.
        """
        _positive_integer(chunk_size, "Chunk size")
        path = Path(csv_path) if csv_path is not None else self.__path
        if path is None:
            raise RuntimeError("Provide csv_path to load_from_csv().")
        columns = ["english word", "native word"]
        pd.read_csv(path, encoding="utf-8-sig", usecols=columns, nrows=0)
        if csv_path is not None:
            self.__path, self.__matrix = path, None
            self.__total, self.__roman, self.__native = 0, set(), set()
        return self._chunks(chunk_size)

    def _chunks(self, chunk_size):
        """Yield only the two word columns from the registered CSV."""
        self._require_loaded()
        with pd.read_csv(self.__path, encoding="utf-8-sig", dtype=str,
                         keep_default_na=False, usecols=["english word", "native word"],
                         chunksize=chunk_size) as reader:
            yield from reader

    @property
    def pmi_matrix(self):
        """Return a defensive copy of the last matrix, or None."""
        return None if self.__matrix is None else self.__matrix.copy()

    @property
    def total_records(self):
        """Return the number of complete word pairs in the last calculation."""
        return self.__total

    def compute_pmi_matrix(self, min_cooccurrence=5, chunk_size=50000, ngram_size=1):
        """Compute log2(N * joint_count / (roman_count * native_count)).

        Args: minimum pair count, batch size, and positive character n-gram size.
        Returns: DataFrame; unqualified cells are NaN, not zero.
        Raises: ValueError for invalid parameters; RuntimeError if no CSV loaded.
        Each token counts at most once in a word pair. Short or empty pairs
        without n-grams on both sides do not contribute to the probabilities.
        """
        _positive_integer(min_cooccurrence, "min_cooccurrence")
        _positive_integer(chunk_size, "Chunk size")
        _positive_integer(ngram_size, "ngram_size")
        self._require_loaded()
        roman, native, pairs = Counter(), Counter(), Counter()
        total = 0
        for chunk in self._chunks(chunk_size):
            for r, m in zip(chunk["english word"], chunk["native word"]):
                r, m = r.strip().lower(), m.strip()
                a = {r[i:i + ngram_size] for i in range(len(r) - ngram_size + 1)}
                b = {m[i:i + ngram_size] for i in range(len(m) - ngram_size + 1)}
                if not a or not b:
                    continue
                total += 1
                roman.update(a)
                native.update(b)
                pairs.update((x, y) for x in a for y in b)
        keys = sorted(pair for pair, count in pairs.items() if count >= min_cooccurrence)
        if keys:
            joint = np.array([pairs[pair] for pair in keys], dtype=float)
            left = np.array([roman[x] for x, _ in keys], dtype=float)
            right = np.array([native[y] for _, y in keys], dtype=float)
            scores = np.log2(joint * total / (left * right))
            matrix = pd.Series(scores, index=pd.MultiIndex.from_tuples(keys)).unstack()
        else:
            matrix = pd.DataFrame(dtype=float)
        self.__matrix, self.__total = matrix, total
        self.__roman, self.__native = set(roman), set(native)
        return matrix.copy()

    def summary_report(self):
        """Print cached summary statistics and the five highest observed PMI values."""
        self._require_loaded()
        if self.__matrix is None:
            self.compute_pmi_matrix()
        print("\nTRANSLITERATION PROFILER SUMMARY\n" + "-" * 32)
        print("Total records:", self.__total)
        print("Unique Manglish tokens:", len(self.__roman))
        print("Unique Malayalam tokens:", len(self.__native))
        print("PMI matrix dimensions:", self.__matrix.shape)
        if self.__matrix.empty:
            print("No character pairs met the minimum co-occurrence threshold.")
        else:
            print("Top 5 character pairs by PMI:")
            for (r, m), score in self.__matrix.stack().dropna().nlargest(5).items():
                print(f"{r} -> {m}: {score:.4f}")
