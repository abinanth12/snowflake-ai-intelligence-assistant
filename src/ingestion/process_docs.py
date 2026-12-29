
import hashlib
import json
import logging
import re

from datetime import datetime, timezone
from pathlib import Path

import yaml
from bs4 import BeautifulSoup


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"

MIN_WORD_COUNT = 100


def load_config():

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging(log_dir):

    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                log_dir / "processing.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )


def calculate_checksum(content):

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def clean_text(text):

    text = text.replace("\xa0", " ")

    text = text.replace("¶", "")

    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def extract_document(html_content):

    soup = BeautifulSoup(
        html_content,
        "lxml"
    )

    # Remove irrelevant HTML elements
    for tag in soup.select(
        "script, style, nav, footer, "
        "aside, noscript, button, svg, "
        "[role='navigation']"
    ):
        tag.decompose()

    # Identify the main documentation content
    selectors = [
        "article",
        "[role='main']",
        "main",
        ".document",
        ".rst-content"
    ]

    content = None
    selected_container = None

    for selector in selectors:

        candidate = soup.select_one(selector)

        if candidate and len(
            candidate.get_text(" ", strip=True).split()
        ) >= MIN_WORD_COUNT:

            content = candidate
            selected_container = selector
            break

    if content is None:
        raise ValueError(
            "Could not identify documentation content"
        )

    # Extract document title
    heading = content.find("h1") or soup.find("h1")

    if heading:
        title = clean_text(
            heading.get_text(" ", strip=True)
        )

    elif soup.title:
        title = clean_text(
            soup.title.get_text(" ", strip=True)
        )

    else:
        title = "Untitled document"

    blocks = []

    block_tags = [
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "li", "pre", "table", "dt", "dd"
    ]

    for element in content.find_all(block_tags):

        # Avoid extracting nested blocks twice
        if element.find_parent(block_tags):
            continue

        tag_name = element.name

        # Preserve heading hierarchy
        if re.fullmatch(r"h[1-6]", tag_name):

            level = int(tag_name[1])

            text = clean_text(
                element.get_text(" ", strip=True)
            )

            if text:
                blocks.append(
                    "#" * level + " " + text
                )

        # Preserve SQL and other code examples
        elif tag_name == "pre":

            code = element.get_text().strip()

            if code:
                blocks.append(
                    "```\n" + code + "\n```"
                )

        # Preserve table rows
        elif tag_name == "table":

            rows = []

            for row in element.find_all("tr"):

                cells = [
                    clean_text(
                        cell.get_text(" ", strip=True)
                    )
                    for cell in row.find_all(["th", "td"])
                ]

                if cells:
                    rows.append(" | ".join(cells))

            if rows:
                blocks.append("\n".join(rows))

        # Preserve paragraphs and list items
        else:

            text = clean_text(
                element.get_text(" ", strip=True)
            )

            if text:

                if tag_name == "li":
                    text = "- " + text

                blocks.append(text)

    document_text = "\n\n".join(blocks)

    return {
        "title": title,
        "text": document_text,
        "block_count": len(blocks),
        "selected_container": selected_container
    }


def validate_document(document):

    errors = []

    if not document["title"]:
        errors.append("Missing document title")

    if not document["source_url"]:
        errors.append("Missing source URL")

    if document["word_count"] < MIN_WORD_COUNT:
        errors.append(
            f"Insufficient content: "
            f"{document['word_count']} words"
        )

    if document["block_count"] == 0:
        errors.append("No content blocks extracted")

    return errors


def process_document(metadata_path, processed_dir):

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    html_path = metadata_path.parent / metadata["file_name"]

    if not html_path.exists():
        raise FileNotFoundError(html_path)

    html_content = html_path.read_bytes()

    raw_checksum = hashlib.sha256(
        html_content
    ).hexdigest()

    if raw_checksum != metadata["checksum"]:
        raise ValueError("Raw HTML checksum mismatch")

    extracted = extract_document(html_content)

    text = extracted["text"]

    document = {
        "document_id": metadata["document_id"],
        "title": extracted["title"],
        "category": metadata["category"],
        "source_url": metadata["source_url"],
        "final_url": metadata["final_url"],
        "retrieved_at": metadata["retrieved_at"],
        "processed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "raw_checksum": raw_checksum,
        "content_checksum": calculate_checksum(text),
        "raw_size_bytes": len(html_content),
        "cleaned_size_bytes": len(text.encode("utf-8")),
        "character_count": len(text),
        "word_count": len(text.split()),
        "block_count": extracted["block_count"],
        "selected_container": extracted["selected_container"],
        "text": text
    }

    errors = validate_document(document)

    if errors:
        raise ValueError("; ".join(errors))

    output_path = (
        processed_dir /
        f"{document['document_id']}.json"
    )

    output_path.write_text(
        json.dumps(
            document,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Human-readable version for inspection
    text_path = (
        processed_dir /
        f"{document['document_id']}.txt"
    )

    text_path.write_text(
        text,
        encoding="utf-8"
    )

    logging.info(
        "%s | %s words | %s blocks | selector=%s",
        document["document_id"],
        document["word_count"],
        document["block_count"],
        document["selected_container"]
    )

    return document


def main():

    config = load_config()

    raw_dir = ROOT_DIR / config["storage"]["raw_dir"]

    processed_dir = (
        ROOT_DIR / config["storage"]["processed_dir"]
    )

    log_dir = ROOT_DIR / config["storage"]["log_dir"]

    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    setup_logging(log_dir)

    metadata_files = [
        raw_dir / f"{source['id']}.json"
        for source in config["sources"]
    ]

    results = []
    failures = []

    for metadata_path in metadata_files:

        try:

            document = process_document(
                metadata_path,
                processed_dir
            )

            results.append(document)

        except Exception as error:

            logging.error(
                "%s | %s",
                metadata_path.name,
                error
            )

            failures.append({
                "file": metadata_path.name,
                "error": str(error)
            })

    total_raw = sum(
        doc["raw_size_bytes"]
        for doc in results
    )

    total_cleaned = sum(
        doc["cleaned_size_bytes"]
        for doc in results
    )

    total_words = sum(
        doc["word_count"]
        for doc in results
    )

    reduction = (
        (1 - total_cleaned / total_raw) * 100
        if total_raw else 0
    )

    summary = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_documents": len(metadata_files),
        "successful": len(results),
        "failed": len(failures),
        "total_raw_bytes": total_raw,
        "total_cleaned_bytes": total_cleaned,
        "total_words": total_words,
        "size_reduction_percent": round(reduction, 2),
        "documents": [
            {
                key: value
                for key, value in doc.items()
                if key != "text"
            }
            for doc in results
        ],
        "failures": failures
    }

    summary_path = log_dir / "processing_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("DOCUMENT PROCESSING SUMMARY")
    print("=" * 60)

    print("Total documents:", len(metadata_files))
    print("Successful:", len(results))
    print("Failed:", len(failures))
    print("Total raw bytes:", total_raw)
    print("Total cleaned bytes:", total_cleaned)
    print("Total words:", total_words)
    print(f"Size reduction: {reduction:.2f}%")

    print("\nProcessed documents:")

    for doc in results:

        print(
            f"\n{doc['document_id']}"
            f"\nTitle: {doc['title']}"
            f"\nWords: {doc['word_count']}"
            f"\nBlocks: {doc['block_count']}"
            f"\nSelector: {doc['selected_container']}"
        )

    print("\nSummary saved to:", summary_path)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
