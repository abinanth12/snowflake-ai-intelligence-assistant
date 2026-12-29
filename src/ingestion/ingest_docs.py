
import hashlib
import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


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
                log_dir / "ingestion.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )


def calculate_checksum(content):

    return hashlib.sha256(content).hexdigest()


def download_document(session, url, settings):

    for attempt in range(1, settings["max_retries"] + 1):

        try:

            response = session.get(
                url,
                timeout=settings["timeout"]
            )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            )

            if "text/html" not in content_type.lower():
                raise ValueError(
                    f"Unexpected content type: {content_type}"
                )

            if not response.content:
                raise ValueError("Empty document received")

            return response

        except (requests.RequestException, ValueError) as error:

            logging.warning(
                "Attempt %s failed for %s: %s",
                attempt,
                url,
                error
            )

            if attempt == settings["max_retries"]:
                raise

            time.sleep(settings["retry_delay"])


def ingest_source(session, source, raw_dir, settings):

    source_id = source["id"]

    response = download_document(
        session,
        source["url"],
        settings
    )

    content = response.content
    checksum = calculate_checksum(content)

    html_path = raw_dir / f"{source_id}.html"
    metadata_path = raw_dir / f"{source_id}.json"

    status = "downloaded"

    if html_path.exists():

        existing_checksum = calculate_checksum(
            html_path.read_bytes()
        )

        if existing_checksum == checksum:
            status = "unchanged"
        else:
            status = "updated"

    if status != "unchanged":
        html_path.write_bytes(content)

    metadata = {
        "document_id": source_id,
        "category": source["category"],
        "source_url": source["url"],
        "final_url": response.url,
        "content_type": response.headers.get("Content-Type"),
        "encoding": response.encoding,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "checksum": checksum,
        "size_bytes": len(content),
        "file_name": html_path.name,
        "status": status
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    logging.info(
        "%s | %s | %s bytes",
        source_id,
        status,
        len(content)
    )

    return metadata


def main():

    config = load_config()

    raw_dir = ROOT_DIR / config["storage"]["raw_dir"]
    log_dir = ROOT_DIR / config["storage"]["log_dir"]

    raw_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(log_dir)

    settings = config["ingestion"]

    results = []
    failures = []

    with requests.Session() as session:

        session.headers.update({
            "User-Agent": "SnowflakeAIResearchAssistant/0.1"
        })

        for source in config["sources"]:

            logging.info(
                "Ingesting: %s",
                source["id"]
            )

            try:

                result = ingest_source(
                    session,
                    source,
                    raw_dir,
                    settings
                )

                results.append(result)

            except Exception as error:

                logging.error(
                    "Failed to ingest %s: %s",
                    source["id"],
                    error
                )

                failures.append({
                    "document_id": source["id"],
                    "error": str(error)
                })

            time.sleep(settings["request_delay"])

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_sources": len(config["sources"]),
        "successful": len(results),
        "failed": len(failures),
        "documents": results,
        "failures": failures
    }

    summary_path = log_dir / "ingestion_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("INGESTION SUMMARY")
    print("=" * 50)

    print("Total sources:", summary["total_sources"])
    print("Successful:", summary["successful"])
    print("Failed:", summary["failed"])

    print(
        "Total downloaded document size:",
        sum(doc["size_bytes"] for doc in results),
        "bytes"
    )

    print("Summary saved to:", summary_path)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
