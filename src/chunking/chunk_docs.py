
import hashlib
import json
import logging
import re

from pathlib import Path
from datetime import datetime, timezone

import yaml
from transformers import AutoTokenizer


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
                log_dir / "chunking.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )


def split_into_sections(text):

    sections = []
    heading_stack = []
    current_lines = []
    inside_code = False

    def flush_section():

        content = "\n".join(current_lines).strip()

        if content:
            sections.append({
                "heading": " > ".join(
                    heading for _, heading in heading_stack
                ) or "Introduction",
                "text": content
            })

        current_lines.clear()

    for line in text.splitlines():

        if line.strip().startswith("```"):

            inside_code = not inside_code
            current_lines.append(line)
            continue

        match = None

        if not inside_code:
            match = re.match(
                r"^(#{1,6})\s+(.+)$",
                line
            )

        if match:

            flush_section()

            level = len(match.group(1))
            heading = match.group(2).strip()

            while (
                heading_stack
                and heading_stack[-1][0] >= level
            ):
                heading_stack.pop()

            heading_stack.append((level, heading))

        else:

            current_lines.append(line)

    flush_section()

    return sections


def token_count(tokenizer, text):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )
    )


def create_chunk_id(document_id, section_index, chunk_index, text):

    value = (
        f"{document_id}|"
        f"{section_index}|"
        f"{chunk_index}|"
        f"{text}"
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:24]


def chunk_document(document, tokenizer, settings):

    sections = split_into_sections(document["text"])

    chunks = []

    chunk_size = settings["chunk_size"]
    overlap = settings["chunk_overlap"]

    # MiniLM Sentence Transformers input limit
    max_sequence_length = 256

    special_tokens = (
        tokenizer.num_special_tokens_to_add(pair=False)
    )

    for section_index, section in enumerate(sections):

        heading = section["heading"]

        prefix = (
            f"Title: {document['title']}\n"
            f"Section: {heading}\n\n"
        )

        prefix_tokens = token_count(
            tokenizer,
            prefix
        )

        available_tokens = (
            max_sequence_length
            - special_tokens
            - prefix_tokens
        )

        body_limit = min(
            chunk_size,
            available_tokens
        )

        if body_limit <= overlap:

            raise ValueError(
                f"Section heading is too long: {heading}"
            )

        tokenized = tokenizer(
            section["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False
        )

        token_ids = tokenized["input_ids"]
        offsets = tokenized["offset_mapping"]

        start = 0
        chunk_index = 0

        while start < len(token_ids):

            end = min(
                start + body_limit,
                len(token_ids)
            )

            # Preserve original text using token offsets
            while end > start:

                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                body = section["text"][
                    char_start:char_end
                ].strip()

                embedding_text = prefix + body

                full_token_count = len(
                    tokenizer.encode(
                        embedding_text,
                        add_special_tokens=True,
                        truncation=False,
                        verbose=False
                    )
                )

                if full_token_count <= max_sequence_length:
                    break

                end -= 1

            if end <= start:

                raise ValueError(
                    "Unable to create a valid chunk"
                )

            chunk_id = create_chunk_id(
                document["document_id"],
                section_index,
                chunk_index,
                body
            )

            chunks.append({
                "chunk_id": chunk_id,
                "document_id": document["document_id"],
                "title": document["title"],
                "category": document["category"],
                "source_url": document["source_url"],
                "final_url": document["final_url"],
                "section": heading,
                "section_index": section_index,
                "chunk_index": chunk_index,
                "document_checksum": document[
                    "content_checksum"
                ],
                "start_token": start,
                "end_token": end,
                "body_token_count": end - start,
                "token_count": full_token_count,
                "character_count": len(body),
                "text": body,
                "embedding_text": embedding_text
            })

            chunk_index += 1

            if end == len(token_ids):
                break

            start = max(start + 1, end - overlap)

    return chunks


def validate_chunks(chunks):

    chunk_ids = set()

    for chunk in chunks:

        if not chunk["text"].strip():
            raise ValueError("Empty chunk detected")

        if chunk["chunk_id"] in chunk_ids:
            raise ValueError("Duplicate chunk ID detected")

        if chunk["token_count"] > 256:
            raise ValueError("Chunk exceeds model token limit")

        if not chunk["source_url"]:
            raise ValueError("Missing source URL")

        chunk_ids.add(chunk["chunk_id"])


def main():

    config = load_config()

    settings = config["chunking"]

    if not (
        0 <= settings["chunk_overlap"]
        < settings["chunk_size"]
    ):
        raise ValueError("Invalid chunk overlap")

    processed_dir = (
        ROOT_DIR / config["storage"]["processed_dir"]
    )

    log_dir = ROOT_DIR / config["storage"]["log_dir"]

    output_path = ROOT_DIR / settings["output_file"]

    setup_logging(log_dir)

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        settings["model_name"],
        use_fast=True
    )

    all_chunks = []
    document_stats = []

    for source in config["sources"]:

        document_path = (
            processed_dir / f"{source['id']}.json"
        )

        document = json.loads(
            document_path.read_text(encoding="utf-8")
        )

        chunks = chunk_document(
            document,
            tokenizer,
            settings
        )

        if not chunks:
            raise ValueError(
                f"No chunks created for {source['id']}"
            )

        all_chunks.extend(chunks)

        document_stats.append({
            "document_id": document["document_id"],
            "word_count": document["word_count"],
            "chunk_count": len(chunks)
        })

        logging.info(
            "%s | %s words | %s chunks",
            document["document_id"],
            document["word_count"],
            len(chunks)
        )

    validate_chunks(all_chunks)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:

        for chunk in all_chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    token_counts = [
        chunk["token_count"]
        for chunk in all_chunks
    ]

    summary = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_documents": len(document_stats),
        "total_chunks": len(all_chunks),
        "chunk_size": settings["chunk_size"],
        "chunk_overlap": settings["chunk_overlap"],
        "minimum_tokens": min(token_counts),
        "maximum_tokens": max(token_counts),
        "average_tokens": round(
            sum(token_counts) / len(token_counts),
            2
        ),
        "unique_chunk_ids": len({
            chunk["chunk_id"]
            for chunk in all_chunks
        }),
        "documents": document_stats
    }

    summary_path = log_dir / "chunking_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("CHUNKING SUMMARY")
    print("=" * 60)

    print("Documents:", summary["total_documents"])
    print("Total chunks:", summary["total_chunks"])
    print("Minimum tokens:", summary["minimum_tokens"])
    print("Maximum tokens:", summary["maximum_tokens"])
    print("Average tokens:", summary["average_tokens"])
    print("Unique chunk IDs:", summary["unique_chunk_ids"])
    print("Validation: PASS")

    print("\nSample chunk:")

    print(
        json.dumps(
            all_chunks[0],
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nChunks saved to:", output_path)
    print("Summary saved to:", summary_path)


if __name__ == "__main__":
    main()
