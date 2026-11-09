"""Preserve image occurrences and verify content-addressed assets."""

import hashlib
import mimetypes
from pathlib import Path
from .storage import stable_id, _store


def add_assets(
    doc: dict, result: dict, section_keys: dict, asset_root: Path, output_root: Path
) -> None:
    """Attach verified bytes and structural source provenance."""
    document = result["documents"][0]
    doc_id = document["doc_id"]
    sections = doc["sections"]
    assets = {a["image_id"]: a for a in doc["image_assets"]}
    seen_assets = set()
    for section in sections:
        for block in section.get("blocks", []):
            if block["block_type"] != "image":
                continue
            asset = assets.get(block["image_id"])
            if not asset or not asset["sha256"] or not asset["local_path"]:
                result["holds"].append(
                    {
                        "doc_id": doc_id,
                        "block_id": block["block_id"],
                        "reason": "IMAGE_BYTES_UNAVAILABLE",
                    }
                )
                continue
            if asset["associated_section_id"] != section_keys[section["index"]]:
                raise ValueError("ASSET_SECTION_MISMATCH")
            path = (asset_root / asset["local_path"]).resolve()
            if not path.is_relative_to(asset_root.resolve()):
                raise ValueError("ASSET_PATH_ESCAPE")
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                result["holds"].append({
                    "doc_id": doc_id, "block_id": block["block_id"],
                    "reason": "IMAGE_BYTES_UNAVAILABLE",
                })
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest != asset["sha256"]:
                raise ValueError("ASSET_HASH_MISMATCH")
            from PIL import Image
            import io

            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                mime = Image.MIME.get(image.format)
            if (width, height) != (asset["width"], asset["height"]) or mime != asset[
                "mime_type"
            ]:
                raise ValueError("ASSET_METADATA_MISMATCH")
            asset_id = "a_" + digest
            blob = _store(output_root, data, mimetypes.guess_extension(mime) or ".bin")
            if asset_id not in seen_assets:
                result["image_assets"].append(
                    {
                        "asset_id": asset_id,
                        "blob_uri": blob,
                        "sha256": digest,
                        "mime_type": mime,
                        "width": width,
                        "height": height,
                        "source_uri": None,
                    }
                )
                seen_assets.add(asset_id)
            parent_id = asset.get("associated_paragraph_id")
            matches = (
                [
                    b
                    for b in result["document_blocks"]
                    if b["metadata"].get("source_paragraph_id") == parent_id
                ]
                if parent_id
                else []
            )
            if parent_id and (
                len(matches) != 1
                or matches[0]["section_key"] != section_keys[section["index"]]
            ):
                raise ValueError("INVALID_PARAGRAPH_ASSOCIATION")
            occurrence_id = stable_id("o_", doc_id, block["block_id"], asset_id)
            metadata = {
                "source_image_id": asset["image_id"],
                "source_block_id": block["block_id"],
                "associated_paragraph_id": parent_id,
                "license": asset.get("license"),
                "attribution": asset.get("attribution"),
                "file_page_url": asset["file_page_url"],
                "file_version_timestamp": asset["file_version_timestamp"],
                "commons_sha1": asset["commons_sha1"],
                "license_review_required": asset["license_review_required"],
                "sha1_mismatch": asset["sha1_mismatch"],
                "semantic_status": "NOT_VERIFIED",
            }
            metadata.update(
                original_url=asset["original_url"], download_url=asset["download_url"]
            )
            result["document_images"].append(
                {
                    "occurrence_id": occurrence_id,
                    "doc_id": doc_id,
                    "asset_id": asset_id,
                    "occurrence_no": 1
                    + sum(x["asset_id"] == asset_id for x in result["document_images"]),
                    "section_key": section_keys[section["index"]],
                    "caption": asset.get("caption"),
                    "anchor_char": matches[0]["char_start"] if matches else None,
                    "source_block_id": block["block_id"],
                    "association_type": block["association_type"],
                    "association_evidence": block["association_evidence"],
                    "metadata": metadata,
                }
            )
    if doc["images"] and not doc["image_assets"]:
        result["holds"].append(
            {
                "doc_id": doc_id,
                "reason": "LEGACY_IMAGES_REQUIRE_VERIFIED_ASSET_MANIFEST",
                "image_count": len(doc["images"]),
            }
        )
