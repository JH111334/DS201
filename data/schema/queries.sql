-- Thay các ID mẫu bằng ID từ cùng build và collection đã chọn.
SELECT i.*,d.source_key,d.source_revision,d.source_uri
FROM semeval.section_image_context i
JOIN semeval.documents d USING(doc_id)
WHERE i.asset_id='ASSET_ID';

SELECT c.unit_id,c.doc_id,c.section_key,u.source_block_id,c.text,d.source_revision,d.source_uri
FROM semeval.chunk_index_rows c
JOIN semeval.text_units u USING(unit_id)
JOIN semeval.documents d ON d.doc_id=c.doc_id
WHERE c.doc_id='DOC_ID';

SELECT r.relation_id,r.head_id,r.predicate,r.tail_id,e.unit_id,
       e.span_start,e.span_end,e.evidence_quote
FROM semeval.kg_relations r
JOIN semeval.kg_evidence e ON (e.doc_id,e.relation_id)=(r.doc_id,r.relation_id)
WHERE r.doc_id='DOC_ID' AND r.build_id='BUILD_ID';

SELECT * FROM semeval.verified_visual_evidence WHERE doc_id='DOC_ID';

SELECT occurrence_id,doc_id,asset_id,section_key,source_block_id
FROM semeval.section_image_context WHERE doc_id='DOC_ID' AND occurrence_id='OCCURRENCE_ID';
