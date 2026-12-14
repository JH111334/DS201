-- PostgreSQL semeval v2.2. Nguồn ../../SchemaDeliverable/implementation/install.sql
\set ON_ERROR_STOP on
BEGIN;
-- 001_schema.sql SHA-256 f46d324402a4f4490d85b75e5d4dec98d81f5b743d8a08f78cba6e6b41fdab7a
-- DDL chuẩn hiện hành; PDF schema được dựng từ các file SQL này.
CREATE SCHEMA IF NOT EXISTS semeval;
SET LOCAL search_path TO semeval, pg_catalog;

CREATE TABLE documents (
 doc_id TEXT PRIMARY KEY,
 source_key TEXT NOT NULL,
 source_revision TEXT NOT NULL,
 title TEXT NOT NULL, lang TEXT NOT NULL DEFAULT 'en',
 source_uri TEXT NOT NULL, text_uri TEXT NOT NULL,
 sha256 CHAR(64) NOT NULL,
 metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
 UNIQUE (source_key, source_revision)
);

CREATE TABLE image_assets (
 asset_id TEXT PRIMARY KEY, blob_uri TEXT NOT NULL,
 sha256 CHAR(64) NOT NULL UNIQUE, mime_type TEXT NOT NULL,
 width INT NOT NULL CHECK (width > 0),
 height INT NOT NULL CHECK (height > 0), source_uri TEXT
);

CREATE TABLE document_images (
 occurrence_id TEXT PRIMARY KEY,
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 asset_id TEXT NOT NULL REFERENCES image_assets(asset_id),
 occurrence_no INT NOT NULL CHECK (occurrence_no >= 1),
 section_key TEXT NOT NULL, caption TEXT,
 anchor_char INT CHECK (anchor_char >= 0),
 UNIQUE (doc_id, asset_id, occurrence_no),
 UNIQUE (doc_id, occurrence_id, asset_id)
);

CREATE TABLE text_units (
 unit_id TEXT PRIMARY KEY,
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 parent_unit_id TEXT,
 kind TEXT NOT NULL CHECK (kind IN ('chunk','clause')),
 section_key TEXT NOT NULL,
 ordinal INT NOT NULL CHECK (ordinal >= 0),
 char_start INT NOT NULL CHECK (char_start >= 0),
 char_end INT NOT NULL CHECK (char_end > char_start),
 text TEXT NOT NULL,
 UNIQUE (doc_id, unit_id),
 FOREIGN KEY (doc_id, parent_unit_id)
  REFERENCES text_units(doc_id, unit_id),
 CHECK ((kind='chunk' AND parent_unit_id IS NULL) OR
        (kind='clause' AND parent_unit_id IS NOT NULL))
);

CREATE TABLE visual_objects (
 object_id TEXT PRIMARY KEY,
 asset_id TEXT NOT NULL REFERENCES image_assets(asset_id),
 label TEXT NOT NULL, bbox DOUBLE PRECISION[] NOT NULL,
 score REAL CHECK (score BETWEEN 0 AND 1),
 model_rev TEXT NOT NULL,
 UNIQUE (asset_id, object_id),
 CHECK (array_length(bbox, 1)=4),
 CHECK (bbox[1]>=0 AND bbox[1]<bbox[3] AND bbox[3]<=1),
 CHECK (bbox[2]>=0 AND bbox[2]<bbox[4] AND bbox[4]<=1)
);

CREATE TABLE visual_relations (
 visual_relation_id TEXT PRIMARY KEY,
 asset_id TEXT NOT NULL REFERENCES image_assets(asset_id),
 src_object_id TEXT NOT NULL, dst_object_id TEXT NOT NULL,
 predicate TEXT NOT NULL,
 score REAL CHECK (score BETWEEN 0 AND 1),
 model_rev TEXT NOT NULL,
 UNIQUE (asset_id, visual_relation_id),
 FOREIGN KEY (asset_id, src_object_id)
  REFERENCES visual_objects(asset_id, object_id),
 FOREIGN KEY (asset_id, dst_object_id)
  REFERENCES visual_objects(asset_id, object_id)
);

CREATE TABLE kg_entities (
 entity_id TEXT PRIMARY KEY,
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 name TEXT NOT NULL, entity_type TEXT NOT NULL,
 description TEXT NOT NULL, build_id TEXT NOT NULL,
 UNIQUE (doc_id, entity_id)
);

CREATE TABLE kg_relations (
 relation_id TEXT PRIMARY KEY,
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 head_id TEXT NOT NULL, tail_id TEXT NOT NULL,
 predicate TEXT NOT NULL, description TEXT NOT NULL,
 strength REAL, build_id TEXT NOT NULL,
 UNIQUE (doc_id, relation_id),
 FOREIGN KEY (doc_id, head_id)
  REFERENCES kg_entities(doc_id, entity_id),
 FOREIGN KEY (doc_id, tail_id)
  REFERENCES kg_entities(doc_id, entity_id)
);

CREATE TABLE kg_evidence (
 evidence_id TEXT PRIMARY KEY,
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 unit_id TEXT NOT NULL,
 entity_id TEXT, relation_id TEXT,
 span_start INT NOT NULL CHECK (span_start >= 0),
 span_end INT NOT NULL CHECK (span_end > span_start),
 evidence_quote TEXT NOT NULL,
 extraction_score REAL CHECK (extraction_score BETWEEN 0 AND 1),
 FOREIGN KEY (doc_id, unit_id)
  REFERENCES text_units(doc_id, unit_id),
 FOREIGN KEY (doc_id, entity_id)
  REFERENCES kg_entities(doc_id, entity_id),
 FOREIGN KEY (doc_id, relation_id)
  REFERENCES kg_relations(doc_id, relation_id),
 CHECK ((entity_id IS NOT NULL) <> (relation_id IS NOT NULL))
);

CREATE TABLE evidence_alignments (
 alignment_id TEXT PRIMARY KEY,
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 occurrence_id TEXT NOT NULL, asset_id TEXT NOT NULL,
 entity_id TEXT, relation_id TEXT,
 object_id TEXT, visual_relation_id TEXT,
 visual_scope TEXT NOT NULL CHECK (visual_scope IN
  ('object','visual_relation','whole_image')),
 status TEXT NOT NULL CHECK (status IN
  ('candidate','verified','rejected')),
 score REAL CHECK (score BETWEEN 0 AND 1),
 method TEXT NOT NULL, matcher_version TEXT NOT NULL,
 FOREIGN KEY (doc_id, occurrence_id, asset_id)
  REFERENCES document_images(doc_id, occurrence_id, asset_id),
 FOREIGN KEY (doc_id, entity_id)
  REFERENCES kg_entities(doc_id, entity_id),
 FOREIGN KEY (doc_id, relation_id)
  REFERENCES kg_relations(doc_id, relation_id),
 FOREIGN KEY (asset_id, object_id)
  REFERENCES visual_objects(asset_id, object_id),
 FOREIGN KEY (asset_id, visual_relation_id)
  REFERENCES visual_relations(asset_id, visual_relation_id),
 CHECK (
  (visual_scope='object' AND entity_id IS NOT NULL AND
   relation_id IS NULL AND object_id IS NOT NULL AND
   visual_relation_id IS NULL)
  OR
  (visual_scope='whole_image' AND entity_id IS NOT NULL AND
   relation_id IS NULL AND object_id IS NULL AND
   visual_relation_id IS NULL)
  OR
  (visual_scope='visual_relation' AND relation_id IS NOT NULL AND
   entity_id IS NULL AND object_id IS NULL AND
   visual_relation_id IS NOT NULL)
 )
);

CREATE INDEX ix_units_doc_kind ON text_units(doc_id,kind);

CREATE INDEX ix_units_parent ON text_units(parent_unit_id);

CREATE INDEX ix_occ_asset ON document_images(asset_id);

CREATE INDEX ix_occ_doc_sec ON document_images(doc_id,section_key);

CREATE INDEX ix_obj_asset ON visual_objects(asset_id);

CREATE INDEX ix_vrel_asset ON visual_relations(asset_id);

CREATE INDEX ix_ent_doc ON kg_entities(doc_id);

CREATE INDEX ix_rel_doc ON kg_relations(doc_id);

CREATE INDEX ix_rel_head ON kg_relations(head_id);

CREATE INDEX ix_rel_tail ON kg_relations(tail_id);

CREATE INDEX ix_ev_unit ON kg_evidence(unit_id);

CREATE INDEX ix_ev_entity ON kg_evidence(entity_id)
 WHERE entity_id IS NOT NULL;

CREATE INDEX ix_ev_relation ON kg_evidence(relation_id)
 WHERE relation_id IS NOT NULL;

CREATE INDEX ix_align_occ ON evidence_alignments(occurrence_id,status);

CREATE INDEX ix_align_ent ON evidence_alignments(entity_id)
 WHERE entity_id IS NOT NULL;

CREATE INDEX ix_align_rel ON evidence_alignments(relation_id)
 WHERE relation_id IS NOT NULL;
-- 002_constraints_and_views.sql SHA-256 a15f3a3d069f654618258341fb8614e0341df657cd31ec6bbc6a8dbea34e87e8
-- Ràng buộc bổ sung giữ nguyên 10 bảng của contract V2.
SET LOCAL search_path TO semeval, pg_catalog;
ALTER TABLE documents ADD CHECK (sha256 ~ '^[0-9a-f]{64}$');
ALTER TABLE documents ADD CHECK (jsonb_typeof(metadata)='object');
ALTER TABLE image_assets ADD CHECK (sha256 ~ '^[0-9a-f]{64}$');
ALTER TABLE image_assets ADD CHECK (mime_type LIKE 'image/%');
ALTER TABLE text_units ADD CHECK (char_end-char_start=char_length(text));
ALTER TABLE visual_objects ADD CHECK (
 array_ndims(bbox)=1 AND array_lower(bbox,1)=1 AND cardinality(bbox)=4
 AND array_position(bbox,NULL) IS NULL);
ALTER TABLE kg_entities ADD UNIQUE (doc_id,build_id,entity_id);
ALTER TABLE kg_relations ADD FOREIGN KEY (doc_id,build_id,head_id)
 REFERENCES kg_entities(doc_id,build_id,entity_id);
ALTER TABLE kg_relations ADD FOREIGN KEY (doc_id,build_id,tail_id)
 REFERENCES kg_entities(doc_id,build_id,entity_id);
ALTER TABLE kg_relations ADD CHECK
 (strength IS NULL OR (strength>'-Infinity'::real AND strength<'Infinity'::real));
ALTER TABLE kg_evidence ADD CHECK (span_end-span_start=char_length(evidence_quote));

CREATE VIEW semeval.chunk_index_rows AS
 SELECT u.unit_id,u.doc_id,u.section_key,u.text
 FROM semeval.text_units u WHERE u.kind='chunk';
CREATE VIEW semeval.image_document_rows AS
 SELECT a.asset_id,a.blob_uri,a.sha256,o.doc_id,o.occurrence_id,
        o.caption,o.section_key
 FROM semeval.image_assets a JOIN semeval.document_images o USING(asset_id);
CREATE VIEW semeval.verified_visual_evidence AS
 SELECT * FROM semeval.evidence_alignments WHERE status='verified';

-- Đối chiếu cross-row sau ETL; không thay audit ngữ nghĩa bằng SQL.
CREATE PROCEDURE semeval.assert_integrity()
LANGUAGE plpgsql SET search_path TO semeval,pg_catalog AS $$
BEGIN
 IF EXISTS (SELECT 1 FROM text_units c JOIN text_units p
   ON (c.doc_id,c.parent_unit_id)=(p.doc_id,p.unit_id)
   WHERE c.kind='clause' AND
    (p.kind<>'chunk' OR c.section_key<>p.section_key
     OR c.char_start<p.char_start OR c.char_end>p.char_end
     OR c.text<>substring(p.text FROM c.char_start-p.char_start+1
                                  FOR c.char_end-c.char_start)))
 THEN RAISE EXCEPTION 'CLAUSE_PARENT_OR_SOURCE_MISMATCH'; END IF;
 IF EXISTS (SELECT 1 FROM text_units WHERE text<>normalize(text,NFC))
 THEN RAISE EXCEPTION 'TEXT_NOT_NFC'; END IF;
 IF EXISTS (SELECT 1 FROM kg_evidence e JOIN text_units u
    ON (e.doc_id,e.unit_id)=(u.doc_id,u.unit_id)
    WHERE e.span_end>char_length(u.text)
       OR e.evidence_quote<>substring(u.text FROM e.span_start+1
                                            FOR e.span_end-e.span_start))
 THEN RAISE EXCEPTION 'EVIDENCE_QUOTE_OR_SPAN_MISMATCH'; END IF;
 IF EXISTS (SELECT 1 FROM kg_entities n WHERE NOT EXISTS
   (SELECT 1 FROM kg_evidence e WHERE e.entity_id=n.entity_id))
 OR EXISTS (SELECT 1 FROM kg_relations r WHERE NOT EXISTS
   (SELECT 1 FROM kg_evidence e WHERE e.relation_id=r.relation_id))
 THEN RAISE EXCEPTION 'KG_TARGET_WITHOUT_SOURCE_EVIDENCE'; END IF;
END $$;

ALTER TABLE semeval.documents ADD CHECK (length(btrim(doc_id))>0);

ALTER TABLE semeval.image_assets ADD CHECK (length(btrim(asset_id))>0);

ALTER TABLE semeval.document_images ADD CHECK (length(btrim(occurrence_id))>0);

ALTER TABLE semeval.text_units ADD CHECK (length(btrim(unit_id))>0);

ALTER TABLE semeval.visual_objects ADD CHECK (length(btrim(object_id))>0);

ALTER TABLE semeval.visual_relations ADD CHECK (length(btrim(visual_relation_id))>0);

ALTER TABLE semeval.kg_entities ADD CHECK (length(btrim(entity_id))>0);

ALTER TABLE semeval.kg_relations ADD CHECK (length(btrim(relation_id))>0);

ALTER TABLE semeval.kg_evidence ADD CHECK (length(btrim(evidence_id))>0);

ALTER TABLE semeval.evidence_alignments ADD CHECK (length(btrim(alignment_id))>0);
-- 004_sections_and_blocks.sql SHA-256 c7478f70c9da014ef0d3c6a229d4008357efa5ab084f894daf1e261cd910c1da
-- Migration v2.1 -> v2.2; chạy trong một transaction.
SET LOCAL search_path TO semeval, pg_catalog;

CREATE TABLE document_sections (
 doc_id TEXT NOT NULL REFERENCES documents(doc_id),
 section_key TEXT NOT NULL CHECK (length(btrim(section_key))>0),
 parent_section_key TEXT,
 title TEXT NOT NULL,
 level INT NOT NULL CHECK (level>=0),
 ordinal INT NOT NULL CHECK (ordinal>=0),
 metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata)='object'),
 PRIMARY KEY (doc_id,section_key),
 UNIQUE (doc_id,ordinal),
 FOREIGN KEY (doc_id,parent_section_key)
  REFERENCES document_sections(doc_id,section_key) DEFERRABLE INITIALLY DEFERRED,
 CHECK (parent_section_key IS NULL OR parent_section_key<>section_key)
);

CREATE TABLE document_blocks (
 doc_id TEXT NOT NULL,
 block_id TEXT NOT NULL,
 section_key TEXT NOT NULL,
 ordinal INT NOT NULL CHECK (ordinal>=0),
 block_type TEXT NOT NULL CHECK (block_type IN ('paragraph','image')),
 text TEXT, char_start INT, char_end INT,
 metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata)='object'),
 PRIMARY KEY (doc_id,block_id),
 UNIQUE (doc_id,section_key,ordinal),
 FOREIGN KEY (doc_id,section_key) REFERENCES document_sections(doc_id,section_key),
 CHECK ((block_type='paragraph' AND text IS NOT NULL AND length(text)>0
  AND char_start IS NOT NULL AND char_end IS NOT NULL
  AND char_start>=0 AND char_end>char_start AND char_end-char_start=char_length(text))
  OR (block_type='image' AND text IS NULL AND char_start IS NULL AND char_end IS NULL))
);

-- Giữ khóa section cũ, ghi rõ phần hierarchy chưa biết.
INSERT INTO document_sections(doc_id,section_key,title,level,ordinal,metadata)
 SELECT doc_id,section_key,section_key,0,
 row_number() OVER (PARTITION BY doc_id ORDER BY section_key)-1,
 '{"derivation":"legacy_section_key","hierarchy":"UNKNOWN"}'::jsonb
 FROM (SELECT doc_id,section_key FROM document_images
       UNION SELECT doc_id,section_key FROM text_units) old;

ALTER TABLE document_images ADD COLUMN source_block_id TEXT;
ALTER TABLE document_images ADD COLUMN association_type TEXT CHECK (association_type IN
 ('positional_adjacent','section_level','infobox','gallery','unassociated'));
ALTER TABLE document_images ADD COLUMN association_evidence TEXT;
ALTER TABLE document_images ADD COLUMN metadata JSONB NOT NULL DEFAULT '{}'::jsonb
 CHECK (jsonb_typeof(metadata)='object');
ALTER TABLE document_images ADD FOREIGN KEY (doc_id,section_key)
 REFERENCES document_sections(doc_id,section_key);
ALTER TABLE document_images ADD FOREIGN KEY (doc_id,source_block_id)
 REFERENCES document_blocks(doc_id,block_id);
ALTER TABLE text_units ADD COLUMN source_block_id TEXT;
ALTER TABLE text_units ADD FOREIGN KEY (doc_id,section_key)
 REFERENCES document_sections(doc_id,section_key);
ALTER TABLE text_units ADD FOREIGN KEY (doc_id,source_block_id)
 REFERENCES document_blocks(doc_id,block_id);

CREATE PROCEDURE assert_section_integrity()
LANGUAGE plpgsql SET search_path TO semeval,pg_catalog AS $$
BEGIN
 IF EXISTS (SELECT 1 FROM text_units u JOIN document_blocks b
  ON (u.doc_id,u.source_block_id)=(b.doc_id,b.block_id)
  WHERE b.block_type<>'paragraph' OR u.section_key<>b.section_key
   OR u.char_start<b.char_start OR u.char_end>b.char_end
   OR u.text<>substring(b.text FROM u.char_start-b.char_start+1 FOR u.char_end-u.char_start))
 THEN RAISE EXCEPTION 'TEXT_BLOCK_OR_OFFSET_MISMATCH'; END IF;
 IF EXISTS (SELECT 1 FROM document_images i JOIN document_blocks b
  ON (i.doc_id,i.source_block_id)=(b.doc_id,b.block_id)
  WHERE b.block_type<>'image' OR i.section_key<>b.section_key)
 THEN RAISE EXCEPTION 'IMAGE_BLOCK_OR_SECTION_MISMATCH'; END IF;
 IF EXISTS (WITH RECURSIVE walk AS (
  SELECT doc_id,section_key,parent_section_key,ARRAY[section_key] AS path,false AS cycle
  FROM document_sections
  UNION ALL
  SELECT w.doc_id,p.section_key,p.parent_section_key,w.path||p.section_key,p.section_key=ANY(w.path)
  FROM walk w JOIN document_sections p ON (w.doc_id,w.parent_section_key)=(p.doc_id,p.section_key)
  WHERE NOT w.cycle) SELECT 1 FROM walk WHERE cycle)
 THEN RAISE EXCEPTION 'SECTION_HIERARCHY_CYCLE'; END IF;
END $$;

CREATE VIEW section_image_context AS
 SELECT i.occurrence_id,i.doc_id,i.asset_id,i.section_key,s.title,
 i.source_block_id,i.association_type,i.association_evidence,i.caption,i.metadata
 FROM document_images i JOIN document_sections s USING(doc_id,section_key);
-- 003_validate.sql SHA-256 e7611b8e017529bb881292601b687cf023434926a67d2c67e8b13bfb9c55127f
-- Hậu kiểm sau ETL trên schema semeval v2.2.
\set ON_ERROR_STOP on
CALL semeval.assert_integrity();
CALL semeval.assert_section_integrity();
COMMIT;
