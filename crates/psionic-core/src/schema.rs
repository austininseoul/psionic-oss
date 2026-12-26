//! Unified SQLite WAL schema for `psionic.db`: memories, chunks, entities, strategies, and transcripts.

pub const SCHEMA_SQL: &str = r#"
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS profiles (
    profile_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    hub TEXT,
    description TEXT NOT NULL DEFAULT '',
    extends_json TEXT NOT NULL DEFAULT '["owner-core"]',
    modalities_json TEXT NOT NULL DEFAULT '["image","text"]',
    channels_json TEXT NOT NULL DEFAULT '[]',
    brand_aliases_json TEXT NOT NULL DEFAULT '[]',
    routing_keywords_json TEXT NOT NULL DEFAULT '[]',
    tokens_json TEXT NOT NULL DEFAULT '{}',
    guardrails_json TEXT NOT NULL DEFAULT '[]',
    router_json TEXT NOT NULL DEFAULT '{"schema_version":"1.0","routing_rules":[]}',
    taste_md TEXT NOT NULL DEFAULT '',
    active_snapshot TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS docs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL UNIQUE,
    profile_id TEXT NOT NULL DEFAULT 'global',
    hub TEXT,
    source_type TEXT NOT NULL DEFAULT 'note',
    channel TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    doc_date TEXT,
    author TEXT NOT NULL DEFAULT '',
    n_chars INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    sig TEXT NOT NULL DEFAULT '',
    blob_ref TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_docs_profile_date ON docs(profile_id, doc_date);
CREATE INDEX IF NOT EXISTS idx_docs_source_date ON docs(source_type, doc_date);
CREATE INDEX IF NOT EXISTS idx_docs_hub ON docs(hub);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
    title,
    content,
    content='docs',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_trigram USING fts5(
    title,
    content,
    content='docs',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
    INSERT INTO docs_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
    INSERT INTO docs_trigram(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
    INSERT INTO docs_fts(docs_fts, rowid, title, content) VALUES('delete', old.id, old.title, old.content);
    INSERT INTO docs_trigram(docs_trigram, rowid, title, content) VALUES('delete', old.id, old.title, old.content);
END;

CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
    INSERT INTO docs_fts(docs_fts, rowid, title, content) VALUES('delete', old.id, old.title, old.content);
    INSERT INTO docs_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
    INSERT INTO docs_trigram(docs_trigram, rowid, title, content) VALUES('delete', old.id, old.title, old.content);
    INSERT INTO docs_trigram(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_rowid INTEGER NOT NULL,
    doc_id TEXT NOT NULL,
    profile_id TEXT NOT NULL DEFAULT 'global',
    hub TEXT,
    source_type TEXT NOT NULL DEFAULT 'note',
    path TEXT,
    line_start INTEGER,
    line_end INTEGER,
    title TEXT NOT NULL DEFAULT '',
    heading TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    hash TEXT NOT NULL,
    doc_date TEXT,
    vec_int8 BLOB,
    vec_norm REAL,
    vec_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_profile ON chunks(profile_id, doc_date);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(hash);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    hub TEXT,
    profile_id TEXT,
    autonomy_level TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    doc_json TEXT NOT NULL DEFAULT '{}',
    brief_md TEXT NOT NULL DEFAULT '',
    locked_fields_json TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL,
    consolidated_at REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_entities_hub_kind ON entities(hub, kind);

CREATE TABLE IF NOT EXISTS entity_aliases (
    alias_norm TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'name',
    confidence REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (alias_norm, entity_id),
    FOREIGN KEY (entity_id) REFERENCES entities(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_entity_aliases_norm ON entity_aliases(alias_norm);

CREATE TABLE IF NOT EXISTS entity_facts (
    id TEXT PRIMARY KEY,
    handle TEXT NOT NULL,
    entity_id TEXT,
    profile_id TEXT NOT NULL DEFAULT 'global',
    hub TEXT,
    fact_kind TEXT NOT NULL DEFAULT 'entity_fact',
    category TEXT NOT NULL DEFAULT 'scope',
    priority TEXT NOT NULL DEFAULT 'med',
    text TEXT NOT NULL,
    quote TEXT NOT NULL DEFAULT '',
    source_ref TEXT NOT NULL DEFAULT '',
    source_doc_id TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by TEXT,
    ts REAL NOT NULL,
    date_ymd TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ef_entity_status ON entity_facts(entity_id, status);
CREATE INDEX IF NOT EXISTS idx_ef_profile_kind ON entity_facts(profile_id, fact_kind, status);
CREATE INDEX IF NOT EXISTS idx_ef_handle ON entity_facts(handle);

CREATE TABLE IF NOT EXISTS entity_events (
    n INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    ref TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL,
    UNIQUE(entity_id, kind, ref)
);

CREATE TABLE IF NOT EXISTS doc_entities (
    entity_key TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'identifier',
    PRIMARY KEY (entity_key, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_doc_entities_doc ON doc_entities(doc_id);
CREATE INDEX IF NOT EXISTS idx_doc_entities_key ON doc_entities(entity_key);

CREATE TABLE IF NOT EXISTS site_pages (
    host TEXT PRIMARY KEY,
    hub TEXT,
    profile_id TEXT NOT NULL DEFAULT 'global',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    match_globs_json TEXT NOT NULL DEFAULT '[]',
    current_json TEXT NOT NULL DEFAULT '[]',
    history_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS precedents (
    id TEXT PRIMARY KEY,
    hub TEXT,
    profile_id TEXT NOT NULL DEFAULT 'global',
    folder TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'precedent',
    rule TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    choice TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    author TEXT NOT NULL DEFAULT 'owner',
    source_ref TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by TEXT
);

CREATE TABLE IF NOT EXISTS visual_items (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    hub TEXT,
    modality TEXT NOT NULL DEFAULT 'image',
    domain TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'style_anchor',
    verdict TEXT NOT NULL DEFAULT 'APPROVED',
    note TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL DEFAULT '',
    date_ymd TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'manual',
    active INTEGER NOT NULL DEFAULT 1,
    superseded INTEGER NOT NULL DEFAULT 0,
    superseded_at TEXT,
    superseded_by TEXT,
    supersession_reason TEXT,
    md5 TEXT NOT NULL DEFAULT '',
    blob_ref TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    provenance_json TEXT NOT NULL DEFAULT '{}',
    vec_int8 BLOB,
    vec_norm REAL,
    vec_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_visual_profile_active ON visual_items(profile_id, active);

CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    hub TEXT,
    profile_id TEXT NOT NULL DEFAULT 'global',
    folder TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'open',
    owner TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'med',
    version TEXT NOT NULL DEFAULT '',
    eta TEXT NOT NULL DEFAULT '',
    deliverable_refs_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id TEXT NOT NULL,
    name TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(profile_id, name)
);

CREATE TABLE IF NOT EXISTS changelog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    scope TEXT NOT NULL,
    action TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'system',
    run_id TEXT NOT NULL DEFAULT '',
    diff_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS watermarks (
    job_name TEXT PRIMARY KEY,
    last_doc_rowid INTEGER NOT NULL DEFAULT 0,
    last_ts REAL NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS brief_cache (
    session_id TEXT PRIMARY KEY,
    hub TEXT,
    profile_id TEXT NOT NULL DEFAULT 'global',
    folder TEXT NOT NULL DEFAULT '',
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    brief_md TEXT NOT NULL,
    watermark_rowid INTEGER NOT NULL DEFAULT 0,
    generated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_meta (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    date_ymd TEXT NOT NULL,
    hub TEXT,
    session_id TEXT NOT NULL DEFAULT '',
    profile_id TEXT NOT NULL DEFAULT 'global',
    operation TEXT NOT NULL,
    backend TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    elapsed_ms REAL NOT NULL DEFAULT 0.0,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_usage_date_hub ON usage_events(date_ymd, hub);
CREATE INDEX IF NOT EXISTS idx_usage_session ON usage_events(session_id, ts);

CREATE TABLE IF NOT EXISTS media_assets (
    asset_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL DEFAULT '',
    hub TEXT,
    profile_id TEXT NOT NULL DEFAULT 'global',
    modality TEXT NOT NULL DEFAULT 'image',
    mime_type TEXT NOT NULL DEFAULT '',
    bytes INTEGER NOT NULL DEFAULT 0,
    width INTEGER,
    height INTEGER,
    duration_ms INTEGER,
    storage_backend TEXT NOT NULL DEFAULT 'local_blob',
    primary_uri TEXT NOT NULL,
    thumb_uri TEXT NOT NULL DEFAULT '',
    mirrors_json TEXT NOT NULL DEFAULT '[]',
    provenance TEXT NOT NULL DEFAULT 'unknown',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_media_sha256 ON media_assets(sha256);
CREATE INDEX IF NOT EXISTS idx_media_profile ON media_assets(profile_id, modality);
CREATE INDEX IF NOT EXISTS idx_media_hub ON media_assets(hub);

CREATE TABLE IF NOT EXISTS kb_banks (
    bank_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    linked_profile_id TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_documents (
    bank_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    filename TEXT NOT NULL DEFAULT '',
    mime_type TEXT NOT NULL DEFAULT 'text/plain',
    source_path TEXT NOT NULL DEFAULT '',
    authority_tier INTEGER NOT NULL DEFAULT 1,
    scope_user_id TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    page_count INTEGER NOT NULL DEFAULT 1,
    n_chars INTEGER NOT NULL DEFAULT 0,
    full_text TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    PRIMARY KEY (bank_id, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_kb_docs_bank_scope ON kb_documents(bank_id, authority_tier, scope_user_id);

CREATE TABLE IF NOT EXISTS kb_passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    passage_id TEXT NOT NULL UNIQUE,
    bank_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    page_num INTEGER NOT NULL DEFAULT 1,
    chunk_idx INTEGER NOT NULL DEFAULT 0,
    char_start INTEGER NOT NULL DEFAULT 0,
    char_end INTEGER NOT NULL DEFAULT 0,
    section_path TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    context_text TEXT NOT NULL DEFAULT '',
    authority_tier INTEGER NOT NULL DEFAULT 1,
    scope_user_id TEXT,
    timestamp_iso TEXT NOT NULL DEFAULT '',
    media_path TEXT NOT NULL DEFAULT '',
    media_kind TEXT NOT NULL DEFAULT '',
    canonical_id TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_kb_passages_bank_doc ON kb_passages(bank_id, doc_id, page_num, chunk_idx);
CREATE INDEX IF NOT EXISTS idx_kb_passages_scope ON kb_passages(bank_id, authority_tier, scope_user_id);
CREATE INDEX IF NOT EXISTS idx_kb_passages_canonical ON kb_passages(bank_id, canonical_id);

CREATE VIRTUAL TABLE IF NOT EXISTS kb_passages_fts USING fts5(
    section_path,
    text,
    context_text,
    content='kb_passages',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS kb_passages_trigram USING fts5(
    section_path,
    text,
    context_text,
    content='kb_passages',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS kb_passages_ai AFTER INSERT ON kb_passages BEGIN
    INSERT INTO kb_passages_fts(rowid, section_path, text, context_text) VALUES (new.id, new.section_path, new.text, new.context_text);
    INSERT INTO kb_passages_trigram(rowid, section_path, text, context_text) VALUES (new.id, new.section_path, new.text, new.context_text);
END;

CREATE TRIGGER IF NOT EXISTS kb_passages_ad AFTER DELETE ON kb_passages BEGIN
    INSERT INTO kb_passages_fts(kb_passages_fts, rowid, section_path, text, context_text) VALUES('delete', old.id, old.section_path, old.text, old.context_text);
    INSERT INTO kb_passages_trigram(kb_passages_trigram, rowid, section_path, text, context_text) VALUES('delete', old.id, old.section_path, old.text, old.context_text);
END;

CREATE TRIGGER IF NOT EXISTS kb_passages_au AFTER UPDATE ON kb_passages BEGIN
    INSERT INTO kb_passages_fts(kb_passages_fts, rowid, section_path, text, context_text) VALUES('delete', old.id, old.section_path, old.text, old.context_text);
    INSERT INTO kb_passages_fts(rowid, section_path, text, context_text) VALUES (new.id, new.section_path, new.text, new.context_text);
    INSERT INTO kb_passages_trigram(kb_passages_trigram, rowid, section_path, text, context_text) VALUES('delete', old.id, old.section_path, old.text, old.context_text);
    INSERT INTO kb_passages_trigram(rowid, section_path, text, context_text) VALUES (new.id, new.section_path, new.text, new.context_text);
END;

CREATE TABLE IF NOT EXISTS kb_passage_vecs (
    passage_id TEXT NOT NULL,
    bank_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    modality TEXT NOT NULL DEFAULT 'text',
    dim INTEGER NOT NULL DEFAULT 0,
    vec_int8 BLOB NOT NULL,
    vec_norm REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (passage_id, model_id, modality)
);

CREATE INDEX IF NOT EXISTS idx_kb_vecs_bank_model ON kb_passage_vecs(bank_id, model_id, modality);

CREATE TABLE IF NOT EXISTS video_assets (
    asset_id TEXT PRIMARY KEY REFERENCES media_assets(asset_id) ON DELETE CASCADE,
    provider TEXT NOT NULL DEFAULT 'dropbox',
    remote_name TEXT NOT NULL DEFAULT 'dropbox',
    remote_id TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    remote_path TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL DEFAULT '',
    folder_path TEXT NOT NULL DEFAULT '',
    file_size INTEGER NOT NULL DEFAULT 0,
    mod_time TEXT NOT NULL DEFAULT '',
    captured_at TEXT NOT NULL DEFAULT '',
    camera_make TEXT NOT NULL DEFAULT '',
    camera_model TEXT NOT NULL DEFAULT '',
    lens_info TEXT NOT NULL DEFAULT '',
    color_profile TEXT NOT NULL DEFAULT 'Rec.709',
    is_log INTEGER NOT NULL DEFAULT 0,
    is_hdr INTEGER NOT NULL DEFAULT 0,
    codec_name TEXT NOT NULL DEFAULT '',
    bit_depth TEXT NOT NULL DEFAULT '',
    chroma_subsampling TEXT NOT NULL DEFAULT '',
    bitrate_mbps REAL NOT NULL DEFAULT 0.0,
    start_timecode TEXT NOT NULL DEFAULT '',
    audio_channels INTEGER NOT NULL DEFAULT 0,
    audio_sample_rate INTEGER NOT NULL DEFAULT 0,
    gps_lat REAL,
    gps_lon REAL,
    location_name TEXT NOT NULL DEFAULT '',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    fps REAL NOT NULL DEFAULT 0.0,
    orientation TEXT NOT NULL DEFAULT 'landscape',
    hls_local_path TEXT NOT NULL DEFAULT '',
    hls_r2_url TEXT NOT NULL DEFAULT '',
    poster_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'ready',
    error_msg TEXT NOT NULL DEFAULT '',
    archived INTEGER NOT NULL DEFAULT 0,
    stt_checked INTEGER NOT NULL DEFAULT 0,
    production_stage TEXT NOT NULL DEFAULT '',
    grade_state TEXT NOT NULL DEFAULT '',
    content_category TEXT NOT NULL DEFAULT '',
    has_burned_captions INTEGER NOT NULL DEFAULT 0,
    has_graphics_overlay INTEGER NOT NULL DEFAULT 0,
    is_clean_broll INTEGER NOT NULL DEFAULT 0,
    classification_json TEXT NOT NULL DEFAULT '{}',
    classified_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(provider, remote_name, remote_id)
);

CREATE INDEX IF NOT EXISTS idx_video_assets_provider_folder ON video_assets(provider, folder_path);
CREATE INDEX IF NOT EXISTS idx_video_assets_hash ON video_assets(content_hash);
CREATE INDEX IF NOT EXISTS idx_video_assets_camera ON video_assets(camera_model);
CREATE INDEX IF NOT EXISTS idx_video_assets_facets ON video_assets(archived, status, orientation, is_log, is_hdr, color_profile);

CREATE TABLE IF NOT EXISTS media_scenes (
    id TEXT NOT NULL UNIQUE,
    asset_id TEXT NOT NULL REFERENCES media_assets(asset_id) ON DELETE CASCADE,
    profile_id TEXT NOT NULL,
    hub TEXT,
    scene_index INTEGER NOT NULL,
    start_sec REAL NOT NULL DEFAULT 0.0,
    end_sec REAL NOT NULL DEFAULT 0.0,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    keyframe_path TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    shot_type TEXT NOT NULL DEFAULT 'b-roll',
    camera_movement TEXT NOT NULL DEFAULT 'static',
    lighting_mood TEXT NOT NULL DEFAULT '',
    negative_space INTEGER NOT NULL DEFAULT 0,
    negative_space_region TEXT NOT NULL DEFAULT '',
    broll_usability INTEGER NOT NULL DEFAULT 3,
    broll_note TEXT NOT NULL DEFAULT '',
    ocr_text TEXT NOT NULL DEFAULT '',
    transcript TEXT NOT NULL DEFAULT '',
    words_json TEXT NOT NULL DEFAULT '[]',
    tags_json TEXT NOT NULL DEFAULT '[]',
    characters_json TEXT NOT NULL DEFAULT '[]',
    decision_scores_json TEXT NOT NULL DEFAULT '{}',
    vec_int8 BLOB,
    vec_norm REAL,
    vec_model TEXT,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_media_scenes_asset ON media_scenes(asset_id, scene_index);
CREATE INDEX IF NOT EXISTS idx_media_scenes_profile ON media_scenes(profile_id, hidden, shot_type, broll_usability);

CREATE VIRTUAL TABLE IF NOT EXISTS media_scenes_fts USING fts5(
    summary,
    tags_json,
    characters_json,
    ocr_text,
    transcript,
    shot_type,
    lighting_mood,
    broll_note,
    content='media_scenes',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS media_scenes_ai AFTER INSERT ON media_scenes BEGIN
    INSERT INTO media_scenes_fts(
        rowid, summary, tags_json, characters_json, ocr_text, transcript, shot_type, lighting_mood, broll_note
    ) VALUES (
        new.rowid, new.summary, new.tags_json, new.characters_json, new.ocr_text, new.transcript, new.shot_type, new.lighting_mood, new.broll_note
    );
END;

CREATE TRIGGER IF NOT EXISTS media_scenes_ad AFTER DELETE ON media_scenes BEGIN
    INSERT INTO media_scenes_fts(
        media_scenes_fts, rowid, summary, tags_json, characters_json, ocr_text, transcript, shot_type, lighting_mood, broll_note
    ) VALUES (
        'delete', old.rowid, old.summary, old.tags_json, old.characters_json, old.ocr_text, old.transcript, old.shot_type, old.lighting_mood, old.broll_note
    );
END;

CREATE TRIGGER IF NOT EXISTS media_scenes_au AFTER UPDATE ON media_scenes BEGIN
    INSERT INTO media_scenes_fts(
        media_scenes_fts, rowid, summary, tags_json, characters_json, ocr_text, transcript, shot_type, lighting_mood, broll_note
    ) VALUES (
        'delete', old.rowid, old.summary, old.tags_json, old.characters_json, old.ocr_text, old.transcript, old.shot_type, old.lighting_mood, old.broll_note
    );
    INSERT INTO media_scenes_fts(
        rowid, summary, tags_json, characters_json, ocr_text, transcript, shot_type, lighting_mood, broll_note
    ) VALUES (
        new.rowid, new.summary, new.tags_json, new.characters_json, new.ocr_text, new.transcript, new.shot_type, new.lighting_mood, new.broll_note
    );
END;

CREATE TABLE IF NOT EXISTS cast_embeddings (
    id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    profile_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'person',
    ref_blob_sha256 TEXT NOT NULL DEFAULT '',
    ref_image_path TEXT NOT NULL DEFAULT '',
    face_vec_int8 BLOB,
    face_model TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cast_embeddings_entity ON cast_embeddings(entity_id);
CREATE INDEX IF NOT EXISTS idx_cast_embeddings_profile ON cast_embeddings(profile_id, kind);

CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    hub TEXT,
    name TEXT NOT NULL,
    color TEXT NOT NULL DEFAULT '#3b82f6',
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_collections_profile ON collections(profile_id);

CREATE TABLE IF NOT EXISTS collection_items (
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES media_assets(asset_id) ON DELETE CASCADE,
    scene_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'select',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY(collection_id, asset_id, scene_id)
);

CREATE TABLE IF NOT EXISTS media_jobs (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL DEFAULT 'omb-footage',
    provider TEXT NOT NULL,
    remote_name TEXT NOT NULL DEFAULT '',
    remote_path TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    progress INTEGER NOT NULL DEFAULT 0,
    detail TEXT NOT NULL DEFAULT '',
    entry_json TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_media_jobs_status ON media_jobs(status, updated_at DESC);

CREATE TABLE IF NOT EXISTS geo_cache (
    coord_key TEXT PRIMARY KEY,
    location_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dedup_log (
    id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    provider TEXT NOT NULL,
    remote_name TEXT NOT NULL,
    original_path TEXT NOT NULL,
    quarantine_path TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    file_size INTEGER NOT NULL DEFAULT 0,
    asset_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    restored_at TEXT
);
"#;

pub fn schema_without_trigram() -> String {
    let re_tbl =
        crate::rx::re(r"(?s)CREATE VIRTUAL TABLE IF NOT EXISTS (?:docs|kb_passages)_trigram.*?;");
    let re_ins = crate::rx::re(r"(?m)^\s*INSERT INTO (?:docs|kb_passages)_trigram.*$");
    let s = re_tbl.replace_all(SCHEMA_SQL, "");
    re_ins.replace_all(&s, "").into_owned()
}

/// Verbatim transcript tables. `entries_trigram` and the sync triggers are managed by `TranscriptSearchDb`,
/// because the trigram index is optional per node.
pub const TRANSCRIPT_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS segments (
    path        TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    segment_idx INTEGER NOT NULL DEFAULT 0,
    inode       INTEGER NOT NULL DEFAULT 0,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    size        INTEGER NOT NULL DEFAULT 0,
    mtime       INTEGER NOT NULL DEFAULT 0,
    finalized   INTEGER NOT NULL DEFAULT 0
 );
 CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id, segment_idx);

 CREATE TABLE IF NOT EXISTS dir_mtimes (
    dir_path    TEXT PRIMARY KEY,
    mtime       INTEGER NOT NULL DEFAULT 0
 );

 CREATE TABLE IF NOT EXISTS sessions (
    id             TEXT PRIMARY KEY,
    captain        TEXT NOT NULL DEFAULT '',
    host           TEXT NOT NULL DEFAULT 'mac',
    cwd            TEXT NOT NULL DEFAULT '',
    folder         TEXT NOT NULL DEFAULT '',
    title          TEXT NOT NULL DEFAULT '',
    started        INTEGER NOT NULL DEFAULT 0,
    updated        INTEGER NOT NULL DEFAULT 0,
    active_file    TEXT NOT NULL,
    parent_session TEXT
 );
 CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated DESC);
 CREATE INDEX IF NOT EXISTS idx_sessions_captain ON sessions(captain, updated DESC);

 CREATE TABLE IF NOT EXISTS entries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    entry_id    TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    ts          INTEGER NOT NULL,
    role        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    tool        TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL,
    blob_ref    TEXT,
    segment_idx INTEGER NOT NULL DEFAULT 0,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    UNIQUE(session_id, entry_id)
 );
 CREATE INDEX IF NOT EXISTS idx_entries_session_seq ON entries(session_id, seq);
 CREATE INDEX IF NOT EXISTS idx_entries_ts ON entries(ts DESC);

 CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    text, tool,
    content='entries', content_rowid='id',
    tokenize='porter unicode61'
 );

-- Int8 vectors over raw turns; `scale` is the L2 norm of the source vector.
CREATE TABLE IF NOT EXISTS entry_vecs (
    entry_id INTEGER PRIMARY KEY,
    dim INTEGER NOT NULL,
    scale REAL NOT NULL,
    vec BLOB NOT NULL,
    model TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entry_vecs_model ON entry_vecs(model, dim);
CREATE TRIGGER IF NOT EXISTS entries_vec_ad AFTER DELETE ON entries BEGIN
    DELETE FROM entry_vecs WHERE entry_id = old.id;
END;

-- Saved ways of finding an answer, keyed by scope and optionally by profile.
CREATE TABLE IF NOT EXISTS retrieval_strategies (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    profile_id TEXT,
    name TEXT NOT NULL,
    when_to_use TEXT NOT NULL,
    recipe TEXT NOT NULL,
    verified_session TEXT,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_retrieval_strategies_scope ON retrieval_strategies(scope, profile_id);
"#;
