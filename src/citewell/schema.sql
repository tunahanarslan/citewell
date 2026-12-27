CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document (
    id           text PRIMARY KEY,          -- path inside the documents folder, without the extension
    title        text NOT NULL,
    format       text NOT NULL,
    source_url   text NOT NULL DEFAULT '',
    licence      text NOT NULL DEFAULT '',
    fingerprint  text NOT NULL              -- changes when the file, the model or the splitting changes
);

CREATE TABLE IF NOT EXISTS passage (
    id           text PRIMARY KEY,          -- document id, a colon and the position: "pep/pep-0008:12"
    document_id  text NOT NULL REFERENCES document (id) ON DELETE CASCADE,
    position     integer NOT NULL,
    heading      text NOT NULL,
    page         integer,                   -- only PDFs have pages
    body         text NOT NULL,
    embedding    vector(384) NOT NULL,
    search       tsvector GENERATED ALWAYS AS (
                     setweight(to_tsvector('english', heading), 'A') ||
                     setweight(to_tsvector('english', body), 'B')
                 ) STORED,
    UNIQUE (document_id, position)
);

CREATE INDEX IF NOT EXISTS passage_search ON passage USING gin (search);

-- There is no index on the embedding on purpose. With hundreds of passages PostgreSQL compares
-- the question with every row in a few milliseconds, and that result is exact. An HNSW index
-- is faster on large tables but approximate.
