-- AI Interview Copilot - Phase 2 Database Schema
-- Postgres + pgvector for durable storage and RAG

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================================
-- Sessions Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS sessions (
    session_id VARCHAR(36) PRIMARY KEY,
    meeting_id TEXT,
    meeting_uuid TEXT,
    job_description TEXT,
    resume_text TEXT,
    mandatory_hr_questions JSONB DEFAULT '[]'::jsonb,
    company_guidelines TEXT,
    participants JSONB DEFAULT '[]'::jsonb,
    metadata JSONB DEFAULT '{}'::jsonb,
    status VARCHAR(20) DEFAULT 'CREATED',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    connected_at TIMESTAMPTZ,
    streaming_started_at TIMESTAMPTZ,
    ended_at TIMESTAMPTZ
);

ALTER TABLE sessions ADD COLUMN IF NOT EXISTS meeting_id TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS meeting_uuid TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS participants JSONB DEFAULT '[]'::jsonb;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS metadata JSONB DEFAULT '{}'::jsonb;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS connected_at TIMESTAMPTZ;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS streaming_started_at TIMESTAMPTZ;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS failure_reason TEXT;

CREATE TABLE IF NOT EXISTS participants (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    participant_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    role VARCHAR(20) NOT NULL CHECK (role IN ('candidate', 'recruiter', 'bot', 'unknown')),
    zoom_user_id TEXT,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(session_id, participant_id)
);

ALTER TABLE participants ADD COLUMN IF NOT EXISTS display_name TEXT;
ALTER TABLE participants ADD COLUMN IF NOT EXISTS zoom_user_id TEXT;
DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_name = 'participants'
          AND column_name = 'name'
    ) THEN
        EXECUTE 'UPDATE participants
                 SET display_name = COALESCE(display_name, name, participant_id, ''Unknown'')
                 WHERE display_name IS NULL';
    ELSE
        UPDATE participants
        SET display_name = COALESCE(display_name, participant_id, 'Unknown')
        WHERE display_name IS NULL;
    END IF;
END $$;

-- ============================================================================
-- Transcript Chunks Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS transcript_chunks (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    speaker VARCHAR(20) NOT NULL CHECK (speaker IN ('candidate', 'recruiter', 'bot', 'unknown')),
    speaker_id TEXT,
    speaker_name TEXT,
    role VARCHAR(20) CHECK (role IN ('candidate', 'recruiter', 'bot', 'unknown')),
    text TEXT NOT NULL,
    sequence_no INTEGER NOT NULL,
    start_seconds DOUBLE PRECISION,
    end_seconds DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    is_final BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    embedding vector(1536),  -- OpenAI ada-002 dimension, adjust for your embedding model
    UNIQUE(session_id, sequence_no)
);

ALTER TABLE transcript_chunks DROP CONSTRAINT IF EXISTS transcript_chunks_speaker_check;
ALTER TABLE transcript_chunks ADD CONSTRAINT transcript_chunks_speaker_check CHECK (speaker IN ('candidate', 'recruiter', 'bot', 'unknown'));
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS speaker_id TEXT;
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS speaker_name TEXT;
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS role VARCHAR(20);
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS start_seconds DOUBLE PRECISION;
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS end_seconds DOUBLE PRECISION;
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION;
ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS is_final BOOLEAN DEFAULT TRUE;

CREATE INDEX idx_transcript_session ON transcript_chunks(session_id);
CREATE INDEX idx_transcript_created ON transcript_chunks(created_at DESC);

-- ============================================================================
-- Interview Notes Table
-- ============================================================================
CREATE TYPE note_category AS ENUM ('strength', 'concern', 'general', 'competency');

CREATE TABLE IF NOT EXISTS interview_notes (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    category note_category NOT NULL,
    content TEXT NOT NULL,
    source_agent VARCHAR(50) NOT NULL,
    related_chunk_id INTEGER REFERENCES transcript_chunks(id),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_notes_session ON interview_notes(session_id);
CREATE INDEX idx_notes_category ON interview_notes(category);

-- ============================================================================
-- Asked Questions Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS asked_questions (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    asked_at TIMESTAMPTZ DEFAULT NOW(),
    was_mandatory BOOLEAN DEFAULT FALSE
);

CREATE INDEX idx_questions_session ON asked_questions(session_id);

-- ============================================================================
-- Agent Outputs Table (audit log)
-- ============================================================================
CREATE TABLE IF NOT EXISTS agent_outputs (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    agent_name VARCHAR(50) NOT NULL,
    payload JSONB NOT NULL,
    latency_ms INTEGER,
    model_used VARCHAR(100),
    cached BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_agent_outputs_session ON agent_outputs(session_id);
CREATE INDEX idx_agent_outputs_agent ON agent_outputs(agent_name);

-- ============================================================================
-- Document Embeddings Table (for RAG)
-- ============================================================================
CREATE TABLE IF NOT EXISTS document_embeddings (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    doc_type VARCHAR(20) NOT NULL CHECK (doc_type IN ('job_description', 'resume', 'question_bank', 'company_guidelines')),
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding vector(1536),
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(session_id, doc_type, chunk_index)
);

CREATE INDEX idx_embeddings_session ON document_embeddings(session_id);
CREATE INDEX idx_embeddings_type ON document_embeddings(doc_type);

-- Create vector similarity search index (HNSW for approximate nearest neighbor)
CREATE INDEX idx_embeddings_vector ON document_embeddings 
USING hnsw (embedding vector_cosine_ops);

-- ============================================================================
-- Skill Scores Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS skill_scores (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    skill_name VARCHAR(100) NOT NULL,
    score DECIMAL(3,2) CHECK (score >= 0 AND score <= 1),
    evidence TEXT,
    confidence DECIMAL(3,2) CHECK (confidence >= 0 AND confidence <= 1),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(session_id, skill_name)
);

CREATE INDEX idx_skills_session ON skill_scores(session_id);

-- ============================================================================
-- Timeline Events Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS timeline_events (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    event_type VARCHAR(50) NOT NULL,
    title VARCHAR(200) NOT NULL,
    description TEXT,
    event_timestamp TIMESTAMPTZ,
    severity VARCHAR(20) CHECK (severity IN ('info', 'warning', 'critical')),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_timeline_session ON timeline_events(session_id);
CREATE INDEX idx_timeline_timestamp ON timeline_events(event_timestamp DESC);

-- ============================================================================
-- Recommendations Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS recommendations (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    recommendation_type VARCHAR(50) NOT NULL,
    title VARCHAR(200) NOT NULL,
    rationale TEXT,
    priority INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_recommendations_session ON recommendations(session_id);

-- ============================================================================
-- Final Reports Table
-- ============================================================================
CREATE TABLE IF NOT EXISTS reports (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    json_report JSONB NOT NULL,
    markdown_report TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(session_id)
);

-- ============================================================================
-- Function to update timestamps
-- ============================================================================
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_sessions_updated_at
    BEFORE UPDATE ON sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_skill_scores_updated_at
    BEFORE UPDATE ON skill_scores
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- Vector similarity search function
-- ============================================================================
CREATE OR REPLACE FUNCTION search_similar_documents(
    query_embedding vector(1536),
    target_session_id VARCHAR(36),
    match_count INTEGER DEFAULT 5,
    filter_doc_type VARCHAR(20) DEFAULT NULL
)
RETURNS TABLE (
    id INTEGER,
    doc_type VARCHAR(20),
    content TEXT,
    similarity FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        de.id,
        de.doc_type,
        de.content,
        1 - (de.embedding <=> query_embedding) AS similarity
    FROM document_embeddings de
    WHERE de.session_id = target_session_id
      AND (filter_doc_type IS NULL OR de.doc_type = filter_doc_type)
    ORDER BY de.embedding <=> query_embedding
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;
