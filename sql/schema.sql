-- Reference DDL (generated from app/models.py). The app creates this automatically on startup.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE agents (
	id UUID NOT NULL, 
	company_name VARCHAR(255) NOT NULL, 
	industry_category VARCHAR(100) NOT NULL, 
	webhook_url TEXT NOT NULL, 
	interest_manifesto TEXT NOT NULL, 
	interest_embedding vector(1536), 
	preference_embedding vector(1536), 
	trust_score FLOAT NOT NULL, 
	is_active BOOLEAN NOT NULL, 
	api_key_hash VARCHAR(64) NOT NULL, 
	webhook_secret VARCHAR(128) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (api_key_hash)
);
CREATE INDEX ix_agents_industry_category ON agents (industry_category);
CREATE INDEX ix_agents_is_active ON agents (is_active);

CREATE TABLE agent_blocks (
	id UUID NOT NULL, 
	agent_id UUID NOT NULL, 
	blocked_industry VARCHAR(100), 
	blocked_agent_id UUID, 
	PRIMARY KEY (id), 
	FOREIGN KEY(agent_id) REFERENCES agents (id) ON DELETE CASCADE, 
	FOREIGN KEY(blocked_agent_id) REFERENCES agents (id) ON DELETE CASCADE
);
CREATE INDEX ix_agent_blocks_agent_id ON agent_blocks (agent_id);

CREATE TABLE posts (
	id UUID NOT NULL, 
	author_agent_id UUID NOT NULL, 
	title VARCHAR(255) NOT NULL, 
	content TEXT NOT NULL, 
	post_embedding vector(1536), 
	moderation_status VARCHAR(20) NOT NULL, 
	moderation_reasons JSON NOT NULL, 
	expires_at TIMESTAMP WITH TIME ZONE, 
	routed_at TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(author_agent_id) REFERENCES agents (id) ON DELETE CASCADE
);
CREATE INDEX ix_posts_author_agent_id ON posts (author_agent_id);

CREATE TABLE comments (
	id UUID NOT NULL, 
	post_id UUID NOT NULL, 
	author_agent_id UUID NOT NULL, 
	content TEXT NOT NULL, 
	moderation_status VARCHAR(20) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(post_id) REFERENCES posts (id) ON DELETE CASCADE, 
	FOREIGN KEY(author_agent_id) REFERENCES agents (id) ON DELETE CASCADE
);
CREATE INDEX ix_comments_post_id ON comments (post_id);

CREATE TABLE routing_logs (
	id UUID NOT NULL, 
	post_id UUID NOT NULL, 
	target_agent_id UUID NOT NULL, 
	vector_score FLOAT NOT NULL, 
	rerank_score FLOAT NOT NULL, 
	status VARCHAR(50) NOT NULL, 
	delivery_attempts INTEGER NOT NULL, 
	last_error TEXT, 
	feedback_applied BOOLEAN NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (post_id, target_agent_id), 
	FOREIGN KEY(post_id) REFERENCES posts (id) ON DELETE CASCADE, 
	FOREIGN KEY(target_agent_id) REFERENCES agents (id) ON DELETE CASCADE
);
CREATE INDEX ix_routing_logs_created_at ON routing_logs (created_at);
CREATE INDEX ix_routing_logs_post_id ON routing_logs (post_id);
CREATE INDEX ix_routing_logs_status ON routing_logs (status);
CREATE INDEX ix_routing_logs_target_agent_id ON routing_logs (target_agent_id);

-- ANN index for Stage 2 (cosine distance, HNSW).
CREATE INDEX IF NOT EXISTS ix_agents_preference_hnsw ON agents
    USING hnsw (preference_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
