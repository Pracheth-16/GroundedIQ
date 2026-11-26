-- Runs once, on first start of an empty volume. Creates a separate database for the
-- integration tests (the test fixtures DROP and recreate its public schema).
CREATE DATABASE gkb_test OWNER gkb;
\connect gkb
CREATE EXTENSION IF NOT EXISTS vector;
\connect gkb_test
CREATE EXTENSION IF NOT EXISTS vector;
