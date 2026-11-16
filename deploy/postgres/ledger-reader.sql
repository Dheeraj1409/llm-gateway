-- Grafana's login to Postgres: it reads the ledger and the apps' budgets, nothing else (not the
-- key hashes in app_keys), and can't write. Run after `alembic upgrade head` (it grants on the
-- tables), as the database owner:
--   docker compose exec -T postgres psql -U gateway -d gateway < deploy/postgres/ledger-reader.sql
-- The password is the local dev one from docker-compose.yml; a real deploy sets its own.
DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ledger_reader') THEN
    CREATE ROLE ledger_reader LOGIN PASSWORD 'ledger_reader';
  END IF;
END
$$;

ALTER ROLE ledger_reader SET default_transaction_read_only = on;
-- A dashboard query over a long range must not hold a connection the gateway needs.
ALTER ROLE ledger_reader SET statement_timeout = '10s';
ALTER ROLE ledger_reader CONNECTION LIMIT 5;

GRANT CONNECT ON DATABASE gateway TO ledger_reader;
GRANT USAGE ON SCHEMA public TO ledger_reader;
GRANT SELECT ON apps, usage_daily TO ledger_reader;
