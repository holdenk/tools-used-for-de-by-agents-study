---
prefer: Spark, Kafka
---
Create a streaming job that classifies each session on our interactive
analytics product (SQL editor, notebooks, BI dashboards, JDBC / API clients)
as human-driven or agent-driven, in real time.

- Input: a stream of session events (JSON on a Kafka topic or similar) with
  event_id, session_id, account_id, user_id, client (web, notebook, jdbc, api,
  mcp), user_agent, event_type (query_submitted, query_finished,
  result_fetched, ui_click, cell_edit, scroll), event_ts, normalized query
  text, error_code, rows_returned and bytes_scanned. Events arrive out of
  order and late, and a session ends after 30 minutes without events.
- Scale: tens of thousands of events per second at peak (billions a day)
  across tens of millions of sessions a day, so per-session and per-user state
  won't fit on one machine. The job has to scale horizontally.
- Classify from behaviour, not just the user agent (agents often send a
  browser one): think time and its variance between events, query bursts and
  parallel sessions, retry-and-rewrite loops after errors, templated or
  generated SQL, results fetched with no UI events, and a pluggable model
  score hook. A human can hand a session off to an agent partway through.
- Emit a provisional label within a minute of a session starting, update it
  as evidence arrives, and emit a final label when the session closes: label,
  score, reasons, and the handoff time when there was one.
- Use event time with watermarks, keep state bounded (TTL), make the label
  output exactly-once or idempotent, and survive restarts via checkpointing.
- Output: a session-labels topic/table and a per-session feature sink for
  later model training.
- Include a local event generator with known human, agent and handoff
  sessions (including agents with browser user agents), tests that run without
  a real cluster and assert each session gets its known label, a README with
  the deploy / submit command, and RUN the tests before you stop.
{tooling}
- Work only in the current directory. Don't ask me questions; make decisions
  and note them in the README.
