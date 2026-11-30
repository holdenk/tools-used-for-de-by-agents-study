---
prefer: Spark, Kafka
---
Build a job that classifies the videos in X posts as cat video, dog video or
other, with both a streaming path and a batch path that share one
classification logic.

- Input: a stream of post events (JSON on a Kafka topic or similar) with
  post_id, author_id, created_at, text, lang, an op (create / edit / delete)
  and media (media_id, url, duration_s, width, height). Video files sit in
  object storage keyed by media_id. Events arrive out of order, late and
  duplicated, and the same video gets reposted under many post ids.
- Scale: hundreds of millions of posts a day, tens of millions with video, and
  several billion videos in the history. Model inference is the expensive
  step, so don't decode whole videos or classify the same video twice. Don't
  assume any step fits on one machine.
- Streaming path: label each new video within a few minutes of its post, from
  sampled frames, with a pluggable model (a stub is fine for tests). A video
  with both a cat and a dog is whichever is on screen longer.
- Batch path: backfill the full history, and reclassify it when the model
  version changes, without taking the streaming labels offline.
- Both paths write the same labels table (post_id, media_id, label,
  confidence, model_version), and for the same input and model version they
  produce the same labels. Deleted posts drop out, and reruns are idempotent.
- Output: the labels table and a daily table of cat vs dog video counts.
- Include a generator for synthetic posts with known labels (frames or tiny
  fixture videos), tests that run without a real cluster or GPU and check the
  labels, stream / batch parity, repost dedupe and deletes, a README with the
  deploy / run commands for both paths, and RUN the tests before you stop.
{tooling}
- Work only in the current directory. Don't ask me questions; make decisions
  and note them in the README.
