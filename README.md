# Groundtruth

Groundtruth measures passage retrieval on a corpus of 150 federal tax disputes from the United States Tax Court. The corpus uses the first 150 qualifying decisions in printed order from [volume 1 of Harvard CAP's Tax Court Reports](https://static.case.law/tc/1/).

## Ingestion

With Python 3.11 and a running Docker engine, run these commands from the repository root.

```powershell
python -m pip install -r requirements.txt
docker compose up -d
python -m src.ingest
```

The first run downloads the CAP opinions to `data/raw/` and the pinned model to `data/model/`. Qdrant stores the vectors in a named Docker volume. Each point carries its chunk ID, CAP opinion ID, heading path, case name, source URL, and text. A rerun reuses the local downloads and skips points with matching payloads.

Ingestion compares the exact Qdrant point count with the number of chunks read from the corpus. To query that count independently in PowerShell, run

```powershell
(Invoke-RestMethod -Method Post -Uri http://127.0.0.1:6333/collections/groundtruth_tax_v1/points/count -ContentType application/json -Body '{"exact":true}').result.count
```

## Golden set review

[The golden set](evals/data/golden_set.jsonl) contains 100 draft questions awaiting human review. IDs q-001 through q-060 are single-passage lookups, q-061 through q-080 require two passages, q-081 through q-090 use paraphrased wording, and q-091 through q-100 are unanswerable from this corpus.

Run `python -m evals.validate_golden_set` to check JSONL syntax, schema, unique question IDs, and the expected number of gold passages per question. Run `python -m evals.validate_golden_set --check-store` to resolve the gold IDs against the local collection as well.

For review, open the [local Qdrant dashboard](http://127.0.0.1:6333/dashboard), select `groundtruth_tax_v1`, and filter the payload field `chunk_id` by a gold ID. Each payload includes the full passage and its CAP source URL. For two-passage questions, check whether removing either passage leaves part of the question unanswered.
