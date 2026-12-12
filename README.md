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
