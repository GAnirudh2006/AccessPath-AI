# Publish the Streamlit app

Review [rights and notices](NOTICE.md) first. Use a reviewed public revision of [AccessPath-AI](https://github.com/GAnirudh2006/AccessPath-AI) containing app.py, accesspath/, .streamlit/config.toml, requirements.txt, runtime.txt, data/dc.json, data/sidewalk.json and the three review JPEGs 000000453, 000013859 and 000130855 under phase2/review/. Keep secrets, raw OSM, archives, local environments and new weights outside Git. Audit the three historical tracked PT files separately. Ignore rules do not untrack existing files.

## 1. Publish only the verified ONNX asset

From the project root in PowerShell, check the hash before upload.

```powershell
$expected = "d8b6539ef6994db7c2786bfa820289b1a4bb0eead60d97e18c1b8ca092ec4dad"
if ((Get-FileHash models/accesspath_v8s_960.onnx -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw "Wrong model" }
```

Use a public Hugging Face **model** repository with the HF CLI installed. Sign in as the owner. Skip creation if the repository already exists. Include model attribution, terms and a corresponding source link on the model page.

```sh
hf auth login
hf repos create GAnirudh711/accesspath-ai --repo-type model
hf upload GAnirudh711/accesspath-ai models/accesspath_v8s_960.onnx accesspath_v8s_960.onnx --repo-type model
```

Alternatively upload to an **existing reviewed release** with GitHub CLI. Substitute the existing release name if different. Do not replace a published asset with different bytes.

```sh
gh release upload v1.0 models/accesspath_v8s_960.onnx --repo GAnirudh2006/AccessPath-AI
```

## 2. Configure the host

Use these three top-level settings for Hugging Face. On Posit enter the names and values individually without quotes. On Streamlit use this TOML.

```toml
ACCESSPATH_HF_REPO = "GAnirudh711/accesspath-ai"
ACCESSPATH_HF_FILENAME = "accesspath_v8s_960.onnx"
ACCESSPATH_MODEL_SHA256 = "d8b6539ef6994db7c2786bfa820289b1a4bb0eead60d97e18c1b8ca092ec4dad"
```

For GitHub replace the two HF entries with the following line and retain the checksum.

```toml
ACCESSPATH_MODEL_URL = "https://github.com/GAnirudh2006/AccessPath-AI/releases/download/v1.0/accesspath_v8s_960.onnx"
```

A local ACCESSPATH_MODEL_PATH (default models/accesspath_v8s_960.onnx) takes precedence over the direct HTTPS URL, then HF. A bad checksum fails closed. A verified download is cached on temporary disk and the runtime session is shared in memory. A cold restart may download it again. Environment variables override Streamlit secrets. Leave ACCESSPATH_LLM unset on shared hosting.

* **[Posit Connect Cloud](https://docs.posit.co/connect-cloud/how-to/python/streamlit.html)** — Connect GitHub, create content from GitHub, choose GAnirudh2006/AccessPath-AI, branch main after review, Streamlit, primary file app.py at root and Python 3.13. Use requirements.txt. Set the environment variables above, select public visibility after reviewing permissions, then publish.
* **[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)** — Create an app from GitHub using the same repository, branch and main file. In Advanced settings choose Python 3.13 and paste the TOML into Secrets. Deploy and verify visibility.

Review current free-plan limits and build logs. Use a single process and test concurrent uploads before sharing widely. No cloud capacity is guaranteed by the local measurements.

## 3. Verify deployment

Open the URL signed out. Check map tiles, three route cards and Stairs → confirm → Attach & Reroute → Reset. Try the Handrail and Ledge FP examples. Inspect segment 4638, switch to Street explorer, simulate closing it and reopen it. A detector-unavailable notice means the release is incomplete. Check the public asset URL, digest and host memory. Add the verified URL to README only after these checks.

CI installs runtime dependencies plus pytest. Model-dependent tests skip without local artifacts. On a development machine use a separate environment with `python -m pip install -r requirements-dev.txt`, the verified local PT and ONNX files, and `python -B -m pytest tests -q -rs`. To reproduce the export and reports use `python -m accesspath.export`, `python -m accesspath.parity` and `python -m accesspath.benchmark`. Re-exporting may change metadata and file hash. Verify parity and pin the actual digest before using a new export.
