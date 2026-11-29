# PartLens AI

## Project overview

PartLens helps customers identify bathroom spare parts from a description or photo. Similar-looking parts can have different fittings, and customers often lack a model number. The app asks clarifying questions, retrieves catalogue candidates, and explains what still needs checking before purchase.

## Live demo

[Try PartLens AI on Railway](https://partlens-ai-production.up.railway.app/)

## Key features

- **Conversational AI and session memory** keep symptoms, measurements and the selected product in context.
- **Product RAG** searches 44 catalogue records. A separate **technical knowledge RAG** retrieves reviewed troubleshooting and measurement guidance with source links.
- **CLIP image matching** ranks visually similar parts using CPU inference.
- **Compatibility safeguards** separate visual similarity from verified fit and rule out candidates with conflicting verified dimensions.
- **Specialist handover** generates a copyable summary. The local prototype supports consent-based SQLite tickets and a separate staff dashboard for human review.

## How it works

```mermaid
flowchart LR
    A[Customer text or photo] --> B[Intent and conversation state]
    B --> C[Catalogue and knowledge retrieval]
    B --> D[CLIP photo matching]
    C --> E[Evidence and fit checks]
    D --> E
    E --> F[Recommendations and next steps]
    F --> G[Specialist summary or local review]
```

## Screenshots

![Live PartLens results showing three handheld shower-head candidates with product IDs and fit guidance](docs/catalogue-recommendations.jpg)

*Live catalogue results for a fictional replacement enquiry.*

## Technology stack

**Python · Streamlit · OpenAI `gpt-4o-mini` and `text-embedding-3-small` · Pydantic · CLIP · CPU PyTorch · SQLite · Docker · Railway**

## Testing and results

| Check | Result |
|---|---|
| Automated suite | **67 passed** |
| Image retrieval | **44/44** catalogue photos ranked their own product first. All **four unrelated controls** returned no match. |
| Linux Docker | Build succeeded. Streamlit returned HTTP 200 in **3.32 seconds**. |
| Railway | Deployment verified in a browser. Live chat, retrieval, product images, CLIP, selection, fit warnings and specialist summaries worked. |

## Security and limitations

- **Public ticketing is disabled.** The staff dashboard is local-only. Credentials, private uploads, logs and databases stay outside the release.
- The demo catalogue lacks manufacturer-verified fitting specifications. Conversational selection occasionally needs a retry using the displayed product ID.
- The image benchmark reused indexed photos and used a small negative set. Accuracy on independent customer photos remains unverified, and visually similar parts can remain ambiguous.
- **Allow memory headroom above 2 GiB.** Cold CLIP initialisation reached the **2 GiB** limit in local Docker testing. Railway memory and concurrency requirements remain unverified.

## Local setup

Use Python 3.12. Run from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-image.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `OPENAI_API_KEY` in the ignored `.env` file for live chat and text embeddings.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
.\.venv\Scripts\python.exe -m unittest discover -v
```

The first photo search downloads the CLIP checkpoint and builds a local catalogue embedding cache.

For optional staff review, set `$env:PARTLENS_ENABLE_TICKETS='1'` in both terminals. Restart the customer app in one and run the following in the other. Use fictional contact details. Photo storage requires separate consent.

```powershell
.\.venv\Scripts\python.exe -m streamlit run staff.py --server.address 127.0.0.1 --server.port 8502
```

## Future development

Integrate a business catalogue and manufacturer-verified fitting data. Improve conversational memory, add authenticated specialist access and retention controls, and optimise cold starts and concurrent photo searches using measured performance.
