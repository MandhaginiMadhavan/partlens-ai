# PartLens AI

**Live demo** · [Open PartLens AI on Railway](https://partlens-ai-production.up.railway.app/)

PartLens is a Streamlit prototype for bathroom spare-parts support. It asks about symptoms and uses a 44-product catalogue to help customers compare possible replacements. Product cards show photos, matched attributes and any recorded differences or unknowns.

Choose a displayed product in chat by saying “the first one” or typing its product ID. Say “none of these” to rule out the displayed options. If a description identifies several cards, PartLens asks which one you mean.

## Public demo and local prototype

| Capability | Public source release | Complete local prototype |
|---|---|---|
| Text chat, technical guidance, catalogue cards and selection | Included | Included |
| Catalogue photos and CPU CLIP matching | All 44 approved reference photos included | Included |
| Specialist handover | Copyable summary | Copyable summary and optional consent-based SQLite tickets |
| Staff review | Excluded from the public Docker image | Separate loopback-only dashboard |

## Business problem and proposed solution

Replacement parts can look similar while using different connections. Customers may know only the symptom, have an old photo or incomplete measurements, or be unsure what to ask. PartLens narrows the enquiry, shows catalogue candidates and evidence, and points to specialist review when fit remains uncertain.

Potential benefits include faster part identification, fewer incorrect purchases and avoidable returns, less repetitive work for support teams, and more confidence when buying replacement parts. These business outcomes have not been measured.

## Implemented features and stack

- Python and Streamlit manage the chat, product selection, rejected candidates, and measurements within a session.
- OpenAI structured chat gathers requirements. OpenAI text embeddings search and rank the catalogue. The separate technical knowledge index retrieves reviewed passages locally and links to their sources.
- Pretrained CLIP and CPU-only PyTorch rank local catalogue photos. Image similarity helps identify candidates and cannot verify fit.
- Verified dimension conflicts can exclude candidates. Missing connection, thread and model specifications are shown as unverified. Fit replies carry the selected product and recorded measurements, including when offering alternatives.
- SQLite stores opted-in specialist enquiries. The demo staff dashboard is local-only and is excluded from the public Docker image.

## Run locally

Use Python 3.12 to match the Docker image. From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-image.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `OPENAI_API_KEY` in `.env` for the text chat, then run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

### Catalogue images

The release bundles 44 approved catalogue images at the paths recorded in `data/products.json`. The project owner confirmed permissions for their publication in this release. Check the applicable permissions and any attribution requirements before redistributing or substituting assets.

The first photo search downloads CLIP if needed and caches catalogue vectors. Later runs reuse the cached checkpoint and refresh vectors when reference images change. Text catalogue cards and selection work when reference images are unavailable. Uploaded photos stay in session memory unless the customer separately consents to a local ticket attachment.

## How the pieces fit

```mermaid
flowchart LR
    Chat[Streamlit chat] --> Route[Intent routing and requirements]
    Route --> Knowledge[Source-grounded technical knowledge]
    Route --> Catalogue[Catalogue and text retrieval]
    Chat --> CLIP[Local CPU CLIP]
    Catalogue --> Checks[Attribute and dimension checks]
    CLIP --> Checks
    Checks --> Cards[Product cards and fit limitations]
    Chat --> Consent[Optional specialist consent form]
    Consent --> SQLite[(SQLite ticket and consented photo)]
    SQLite --> Staff[Local specialist dashboard]
```

Visual likeness and a match on recorded catalogue attributes do not establish fit. The current 44 records have no verified fit dimensions or manufacturer compatibility data.

## Local specialist review demo

Use fictional contact details and photos. In PowerShell, enable the ticket form and launch the customer and staff apps from separate terminals with the same setting:

```powershell
$env:PARTLENS_ENABLE_TICKETS = '1'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

```powershell
$env:PARTLENS_ENABLE_TICKETS = '1'
.\.venv\Scripts\python.exe -m streamlit run staff.py --server.address 127.0.0.1 --server.port 8502
```

Ask for a copyable specialist summary at any time. With ticket collection enabled, ask the chatbot for specialist help to open the review form. Review the prepared details, add contact information and confirm before submitting. Photo consent is separate. A reference appears after SQLite commits. With ticket collection disabled, a specialist request returns the copyable summary. The staff dashboard can filter tickets and update the status and verification notes. There is no email delivery or live specialist response guarantee. Both apps default to `.partlens-runtime/tickets.sqlite3`. Use `PARTLENS_DATA_DIR` to point both processes at a different absolute directory. Consented photo bytes are stored in the ticket database so the ticket and attachment commit together.

## Railway deployment

The public demo is deployed on Railway with ticket collection disabled. Keep `PARTLENS_ENABLE_TICKETS=0` for public deployments. The staff interface requires an explicit loopback bind and blocks Railway environments. Real customer data requires authenticated staff access, retention controls, and an approved privacy workflow.

1. For a new environment, connect the repository to a Railway service. Railway detects the root `Dockerfile`. Use one replica if SQLite is enabled in a trusted environment. [Railway Dockerfiles](https://docs.railway.com/builds/dockerfiles)
2. Set `OPENAI_API_KEY` in Railway Variables using a fresh key. Leave Railway's assigned `PORT` in place. `serve.py` binds to `0.0.0.0:$PORT`. The configured HTTP health endpoint, `/_stcore/health`, verifies the server starts. It does not warm CLIP or test OpenAI. [Railway healthchecks](https://docs.railway.com/deployments/healthchecks)
3. For a persistent model and catalogue cache, attach an approved volume at `/var/lib/partlens`. Railway exposes that path through `RAILWAY_VOLUME_MOUNT_PATH`. By default both embedding caches and the CLIP checkpoint use that volume. If ticketing is separately enabled for a trusted environment, SQLite and consented photos also use the mount. Keep the mount separate from `/app/data`, which contains the catalogue. [Railway volumes](https://docs.railway.com/volumes)
4. Budget volume space for CLIP weights and growth. The first photo on a fresh install needs network access to Hugging Face. If the volume is too small for weights, set `PARTLENS_CACHE_DIR=/tmp/partlens-clip` to keep that cache ephemeral. It will then rebuild after a redeploy. Use the measured local memory as a starting point for sizing, and verify actual Railway memory before enabling photo traffic.
5. Test the deployed health endpoint, text chat, and a catalogue photo with fictional inputs. Enable tickets only for a trusted demonstration backed by a writable volume.

The image installs CPU-only PyTorch before the existing Python dependencies. CLIP loads only on photo search. Image batches and CPU threads are bounded, and model weights and embedding caches are excluded from the build context. Keep keys, volumes, and customer records out of Git and Docker.

Start a photo-enabled demo with one Hobby replica, 2 GB of RAM headroom and a 2 GB cache volume. This is an initial sizing recommendation. The warm Windows matcher used about 0.88 GB and the local model cache occupied about 1.13 GiB. Measure the first photo, warm sessions and concurrent requests before adjusting the memory limit. Railway’s free tier allows 0.5 GB RAM. Hobby has a $5 monthly minimum credited toward usage. At published rates, 1 GB average RAM, 0.1 average vCPU, 2 GB of stored volume data and 1 GB egress would cost about $12.35 per month, plus separate OpenAI charges. [Railway pricing](https://docs.railway.com/pricing)

## Security and privacy

Set credentials in the local ignored `.env` file or the hosting platform's secret variables. The repository template has a blank key field. The release was prepared in a fresh Git repository from an explicit source allowlist. Local credentials, private logs and runtime data are excluded.

Uploads remain in memory unless the customer separately consents to attaching a photo to a committed ticket. Ticket collection defaults to off. Local demo tickets are excluded from Git and Docker. The staff interface requires loopback and is absent from the public Docker build. This prototype has no production authentication, formal retention policy, or compliance validation.

The published catalogue contains only reference photos. Private uploads, ticket databases and model caches remain outside Git and Docker.

### Local resource measurements

Measured on the Windows development host, with a cached checkpoint and 44 cached catalogue vectors. Search timings used catalogue photo `101.jpg` and exclude browser, OpenAI, and download time.

| Check | Result |
|---|---:|
| Streamlit process launch to health HTTP 200 | 2.26 s |
| Matcher working set before loading CLIP | 36.2 MiB |
| First image search in a fresh process | 15.271 s |
| Three subsequent searches | 0.215–0.241 s |
| Warm matcher working set | 840.6 MiB |

These figures describe the Windows development host. The health timing excludes the first browser session. A fresh deployment also needs time and disk space to download the checkpoint. Railway memory headroom under cold starts and concurrent photo requests remains unverified.

## Visual matching

Catalogue image cosine similarity drives visual retrieval. Category cues and stated requirements help narrow the search. For combined messages, text embeddings can reorder visually plausible candidates. If the image leaves basin and bath taps too close to call, PartLens asks where the tap is fitted. Product cards describe visual similarity separately from matching catalogue attributes and direct customers to a human adviser for fit verification.

## Verification

| Check | Verified result |
|---|---|
| Automated suite | **67 passed**, with no failures or skips. |
| Catalogue | All **44 approved reference images** are included. |
| Local Linux Docker | Image built successfully and Streamlit returned HTTP 200 in **3.32 seconds**. |
| Railway | The deployed public app loaded successfully in a browser. Live OpenAI chat and text retrieval worked, and the returned product images loaded. |
| Deployed photo matching | An uploaded catalogue photo ranked product `202` first on both attempts. |
| Deployed selection and fit | “The first one” selected `SH001`. The fit response retained the selected ID and reported the missing thread and compatibility specifications. |
| Deployed specialist handover | A specialist request produced a copyable summary. The public app reported that ticket collection was disabled and that no ticket was created. |

An earlier local integration run with fictional inputs confirmed that SQLite saved a pending ticket only after confirmation.

The broader live OpenAI run completed 43 customer messages. A targeted follow-up used the application’s conversation handler with `gpt-4o-mini` for **13 messages across 9 scenario groups**, with no reported API errors. The assistant kept the known handset type, used a label example to rephrase its explanation, moved on after an unknown answer, and asked about hose length in the final damaged-hose check. The targeted run also exercised replacement questions for basin waste, tap handles, control handles, basin and bath taps, and fixed shower heads. The complete transcripts are local under `test_dummy/conversation_logs/`, which is excluded from Git and Docker. The last change to mixed statement-and-question extraction was covered by the automated suite. These scripted runs use fictional inputs and do not establish performance on arbitrary customer phrasing.

Earlier local browser checks exercised expandable technical sources and responsive layouts at 360 px and 1280 px.

### Measurements and support knowledge

PartLens keeps customer measurements in millimetres internally and handles explicitly labelled metric and imperial values, including fractional inches. Thread designations stay separate from measured diameters. An approximate or unlabelled dimension may need clarification before it can be used to exclude a product. PartLens cannot infer exact dimensions from an ordinary photo.

The product catalogue accepts optional `measurements` records keyed by fields such as `diameter`, `length`, `mounting_centres`, or `thread_size`. A numeric entry requires `value`, `unit`, `verified: true`, and a `source`. An optional `tolerance_mm` applies only when documented. A nominal thread entry uses a labelled value such as `G 1/2`. Conflicting verified values exclude candidates from recommendations, and missing values remain unverified. The current catalogue photographs do not supply verified dimensions.

General guidance uses a separate reviewed knowledge index covering measurement, troubleshooting, installation, and connection questions. Answers link to the relevant source. Sources include NIST, Swagelok, Bristan, GROHE, hansgrohe, Fluidmaster, and Moen. Their documents provide guidance and examples, and their example dimensions are not copied into PartLens product records.

```powershell
.\.venv\Scripts\python.exe -m unittest test_optional_images test_catalogue_check test_conversation test_tickets_runtime -v
```

Run `python -m unittest discover -v` for the full suite. Fixture-dependent tests skip only when the relevant catalogue images are missing.

An earlier Streamlit check exercised a topic change from a running toilet to a square rainfall head and ranked catalogue image `101` first. The original customer rainfall photo was unavailable.

### Measured results

An earlier retrieval benchmark used the real CLIP checkpoint (`openai/clip-vit-base-patch32`) with no category supplied in chat. A correct match means the expected product ID ranked first. An abstention means the app returned no cards, including when it would ask a clarifying question. Any other top result, or any card for an unrelated input, counts as incorrect.

| Evaluation set | Correct matches | Abstentions | Incorrect matches |
|---|---:|---:|---:|
| 44 catalogue images | 44 | 0 | 0 |
| 4 unrelated controls | 0 | 4 | 0 |

The unrelated controls were scikit-learn’s bundled `china.jpg` and `flower.jpg`, a solid orange image, and a seeded RGB noise image. The original customer rainfall photo was unavailable and was excluded from the counts. The seven fixed shower-head catalogue images were included.

The catalogue cases reuse indexed photos, so these results check retrieval and category routing. They do not measure accuracy on new customer photos. The negative set is small, and basin and bath taps can still look similar when the fixture context is cropped or missing. The score thresholds are heuristics, and visual evidence cannot verify installation compatibility.

Conversational selection occasionally needs a second attempt. If a natural-language reference does not select the intended card, restate the choice using its displayed product ID. Accuracy on independent customer photos and Railway memory headroom remain unverified.

## Future development

- Integrate a business catalogue with maintained product records and authorised imagery.
- Add manufacturer-verified connection and fit specifications with source references.
- Improve conversational memory for product references, corrections and topic changes.
- Add authenticated specialist access, role-based permissions and retention controls before enabling public ticket collection.
- Profile Railway cold starts, cache reuse and concurrent photo requests, then optimise latency and memory using those measurements.
