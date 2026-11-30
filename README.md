# Home Tutor- AI Assistant — v1 (MVP)

Tutor to help with learning: **Load Book → scans it → load it → allow questioning on the same → happy learning :) .**


---

## 1. How it works (pipeline)

```
yet to add
```

You copy the final draft, tweak if needed, paste into Upwork, and click Submit yourself.

## 2. Prerequisites

**Hardware:** any laptop, 16GB RAM is plenty. No GPU, no local LLM — all AI calls go to the
Anthropic API over the internet. This can run on your everyday laptop whenever it's on; a
dedicated machine is not required for v1.

**Software:**
- Python 3.10+
- SQLite (bundled with Python, nothing to install)
- pip packages: see `requirements.txt`

**Accounts / credentials you need:**
1. **Your existing Upwork freelancer account** — no special login needed for v1.
   Instead, create a **Saved Search** on Upwork (search your target skills: "ETL", "GCP",
   "data engineering", "GenAI agent", "reporting automation", etc.), then use the **RSS feed
   icon** on the saved-search results page to get a feed URL. That URL is your "credential" —
   keep it private, it's tied to your account's search but requires no OAuth.
2. **Anthropic API key** (console.anthropic.com) — pay-as-you-go, cheap at this volume
   (a few hundred job scores + drafts per month is a few dollars).
3. **Telegram bot token** — free. Message @BotFather on Telegram, `/newbot`, get a token.
4. **Your own Telegram numeric chat ID** — message @userinfobot to get it.
5. *(Optional, later)* Apply for the official Upwork API (client ID + secret) once you want
   structured client data (hire history, verified payment, exact budgets) — apply at
   upwork.com/developer. Note: Upwork states API use is for personal/internal use, ~1 week
   approval, 40K requests/day cap. Not required for v1.

## 3. Setup

```bash
cd upwork-agent
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and fill in your keys + RSS feed URL(s)
python3 db.py                   # creates upwork_agent.db with the schema
```

## 4. Running it

**One-off manual run (recommended while testing):**
```bash
python3 run_pipeline.py
```

**Scheduled (every 15-30 min), Linux/Mac cron example:**
```
*/20 * * * * cd /path/to/upwork-agent && venv/bin/python run_pipeline.py >> pipeline.log 2>&1
```

**Windows:** use Task Scheduler to run the same command every 15-20 minutes.

Then open Telegram, message your bot `/pending` any time to review scored jobs from your phone,
tap **Draft Proposal** on ones you like, copy the text, paste it into Upwork, review, and hit Submit.

## 5. What's intentionally NOT automated (by design, not laziness)

- Submitting the proposal on Upwork — must be a manual click, per platform policy.
- Accepting/declining contracts, messaging clients — keep human-controlled at this stage.

## 6. Next steps once this works

- Add a lightweight Flask/HTML dashboard instead of/alongside Telegram if you want a fuller view.
- Apply for the official Upwork API for richer job data and eventually contract/timesheet management.
- Add a `freelancers.db` table + assignment logic once you're routing won work to your team.
