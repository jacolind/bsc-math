# I Replicated My Math Thesis in a Few Hours with AI (GARCH + VaR)

I wanted to see how far current AI can go on a very specific task: take a thesis PDF and turn it into a runnable, thesis-faithful replication—not just “some code,” but a pipeline that mirrors the structure of an econometrics thesis and produces tables/figures like an appendix. [file:56][file:72]

So I did it as a conversation: I asked, the AI drafted, I tested, I pushed back on details, and we iterated until the workflow was both correct enough to trust and convenient enough to reuse. [file:72][code_file:76]

## The starting point: a thesis PDF, not a codebase

The raw material wasn’t a Git repo—it was the thesis itself. The AI read the PDF and then wrote a full analysis script that mirrored the thesis-style flow: exploratory plots, formal tests, GARCH estimation with t innovations, rolling VaR forecasts, and VaR backtesting. [file:56][file:72]

The point wasn’t to “discover a new model.” It was to recreate the thesis methodology quickly, with outputs that look like thesis outputs (tables + figures + a concise report). [file:72][file:62]

## How the chat worked (goal → prompt → output)

### 1) “Make the thesis code real”
Early prompts were about turning the thesis narrative into something executable: implement the standard econometrics pieces (ADF, Ljung–Box, Q–Q), fit GARCH(1,1) with Student‑t innovations, and implement rolling VaR plus Kupiec/Christoffersen backtests. [file:72]

The AI produced a single Python script that runs end-to-end and saves results to an output directory (CSV/XLSX for tables, JPG for plots, plus a text summary). [file:72][file:62]

### 2) “Make it reusable, not hardcoded”
Once the pipeline existed, the next prompts were about making it reusable:

- Don’t hardcode a specific pair of assets everywhere.
- Let me switch assets without rewriting column names and loops.
- Keep the output structure stable even when the inputs change. [file:72]

This is the part that turns “thesis replication” into “template.” The code needs to generalize without breaking the thesis logic. [file:72]

### 3) “Let me switch to crypto”
I then tried switching assets (BTC/ETH). This surfaced a key practical constraint: data availability. If you pick dates before the asset exists in the Yahoo Finance history, the downloader returns empty data and everything downstream fails. [code_file:76]

That wasn’t a modeling issue—it was a reality check on the data layer, and it pushed the code to become more robust about tickers/dates. [code_file:76]

### 4) “Package it like a lab report”
Only after the pipeline was working did I ask for the “nice touch”: a Jupyter notebook (Colab-friendly) that reads like a thesis section but runs like a lab report, with a clean parameter cell at the top for start/end dates and tickers. [code_file:76]

That notebook is what makes the whole thing shareable and easy to iterate on: narrative + code, one place to change inputs, and a structure that encourages extending the work with extra tests or a discussion section. [code_file:76]

## What I ended up with (and why it’s useful)

At the end, I had two complementary artifacts:

- A thesis-style analysis pipeline (script-style thinking: deterministic outputs, export everything). [file:72][file:62]
- A notebook version (research-style thinking: explain + run + edit parameters + rerun sections). [code_file:76]

And crucially, the inputs are simple:

- start date and end date
- tickers/assets [code_file:76]

So you can rerun the same thesis logic on a different market, different era, or different asset class without rewriting the whole project. [code_file:76]

## BTW: I still had to debug a few things 

This wasn’t magic. It was fast. But there were still a handful of friction points.

Colab rejected the notebook JSON at first. Copy/pasting ipynb JSON is fragile, so the solution was to use a real ipynb file artifact instead. [code_file:76]

Crypto + dates can silently produce empty data. BTC/ETH tickers work, but not with arbitrary early start dates; the date range must overlap the asset’s available history. [code_file:76]

My workflow made “running the wrong thing” too easy (overly AI-optimistic). I was editing in a lightweight editor and rerunning full scripts via terminal commands; if I’d used VSCode (run configs, clearer project structure) or worked directly in a notebook from the start, this problem likely wouldn’t have happened. [code_file:76]

Hardcoding leaks across files unless you parameterize everything. It’s not enough to parameterize the main analysis if the data collection step still assumes specific columns/assets; everything has to use the same ticker/date configuration. [file:72][code_file:76]
