# NutriLens

Mobile food label reader and product comparison tool. Open https://iris-mzy.github.io/NutriLens/ in Safari or Chrome. No sign-in, local server or computer is needed to read packaging. An initial download of about 31 MB prepares the OCR models. On supported browsers use 提前加载字库 while online to warm the cache before shopping.

## How it works

- Choose a profile, photograph an ingredients list or nutrition panel, and check the recognized text against the package. Scan another product to compare nutrients per 100 g or 100 mL. Missing values stay blank.
- LabelReader detects printed regions, groups nearby fragments into rows, corrects slant and decodes character probabilities. The parser converts kJ to kcal by dividing by 4.184 and normalizes sodium to mg. Profiles, text history and preferences stay in this browser.
- This combines computer science with biology and nutrition. Arrays represent nutrient measurements, methods transform units, and comparisons check for compatible units before computing differences.
- Label scanning runs locally. The separate meal estimator may offer optional third-party processing with consent. Do not rely on OCR to exclude allergens, diagnose conditions or determine pet safety.
- Development included AI coding assistance. Synthetic label tests are development checks, not real user trials. Glossy or curved packages, faint print and multiple columns need manual verification.

## Run locally

Serve this directory with a static HTTP server, for example python3 -m http.server 8000 on localhost. For a phone, use the HTTPS site. Model sources and credits are in credits.txt.
